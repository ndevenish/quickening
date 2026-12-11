//! Synthetic diffraction data (`quicken sim`, docs/sim.md): rotation sweeps and random
//! stills of a crystal, drawn reproducibly to the bit on any machine and thread count.

pub mod background;
pub mod calibrate;
pub mod config;
pub mod crystal;
pub mod detector;
pub mod math;
pub mod nexus;
pub mod predict;
pub mod render;
pub mod rng;
pub mod structure;

use rayon::prelude::*;

use calibrate::ShellObs;
use config::{Config, Mode, Scale};
use crystal::{RotationCrystal, StillCrystal, VolumeModel};
use detector::Panel;
use math::M3;
use predict::{Obs, frame_fraction};
use render::Footprint;
use structure::P1;

/// What a simulated image's crystal truly was.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageTruth {
    /// `A = U·B` (dxtbx lab frame; for rotation, at φ = 0).
    pub a_matrix: M3,
    pub cell: [f64; 6],
    /// Volume factor (rotation: `v(φ)` at the frame's middle).
    pub scale: f64,
    pub wavelength: f64,
    pub hit: bool,
}

/// One predicted observation for the truth reflection table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TruthObs {
    /// Image index (stills) or 0 (rotation: one experiment).
    pub experiment: usize,
    pub hkl: [i32; 3],
    /// Pixel x, y and frame z (images from 0).
    pub xyz: [f64; 3],
    /// Expected photons over the whole observation.
    pub photons: f64,
    pub partiality: f64,
    pub d: f64,
}

/// A simulation ready to run.
#[derive(Debug)]
pub struct Simulation {
    pub cfg: Config,
    pub panel: Panel,
    pub maps: background::Maps,
    pub p1: P1,
    rotation: Option<RotationCrystal>,
    /// The scale `k` (photons per unit intensity × geometry).
    pub k: f64,
}

/// Frames per rotation batch: one prediction serves them all.
const ROTATION_BATCH: usize = 32;

impl Simulation {
    pub fn new(cfg: Config, p1: P1) -> Simulation {
        let panel = Panel::new(&cfg.detector, cfg.distance, cfg.beam_centre);
        let maps = background::Maps::new(&cfg, &panel);
        let rotation = match &cfg.mode {
            Mode::Rotation(r) => Some(crystal::rotation_crystal(cfg.seed, p1.cell, r)),
            Mode::Stills(_) => None,
        };
        let k = match cfg.scale {
            Scale::Fixed(k) => k,
            Scale::Calibrate { .. } => f64::NAN,
        };
        Simulation {
            cfg,
            panel,
            maps,
            p1,
            rotation,
            k,
        }
    }

    pub fn n_images(&self) -> usize {
        self.cfg.mode.n_images()
    }

    fn still(&self, i: usize) -> StillCrystal {
        let Mode::Stills(st) = &self.cfg.mode else {
            unreachable!()
        };
        crystal::still_crystal(self.cfg.seed, i, self.p1.cell, self.cfg.wavelength, st)
    }

    /// The truth of every image.
    pub fn truth(&self) -> Vec<ImageTruth> {
        match &self.cfg.mode {
            Mode::Rotation(r) => {
                let c = self.rotation.expect("rotation crystal");
                (0..r.n_images)
                    .map(|i| ImageTruth {
                        a_matrix: c.a_matrix,
                        cell: self.p1.cell,
                        scale: c.volume.at(r.start + (i as f64 + 0.5) * r.width),
                        wavelength: self.cfg.wavelength,
                        hit: true,
                    })
                    .collect()
            }
            Mode::Stills(s) => (0..s.n_images)
                .map(|i| {
                    let c = self.still(i);
                    ImageTruth {
                        a_matrix: c.a_matrix,
                        cell: c.cell,
                        scale: c.scale,
                        wavelength: c.wavelength,
                        hit: c.hit,
                    }
                })
                .collect(),
        }
    }

    /// Rotation: every observation overlapping frames `[f0, f1)`, in a fixed order.
    fn rotation_obs(&self, f0: usize, f1: usize) -> Vec<Obs> {
        let Mode::Rotation(r) = &self.cfg.mode else {
            unreachable!()
        };
        let c = self.rotation.as_ref().expect("rotation crystal");
        let lo = r.start + f0 as f64 * r.width;
        let hi = r.start + f1 as f64 * r.width;
        let chunks: Vec<Vec<Obs>> = self
            .p1
            .reflections
            .par_chunks(1 << 14)
            .enumerate()
            .map(|(ci, chunk)| {
                let mut out = Vec::new();
                predict::rotation(&self.cfg, r, &self.panel, c, chunk, (lo, hi), &mut out);
                let base = (ci << 14) as u32;
                for o in &mut out {
                    o.refl += base;
                }
                out
            })
            .collect();
        chunks.concat()
    }

    fn still_obs(&self, i: usize) -> (StillCrystal, Vec<Obs>) {
        let c = self.still(i);
        let mut out = Vec::new();
        if c.hit {
            predict::still(&self.cfg, &self.panel, &c, &self.p1.reflections, &mut out);
        }
        (c, out)
    }

    /// Expected background photons in an observation's summation region.
    fn background_of(&self, o: &Obs) -> f64 {
        let [x, y] = o.xy.map(|v| v as usize);
        let lam = f64::from(self.maps.lambda[y * self.maps.width + x]);
        let [sxx, sxy, syy] = o.cov;
        let area = (std::f64::consts::PI * 9.0 * (sxx * syy - sxy * sxy).sqrt()).max(1.0);
        let frames = match &self.cfg.mode {
            Mode::Rotation(r) => (6.0 * o.sigma_phi / r.width).max(1.0),
            Mode::Stills(_) => 1.0,
        };
        lam * area * frames
    }

    /// Set `k` from the target CC½ (no-op for a fixed scale). Returns `k` and the
    /// number of unique reflections the shell had.
    pub fn calibrate(&mut self) -> Result<(f64, usize), String> {
        let Scale::Calibrate {
            d,
            cc_half,
            relative_error,
        } = self.cfg.scale
        else {
            return Ok((self.k, 0));
        };
        let (lo, hi) = (0.98 / d, 1.02 / d);
        let in_shell = |o: &Obs| (lo..=hi).contains(&(1.0 / o.d));
        let shell = |o: &Obs| ShellObs {
            group: pack(self.p1.asu[o.refl as usize]),
            intensity: f64::from(self.p1.reflections[o.refl as usize].1),
            g: if self.p1.reflections[o.refl as usize].1 > 0.0 {
                o.gain / f64::from(self.p1.reflections[o.refl as usize].1)
            } else {
                0.0
            },
            background: self.background_of(o),
        };
        let mut obs: Vec<ShellObs> = match &self.cfg.mode {
            Mode::Rotation(r) => {
                let (start, end) = (r.start, r.start + r.n_images as f64 * r.width);
                (0..r.n_images.div_ceil(ROTATION_BATCH))
                    .flat_map(|b| {
                        let f0 = b * ROTATION_BATCH;
                        let f1 = (f0 + ROTATION_BATCH).min(r.n_images);
                        let (blo, bhi) =
                            (r.start + f0 as f64 * r.width, r.start + f1 as f64 * r.width);
                        self.rotation_obs(f0, f1)
                            .iter()
                            .filter(|o| {
                                o.phi >= blo && o.phi < bhi && o.phi >= start && o.phi < end
                            })
                            .filter(|o| in_shell(o))
                            .map(shell)
                            .collect::<Vec<_>>()
                    })
                    .collect()
            }
            Mode::Stills(s) => (0..s.n_images)
                .into_par_iter()
                .map(|i| {
                    self.still_obs(i)
                        .1
                        .iter()
                        .filter(|o| in_shell(o))
                        .map(shell)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
                .concat(),
        };
        obs.sort_by(|a, b| a.group.cmp(&b.group).then(a.g.total_cmp(&b.g)));
        let n = calibrate::n_groups(&obs);
        self.k = calibrate::solve(&obs, cc_half, relative_error)?;
        Ok((self.k, n))
    }

    fn encode(&self, counts: &[u32]) -> Vec<u8> {
        let bytes: Vec<u8> = if self.cfg.bit_depth == 16 {
            let mut b = vec![0u8; counts.len() * 2];
            for (o, &v) in b.as_chunks_mut::<2>().0.iter_mut().zip(counts) {
                *o = (v.min(u32::from(u16::MAX)) as u16).to_le_bytes();
            }
            b
        } else {
            let mut b = vec![0u8; counts.len() * 4];
            for (o, &v) in b.as_chunks_mut::<4>().0.iter_mut().zip(counts) {
                *o = v.to_le_bytes();
            }
            b
        };
        quicken_codecs::bslz4::encode(&bytes, (self.cfg.bit_depth / 8) as usize, 0)
    }

    fn draw(&self, image: usize, footprints: &[Footprint]) -> Vec<u8> {
        let (w, h) = (self.maps.width, self.maps.height);
        let mut entries = Vec::new();
        for f in footprints {
            render::footprint(f, w, h, &mut entries);
        }
        render::merge(&mut entries);
        let mut counts = vec![0u32; w * h];
        let gap_value = if self.cfg.bit_depth == 16 {
            u32::from(u16::MAX)
        } else {
            u32::MAX
        };
        let saturation = self.cfg.saturation_value.min(gap_value - 2);
        render::render(
            rng::key(self.cfg.seed),
            image,
            &self.maps,
            &entries,
            saturation,
            gap_value,
            &mut counts,
        );
        self.encode(&counts)
    }

    /// Draw every image, handing each compressed frame (bitshuffle/LZ4) to `write` in
    /// order. With `truth`, also collect every observation. `progress` is called with
    /// the number of frames written so far.
    pub fn run(
        &self,
        mut write: impl FnMut(usize, &[u8]) -> Result<(), String>,
        mut truth: Option<&mut Vec<TruthObs>>,
        progress: &(dyn Fn(usize) + Sync),
    ) -> Result<(), String> {
        assert!(self.k.is_finite(), "calibrate first");
        let k = self.k;
        match &self.cfg.mode {
            Mode::Rotation(r) => {
                let (start, end) = (r.start, r.start + r.n_images as f64 * r.width);
                for b in 0..r.n_images.div_ceil(ROTATION_BATCH) {
                    let f0 = b * ROTATION_BATCH;
                    let f1 = (f0 + ROTATION_BATCH).min(r.n_images);
                    let obs = self.rotation_obs(f0, f1);
                    let frames: Vec<Vec<u8>> = (f0..f1)
                        .into_par_iter()
                        .map(|f| {
                            let a = r.start + f as f64 * r.width;
                            let b = a + r.width;
                            let fps: Vec<Footprint> = obs
                                .iter()
                                .filter(|o| {
                                    o.phi + 5.0 * o.sigma_phi >= a && o.phi - 5.0 * o.sigma_phi < b
                                })
                                .map(|o| Footprint {
                                    xy: o.xy,
                                    cov: o.cov,
                                    photons: k * o.gain * frame_fraction(o.phi, o.sigma_phi, a, b),
                                })
                                .collect();
                            self.draw(f, &fps)
                        })
                        .collect();
                    for (i, f) in frames.iter().enumerate() {
                        write(f0 + i, f)?;
                    }
                    progress(f1);
                    if let Some(t) = truth.as_deref_mut() {
                        let (blo, bhi) =
                            (r.start + f0 as f64 * r.width, r.start + f1 as f64 * r.width);
                        t.extend(
                            obs.iter()
                                .filter(|o| {
                                    o.phi >= blo && o.phi < bhi && o.phi >= start && o.phi < end
                                })
                                .map(|o| TruthObs {
                                    experiment: 0,
                                    hkl: o.hkl,
                                    xyz: [o.xy[0], o.xy[1], (o.phi - r.start) / r.width],
                                    photons: k * o.gain,
                                    partiality: 1.0,
                                    d: o.d,
                                }),
                        );
                    }
                }
            }
            Mode::Stills(s) => {
                let batch = 4 * rayon::current_num_threads().max(1);
                let mut i0 = 0;
                while i0 < s.n_images {
                    let i1 = (i0 + batch).min(s.n_images);
                    let frames: Vec<(Vec<u8>, Vec<Obs>)> = (i0..i1)
                        .into_par_iter()
                        .map(|i| {
                            let (_, obs) = self.still_obs(i);
                            let fps: Vec<Footprint> = obs
                                .iter()
                                .map(|o| Footprint {
                                    xy: o.xy,
                                    cov: o.cov,
                                    photons: k * o.gain,
                                })
                                .collect();
                            (self.draw(i, &fps), obs)
                        })
                        .collect();
                    for (j, (f, obs)) in frames.iter().enumerate() {
                        write(i0 + j, f)?;
                        if let Some(t) = truth.as_deref_mut() {
                            t.extend(obs.iter().map(|o| TruthObs {
                                experiment: i0 + j,
                                hkl: o.hkl,
                                xyz: [o.xy[0], o.xy[1], (i0 + j) as f64 + 0.5],
                                photons: k * o.gain,
                                partiality: o.partiality,
                                d: o.d,
                            }));
                        }
                    }
                    progress(i1);
                    i0 = i1;
                }
            }
        }
        Ok(())
    }

    /// The rotation crystal's volume model (flat for stills).
    pub fn volume(&self) -> VolumeModel {
        self.rotation.map_or(VolumeModel::FLAT, |c| c.volume)
    }
}

/// A Miller index packed into one integer, for grouping.
fn pack(h: [i32; 3]) -> u64 {
    let f = |v: i32| u64::from((v + (1 << 20)) as u32 & 0x1F_FFFF);
    (f(h[0]) << 42) | (f(h[1]) << 21) | f(h[2])
}
