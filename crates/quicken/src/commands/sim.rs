//! `quicken sim`: synthetic NXmx data of a crystal from a PDB model or MTZ file
//! (docs/sim.md).

use std::path::{Path, PathBuf};
use std::time::Instant;

use quicken_index::crystal::Crystal;
use quicken_reflection::table::{Column, ReflectionTable};
use quicken_sim::config::{
    Background, Beamstop, Config, ICE_RINGS, Mode, Ring, RotationConfig, Scale, StillsConfig,
};
use quicken_sim::rng::{Domain, Stream};
use quicken_sim::{Simulation, TruthObs, detector, structure};
use tracing::info;

use super::CommandResult;
use crate::params::sim::Params;
use quicken::reference;

/// The default beam centre: 25 px off the detector centre, which lands on a module for
/// every preset.
fn default_beam_centre(size: [usize; 2]) -> [f64; 2] {
    [size[0] as f64 / 2.0 - 25.0, size[1] as f64 / 2.0 + 25.0]
}

/// An identifier in UUID layout from the seed: the same every run.
fn identifier(seed: u64, i: usize) -> String {
    let mut s = Stream::new(seed, Domain::Identifier, i as u64);
    let hex = format!("{:016x}{:016x}", s.next_u64(), s.next_u64());
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

fn hall_for_json(hall: &str) -> String {
    let h = hall.trim();
    if h.starts_with('-') {
        h.to_string()
    } else {
        format!(" {h}")
    }
}

fn config(p: &Params, d_min: f64) -> Result<Config, String> {
    let preset = detector::preset(&p.detector.name)
        .ok_or_else(|| format!("unknown detector {}", p.detector.name))?
        .clone();
    let mode = match p.mode.as_str() {
        "rotation" => Mode::Rotation(RotationConfig {
            axis: p.rotation.axis,
            start: p.rotation.start,
            width: p.rotation.width,
            n_images: p.rotation.n_images,
            orientation: p
                .rotation
                .orientation
                .map(|u| [[u[0], u[1], u[2]], [u[3], u[4], u[5]], [u[6], u[7], u[8]]]),
            scale_variation: p.rotation.scale_variation,
        }),
        "stills" => Mode::Stills(StillsConfig {
            n_images: p.stills.n_images,
            hit_rate: p.stills.hit_rate,
            size_sigma: p.stills.size_sigma,
            cell_sigma: p.stills.cell_sigma,
            domain_size: p.stills.domain_size,
            bandwidth: p.stills.bandwidth,
            wavelength_sigma: p.stills.wavelength_sigma,
        }),
        m => return Err(format!("unknown mode {m}")),
    };
    if let Mode::Rotation(r) = &mode
        && r.axis.iter().all(|&v| v == 0.0)
    {
        return Err("rotation.axis is zero".into());
    }
    let b = &p.background;
    let mut rings: Vec<Ring> = b
        .ring
        .iter()
        .map(|&[d, width, intensity]| Ring {
            d,
            width,
            intensity,
        })
        .collect();
    if b.ice {
        rings.extend(ICE_RINGS.iter().map(|&(d, rel)| Ring {
            d,
            width: b.ice_width,
            intensity: b.ice_intensity * rel,
        }));
    }
    if rings.iter().any(|r| r.d <= 0.0 || r.width <= 0.0) {
        return Err("background rings need d > 0 and width > 0".into());
    }
    let bit_depth: u32 = p.output.bit_depth.parse().map_err(|_| "bad bit_depth")?;
    Ok(Config {
        seed: p.seed,
        wavelength: p.beam.wavelength,
        polarization: p.beam.polarization_fraction,
        divergence_deg: p.beam.divergence,
        beam_size_mm: p.beam.size,
        beam_centre: p
            .detector
            .beam_centre
            .unwrap_or_else(|| default_beam_centre(preset.size())),
        saturation_value: p
            .detector
            .saturation_value
            .unwrap_or(preset.saturation_value),
        detector: preset,
        distance: p.detector.distance,
        bit_depth,
        exposure_time: p.detector.exposure_time,
        mosaicity_deg: p.crystal.mosaicity,
        d_min,
        background: Background {
            air: b.air,
            rings,
            beamstop: b.beamstop.then_some(Beamstop {
                radius_mm: b.beamstop_radius,
                arm_angle_deg: b.beamstop_arm_angle,
                arm_width_mm: b.beamstop_arm_width,
                transmission: 0.0,
            }),
        },
        scale: match p.intensity.scale {
            Some(k) => Scale::Fixed(k),
            None => Scale::Calibrate {
                d: p.intensity.cc_half_resolution,
                cc_half: p.intensity.cc_half,
                relative_error: p.intensity.relative_error,
            },
        },
        mode,
    })
}

pub fn run(p: &Params, inputs: &[PathBuf], nproc: Option<usize>, phil: &str) -> CommandResult {
    let input = match inputs {
        [one] => one,
        [] => return Err("give a structure: a .pdb model or an .mtz file".into()),
        _ => return Err("give one structure file".into()),
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(nproc.unwrap_or(0))
        .build()
        .map_err(|e| e.to_string())?;
    pool.install(|| run_in_pool(p, input, phil))
}

fn run_in_pool(p: &Params, input: &Path, phil: &str) -> CommandResult {
    let t0 = Instant::now();
    // The prediction limit needs the detector geometry.
    let mut cfg = config(p, 0.0)?;
    let panel = detector::Panel::new(&cfg.detector, cfg.distance, cfg.beam_centre);
    let corner = panel.corner_d_min(cfg.wavelength);
    let d_min = p
        .structure
        .d_min
        .unwrap_or_else(|| corner.max(0.8 * p.intensity.cc_half_resolution));
    cfg.d_min = d_min;
    if p.intensity.scale.is_none() && p.intensity.cc_half_resolution < corner {
        return Err(format!(
            "intensity.cc_half_resolution = {} Å is beyond the detector corner ({corner:.2} Å); \
             move the detector closer or lower the resolution",
            p.intensity.cc_half_resolution
        ));
    }

    let mut si = reference::sim_intensities(
        input,
        p.structure.labels.as_deref(),
        cfg.wavelength,
        d_min,
        p.structure.k_sol,
        p.structure.b_sol,
    )?;
    if let Some(cell) = p.structure.unit_cell {
        si.cell = cell;
    }
    info!(
        "{}: {} reflections ({}{}), cell {:?}",
        input.display(),
        si.hkl.len(),
        si.source,
        if si.anomalous { ", anomalous" } else { "" },
        si.cell
    );
    let p1 = structure::expand(
        &structure::Input {
            hall: si.hall.clone(),
            cell: si.cell,
            anomalous: si.anomalous,
            hkl: si.hkl,
            intensity: si.intensity,
        },
        &structure::Options {
            d_min,
            fill_missing: p.structure.fill_missing,
            b_extra: p.structure.b_extra,
            seed: p.seed,
        },
    )?;
    info!(
        "P1 to {d_min:.2} Å: {} reflections, {} from the input, {} filled",
        p1.reflections.len(),
        p1.n_from_input,
        p1.reflections.len() - p1.n_from_input
    );
    let hall = p1.hall.clone();

    let mut sim = Simulation::new(cfg, p1);
    let n = sim.n_images();
    if let Scale::Calibrate { d, cc_half, .. } = sim.cfg.scale {
        let (k, groups) = sim.calibrate()?;
        info!(
            "Scale k = {k:.4e}: CC½ = {cc_half} at {d} Å ({groups} unique reflections in the shell)"
        );
        if groups < 200 {
            tracing::warn!(
                "Only {groups} repeated reflections at {d} Å: the scale is approximate. Use \
                 more images, or set intensity.scale"
            );
        }
    }

    let nexus = PathBuf::from(&p.output.nexus);
    let writer =
        quicken_sim::nexus::Writer::create(&nexus, &sim.cfg, &sim.panel, &sim.maps.pixel_mask())?;
    let mut truth_obs = p.output.reflections.as_ref().map(|_| Vec::new());
    let t1 = Instant::now();
    let last = std::sync::atomic::AtomicUsize::new(0);
    sim.run(
        |i, chunk| writer.write_frame(i, chunk),
        truth_obs.as_mut(),
        &|done| {
            // Every ~10%.
            let step = n.div_ceil(10).max(1);
            if done / step > last.load(std::sync::atomic::Ordering::Relaxed) / step || done == n {
                last.store(done, std::sync::atomic::Ordering::Relaxed);
                info!("{done}/{n} images");
            }
        },
    )?;
    let truth = sim.truth();
    writer.write_truth(sim.cfg.seed, phil, sim.k, &truth)?;
    writer.close()?;
    let dt = t1.elapsed().as_secs_f64();
    info!(
        "Wrote {n} images to {} in {dt:.1} s ({:.1} images/s)",
        nexus.display(),
        n as f64 / dt
    );

    let mut list = None;
    if let Some(out) = &p.output.experiments {
        let l = truth_experiments(&nexus, &sim, &truth, &hall)?;
        let mut l2 = l.clone();
        dx2rs::serialize::write(&mut l2, Path::new(out), "quicken.sim", crate::VERSION)
            .map_err(|e| format!("{out}: {e}"))?;
        info!(
            "Saved {} experiments with their true crystals to {out}",
            l.len()
        );
        list = Some(l);
    }
    if let (Some(out), Some(obs)) = (&p.output.reflections, &truth_obs) {
        let l = match list {
            Some(l) => l,
            None => truth_experiments(&nexus, &sim, &truth, &hall)?,
        };
        write_reflections(Path::new(out), &l, &truth, obs)?;
        info!("Saved {} predicted observations to {out}", obs.len());
    }
    info!("Total time {:.1} s", t0.elapsed().as_secs_f64());
    Ok(())
}

/// The import of the written file with the true crystals: one for a rotation sweep,
/// one per hit for stills (each with its own beam when the wavelength varies).
fn truth_experiments(
    nexus: &Path,
    sim: &Simulation,
    truth: &[quicken_sim::ImageTruth],
    hall: &str,
) -> Result<dx2rs::ExperimentList, String> {
    let format = dx2rs::format::open(nexus).map_err(|e| e.to_string())?;
    let mut list = format
        .experiments()
        .map_err(|e| format!("{}: {e}", nexus.display()))?;
    let hall = hall_for_json(hall);
    let crystal_json = |a: &quicken_sim::math::M3| {
        Crystal::from_a_matrix(a)
            .expect("crystal A is invertible")
            .to_json_with_hall(&hall)
    };
    match &sim.cfg.mode {
        Mode::Rotation(_) => {
            if list.experiments.len() != 1 {
                return Err(format!(
                    "{}: imported as {} experiments, expected one sweep",
                    nexus.display(),
                    list.experiments.len()
                ));
            }
            list.crystals.push(crystal_json(&truth[0].a_matrix));
            list.experiments[0].crystal = Some(0);
            list.experiments[0].identifier = identifier(sim.cfg.seed, 0);
        }
        Mode::Stills(st) => {
            if list.experiments.len() != truth.len() {
                return Err(format!(
                    "{}: imported as {} experiments for {} images",
                    nexus.display(),
                    list.experiments.len(),
                    truth.len()
                ));
            }
            let base_beam = list.experiments[0].beam;
            let mut kept = Vec::new();
            for (i, (mut e, t)) in list.experiments.drain(..).zip(truth).enumerate() {
                if !t.hit {
                    continue;
                }
                e.crystal = Some(list.crystals.len());
                list.crystals.push(crystal_json(&t.a_matrix));
                e.identifier = identifier(sim.cfg.seed, i);
                if st.wavelength_sigma > 0.0
                    && let Some(b) = base_beam
                {
                    let mut beam = list.beams[b].clone();
                    beam.wavelength = t.wavelength;
                    e.beam = Some(list.beams.len());
                    list.beams.push(beam);
                }
                kept.push(e);
            }
            list.experiments = kept;
        }
    }
    Ok(list)
}

fn write_reflections(
    path: &Path,
    list: &dx2rs::ExperimentList,
    truth: &[quicken_sim::ImageTruth],
    obs: &[TruthObs],
) -> Result<(), String> {
    // Experiment index of each image (stills: hits only, in order).
    let mut exp_of = vec![0i32; truth.len()];
    let mut next = 0;
    for (i, t) in truth.iter().enumerate() {
        exp_of[i] = next;
        if t.hit {
            next += 1;
        }
    }
    let rotation = list.experiments.len() == 1
        && truth.len() > 1
        && !list.scans.is_empty()
        && list.kind(&list.experiments[0]) == dx2rs::ExperimentKind::Rotation;
    let mut t = ReflectionTable::new();
    let ids: Vec<i32> = obs
        .iter()
        .map(|o| if rotation { 0 } else { exp_of[o.experiment] })
        .collect();
    t.insert("id", Column::Int(ids))?;
    t.insert(
        "miller_index",
        Column::MillerIndex(obs.iter().map(|o| o.hkl).collect()),
    )?;
    t.insert(
        "xyzcal.px",
        Column::Vec3Double(obs.iter().map(|o| o.xyz).collect()),
    )?;
    t.insert(
        "intensity.sim.value",
        Column::Double(obs.iter().map(|o| o.photons).collect()),
    )?;
    t.insert(
        "partiality",
        Column::Double(obs.iter().map(|o| o.partiality).collect()),
    )?;
    t.insert("d", Column::Double(obs.iter().map(|o| o.d).collect()))?;
    t.insert("panel", Column::SizeT(vec![0; obs.len()]))?;
    t.identifiers = list
        .experiments
        .iter()
        .enumerate()
        .map(|(i, e)| (i as u64, e.identifier.clone()))
        .collect();
    quicken_reflection::refl::write(path, &[t]).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_beam_centres_are_on_modules() {
        for p in detector::PRESETS {
            let [x, y] = default_beam_centre(p.size());
            assert!(!p.in_gap(x as usize, y as usize), "{}", p.name);
        }
    }

    #[test]
    fn identifiers_are_reproducible() {
        assert_eq!(identifier(3, 7), identifier(3, 7));
        assert_ne!(identifier(3, 7), identifier(3, 8));
        assert_eq!(identifier(1, 0).len(), 36);
    }
}
