//! The static per-pixel maps: expected background counts, their Poisson thresholds, module gaps
//! and the beamstop shadow (docs/sim.md §2).

use rayon::prelude::*;

use crate::config::Config;
use crate::detector::Panel;
use crate::math::{cos, deg, dot, exp, norm, sin, sub};
use crate::predict::polarization;

/// Pixel flag: in a gap between modules.
pub const GAP: u8 = 1;
/// Pixel flag: in the beamstop shadow.
pub const SHADOW: u8 = 2;

/// One row of the maps: λ, thresholds, flags.
type Row = (Vec<f32>, Vec<[u32; 2]>, Vec<u8>);

#[derive(Debug, Clone)]
pub struct Maps {
    pub width: usize,
    pub height: usize,
    /// Expected background counts per image.
    pub lambda: Vec<f32>,
    /// Integer thresholds of each pixel's Poisson CDF ([`crate::rng::thresholds`]):
    /// a uniform word below `zero` draws 0, below `one` draws 1.
    pub zero: Vec<u32>,
    pub one: Vec<u32>,
    /// [`GAP`] | [`SHADOW`].
    pub flags: Vec<u8>,
    /// Transmission of the beamstop shadow.
    pub shadow_transmission: f64,
}

impl Maps {
    pub fn new(cfg: &Config, panel: &Panel) -> Maps {
        let [w, h] = panel.size;
        let bg = &cfg.background;
        let wl = cfg.wavelength;
        let centre = panel.lab(panel.beam_centre[0], panel.beam_centre[1]);
        let arm_dir = cfg.background.beamstop.map(|b| {
            let a = deg(b.arm_angle_deg);
            let (c, s) = (cos(a), sin(a));
            [
                panel.fast[0] * c + panel.slow[0] * s,
                panel.fast[1] * c + panel.slow[1] * s,
                panel.fast[2] * c + panel.slow[2] * s,
            ]
        });
        let rows: Vec<Row> = (0..h)
            .into_par_iter()
            .map(|y| {
                let mut lam = Vec::with_capacity(w);
                let mut ex = Vec::with_capacity(w);
                let mut fl = Vec::with_capacity(w);
                for x in 0..w {
                    let mut flag = 0;
                    if cfg.detector.in_gap(x, y) {
                        flag |= GAP;
                    }
                    let v = panel.lab(x as f64 + 0.5, y as f64 + 0.5);
                    if let (Some(b), Some(u)) = (bg.beamstop, arm_dir) {
                        let d = sub(v, centre);
                        let t = dot(d, u);
                        let along = [d[0] - u[0] * t, d[1] - u[1] * t, d[2] - u[2] * t];
                        if norm(d) <= b.radius_mm
                            || (b.arm_width_mm > 0.0
                                && t >= 0.0
                                && norm(along) <= b.arm_width_mm / 2.0)
                        {
                            flag |= SHADOW;
                        }
                    }
                    let r = norm(v);
                    let cos_a = (dot(v, panel.normal) / r).abs();
                    let omega = cos_a * (panel.distance / r) * (panel.distance / r);
                    let cos2t = -v[2] / r;
                    let d_star = (2.0 * (1.0 - cos2t)).sqrt() / wl;
                    let pol = polarization(v, [0.0, 0.0, -1.0], [0.0, 1.0, 0.0], cfg.polarization);
                    let mut l = bg.air * (0.4 + 0.6 * exp(-(d_star / 0.35) * (d_star / 0.35)));
                    for ring in &bg.rings {
                        let z = (d_star - 1.0 / ring.d) / ring.width;
                        if z.abs() < 8.0 {
                            l += ring.intensity * exp(-0.5 * z * z);
                        }
                    }
                    l *= omega * pol;
                    if flag & SHADOW != 0 {
                        l *= bg.beamstop.map_or(1.0, |b| b.transmission);
                    }
                    let l32 = l as f32;
                    lam.push(l32);
                    ex.push(crate::rng::thresholds(f64::from(l32)));
                    fl.push(flag);
                }
                (lam, ex, fl)
            })
            .collect();
        let mut maps = Maps {
            width: w,
            height: h,
            lambda: Vec::with_capacity(w * h),
            zero: Vec::with_capacity(w * h),
            one: Vec::with_capacity(w * h),
            flags: Vec::with_capacity(w * h),
            shadow_transmission: bg.beamstop.map_or(1.0, |b| b.transmission),
        };
        for (l, e, f) in rows {
            maps.lambda.extend(l);
            maps.zero.extend(e.iter().map(|t| t[0]));
            maps.one.extend(e.iter().map(|t| t[1]));
            maps.flags.extend(f);
        }
        maps
    }

    /// The Eiger-style pixel mask: bit 0 (gap) for module gaps.
    pub fn pixel_mask(&self) -> Vec<u32> {
        self.flags.iter().map(|&f| u32::from(f & GAP)).collect()
    }
}
