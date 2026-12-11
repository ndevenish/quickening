//! Reflection prediction for rotation sweeps and stills, with the expected photons per
//! unit scale and the spot shape on the detector (docs/sim.md §2).

use crate::config::{Config, Mode, RotationConfig};
use crate::crystal::{RotationCrystal, StillCrystal};
use crate::detector::Panel;
use crate::math::{
    V3, add, atan2, cross, deg, dot, erf, exp, mat_hkl, mat_vec, norm, normalize, scale, sq, sub,
};

/// The smallest Lorentz factor used (near the rotation axis).
const MIN_LORENTZ: f64 = 0.02;
/// Stills: reflections with a smaller partiality are not predicted.
const MIN_PARTIALITY: f64 = 1e-3;

/// One predicted observation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Obs {
    /// Index into the P1 list.
    pub refl: u32,
    pub hkl: [i32; 3],
    /// Pixel position.
    pub xy: [f64; 2],
    /// Spot covariance in pixels² (xx, xy, yy).
    pub cov: [f64; 3],
    /// Expected photons per unit scale k, over the whole observation (all frames).
    pub gain: f64,
    /// Rotation: the centre angle and rocking width σ (degrees). Stills: 0, 0.
    pub phi: f64,
    pub sigma_phi: f64,
    /// Stills: the partiality; rotation: 1.
    pub partiality: f64,
    /// Resolution (Å).
    pub d: f64,
}

/// Spot shape and position on the panel for the diffracted beam `s1`, or `None` off the
/// panel. `sigma_a` is the angular spread (radians), `beam_size` the beam σ (mm).
fn spot(panel: &Panel, s1: V3, sigma_a: f64, beam_size: f64) -> Option<([f64; 2], [f64; 3])> {
    let u = normalize(s1);
    let xy = panel.ray(u)?;
    if !panel.contains(xy) {
        return None;
    }
    // Two directions perpendicular to s1.
    let t = if u[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let e1 = normalize(cross(u, t));
    let e2 = cross(u, e1);
    let h = 1e-4;
    let j1 = panel.ray(add(u, scale(e1, h)))?;
    let j2 = panel.ray(add(u, scale(e2, h)))?;
    let a = [(j1[0] - xy[0]) / h, (j1[1] - xy[1]) / h];
    let b = [(j2[0] - xy[0]) / h, (j2[1] - xy[1]) / h];
    let s2 = sigma_a * sigma_a;
    let p2 = (beam_size / panel.pixel_mm) * (beam_size / panel.pixel_mm);
    Some((
        xy,
        [
            s2 * (a[0] * a[0] + b[0] * b[0]) + p2,
            s2 * (a[0] * a[1] + b[0] * b[1]),
            s2 * (a[1] * a[1] + b[1] * b[1]) + p2,
        ],
    ))
}

/// The polarisation factor for a diffracted direction `s1` (unit not required), with
/// beam direction `beam` and polarisation normal `n` (dxtbx convention).
pub fn polarization(s1: V3, beam: V3, n: V3, fraction: f64) -> f64 {
    let u = normalize(s1);
    // The polarisation direction: in the plane normal to the beam, perpendicular to n.
    let e = normalize(cross(n, beam));
    let pe = dot(u, e);
    let pn = dot(u, n);
    fraction * (1.0 - pe * pe) + (1.0 - fraction) * (1.0 - pn * pn)
}

/// The fraction of a rocking curve (centre `phi`, width `sigma`, degrees) in `[a, b)`.
pub fn frame_fraction(phi: f64, sigma: f64, a: f64, b: f64) -> f64 {
    let s = std::f64::consts::SQRT_2 * sigma;
    0.5 * (erf((b - phi) / s) - erf((a - phi) / s))
}

/// Rotation: every observation whose rocking curve (±5σ) overlaps `[lo, hi)` degrees.
/// Gains include the volume factor `v(φ)` at the spot centre.
pub fn rotation(
    cfg: &Config,
    rot: &RotationConfig,
    panel: &Panel,
    crystal: &RotationCrystal,
    reflections: &[([i32; 3], f32)],
    (lo, hi): (f64, f64),
    out: &mut Vec<Obs>,
) {
    let (a0, volume) = (&crystal.a_matrix, &crystal.volume);
    let m = normalize(rot.axis);
    let wl = cfg.wavelength;
    let s0 = [0.0, 0.0, -1.0 / wl];
    let max_sq = 1.0 / (cfg.d_min * cfg.d_min);
    let sig_ang = (sq(deg(cfg.mosaicity_deg)) + sq(deg(cfg.divergence_deg))).sqrt();
    let sig_deg = sig_ang.to_degrees();
    // The widest rocking curve (at the Lorentz floor) bounds how far outside the window
    // a centre can be and still overlap it.
    let margin = 5.0 * sig_deg / MIN_LORENTZ;
    for (idx, &(h, intensity)) in reflections.iter().enumerate() {
        let r0 = mat_hkl(a0, h);
        let ds2 = dot(r0, r0);
        if ds2 > max_sq {
            continue;
        }
        let r_par = scale(m, dot(r0, m));
        let r_perp = sub(r0, r_par);
        let a = dot(s0, r_perp);
        let b = dot(s0, cross(m, r0));
        let c = -ds2 / 2.0 - dot(s0, r_par);
        let rr = (a * a + b * b).sqrt();
        if rr == 0.0 || c.abs() > rr {
            continue;
        }
        let base = atan2(b, a);
        let half = libm::acos(c / rr);
        for sol in [base + half, base - half] {
            let sol_deg = sol.to_degrees();
            // Every φ = sol + 360n inside the widened window.
            let n0 = ((lo - margin - sol_deg) / 360.0).ceil() as i64;
            let n1 = ((hi + margin - sol_deg) / 360.0).floor() as i64;
            for n in n0..=n1 {
                let phi = sol_deg + 360.0 * n as f64;
                let rot_m = crate::math::axis_angle(m, deg(phi));
                let r = mat_vec(&rot_m, r0);
                let s1 = add(s0, r);
                let e1 = cross(s1, s0);
                let zeta = dot(m, normalize(e1));
                let lorentz = (dot(m, e1).abs() / (norm(s0) * norm(s1))).max(MIN_LORENTZ);
                let sigma_phi = sig_deg / zeta.abs().max(MIN_LORENTZ);
                if phi + 5.0 * sigma_phi < lo || phi - 5.0 * sigma_phi >= hi {
                    continue;
                }
                let Some((xy, cov)) = spot(panel, s1, deg(cfg.divergence_deg), cfg.beam_size_mm)
                else {
                    continue;
                };
                let p = polarization(s1, [0.0, 0.0, -1.0], [0.0, 1.0, 0.0], cfg.polarization);
                let gain = f64::from(intensity) * p / lorentz * volume.at(phi);
                out.push(Obs {
                    refl: idx as u32,
                    hkl: h,
                    xy,
                    cov,
                    gain,
                    phi,
                    sigma_phi,
                    partiality: 1.0,
                    d: 1.0 / ds2.sqrt(),
                });
            }
        }
    }
}

/// Stills: the observations of one crystal.
pub fn still(
    cfg: &Config,
    panel: &Panel,
    crystal: &StillCrystal,
    reflections: &[([i32; 3], f32)],
    out: &mut Vec<Obs>,
) {
    let Mode::Stills(st) = &cfg.mode else {
        unreachable!("still prediction in rotation mode")
    };
    let wl = crystal.wavelength;
    let k0 = 1.0 / wl;
    let s0 = [0.0, 0.0, -k0];
    let max_sq = 1.0 / (cfg.d_min * cfg.d_min);
    let mos = deg(cfg.mosaicity_deg);
    let dom = if st.domain_size > 0.0 {
        1.0 / st.domain_size
    } else {
        0.0
    };
    let bw = st.bandwidth;
    let sigma_eps = |ds2: f64| {
        let r = ds2.sqrt();
        (sq(r * mos) + dom * dom + sq(ds2 / (2.0 * k0) * bw)).sqrt()
    };
    // A bound on σ_ε for the quick rejection.
    let reject = 5.0 * sigma_eps(max_sq) * 1.2;
    let a = &crystal.a_matrix;
    for (idx, &(h, intensity)) in reflections.iter().enumerate() {
        let r = mat_hkl(a, h);
        let ds2 = dot(r, r);
        if ds2 > max_sq {
            continue;
        }
        let v = add(s0, r);
        let eps = norm(v) - k0;
        if eps.abs() > reject {
            continue;
        }
        let se = sigma_eps(ds2);
        let p = exp(-eps * eps / (2.0 * se * se));
        if p < MIN_PARTIALITY {
            continue;
        }
        let s1 = scale(normalize(v), k0);
        let Some((xy, cov)) = spot(panel, s1, deg(cfg.divergence_deg), cfg.beam_size_mm) else {
            continue;
        };
        let pol = polarization(s1, [0.0, 0.0, -1.0], [0.0, 1.0, 0.0], cfg.polarization);
        out.push(Obs {
            refl: idx as u32,
            hkl: h,
            xy,
            cov,
            gain: f64::from(intensity) * pol * p * crystal.scale,
            phi: 0.0,
            sigma_phi: 0.0,
            partiality: p,
            d: 1.0 / ds2.sqrt(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polarization_limits() {
        let beam = [0.0, 0.0, -1.0];
        let n = [0.0, 1.0, 0.0];
        // Along the beam: 1. Perpendicular, in the polarisation plane (along x): 1 − f.
        assert!((polarization(beam, beam, n, 0.99) - 1.0).abs() < 1e-12);
        assert!((polarization([1.0, 0.0, 0.0], beam, n, 0.99) - 0.01).abs() < 1e-12);
        assert!((polarization([0.0, 1.0, 0.0], beam, n, 0.99) - 0.99).abs() < 1e-12);
    }

    #[test]
    fn fractions_sum_to_one() {
        let total: f64 = (-50..50)
            .map(|i| frame_fraction(0.37, 0.3, f64::from(i) * 0.1, f64::from(i + 1) * 0.1))
            .sum();
        assert!((total - 1.0).abs() < 1e-12);
    }
}
