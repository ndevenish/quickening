//! The beam and detector as integration uses them: dxtbx's pixel ↔ lab conversions
//! (parallax included, from [`quicken_index::detector::Panel`]), ray intersections, the
//! panel's trusted range, sensor attenuation and normal, and the beam's polarisation.

use quicken_index::detector::Panel;
use quicken_index::linalg::{M3, V3, cross, dot, norm, normalize, scale, sub};

/// One panel.
#[derive(Debug, Clone)]
pub struct PanelModel {
    pub geom: Panel,
    pub trusted_range: [f64; 2],
    /// Attenuation coefficient (mm⁻¹) and sensor thickness (mm), for the QE correction.
    pub mu: f64,
    pub thickness: f64,
}

impl PanelModel {
    /// dxtbx `get_pixel_lab_coord`.
    pub fn pixel_lab(&self, px: [f64; 2]) -> V3 {
        self.geom.mm_to_lab(self.geom.px_to_mm(px))
    }

    /// dxtbx `get_ray_intersection_px`; `None` where the ray points away from the plane.
    pub fn ray_px(&self, s1: V3) -> Option<[f64; 2]> {
        self.geom
            .ray_intersection(s1)
            .map(|mm| self.geom.mm_to_px(mm))
    }

    /// dxtbx `is_coord_valid_mm`.
    pub fn mm_on_panel(&self, mm: [f64; 2]) -> bool {
        let size = [0, 1].map(|k| self.geom.image_size[k] as f64 * self.geom.pixel_size[k]);
        mm[0] >= 0.0 && mm[1] >= 0.0 && mm[0] < size[0] && mm[1] < size[1]
    }

    /// dxtbx `get_normal`.
    pub fn normal(&self) -> V3 {
        normalize(cross(self.geom.fast, self.geom.slow))
    }
}

/// The beam and detector of one experiment.
#[derive(Debug, Clone)]
pub struct Setup {
    /// `|s0| = 1/λ` (Å⁻¹).
    pub s0: V3,
    pub polarization_normal: V3,
    pub polarization_fraction: f64,
    pub panels: Vec<PanelModel>,
}

impl Setup {
    /// dxtbx `Detector::try_get_ray_intersection`: the first panel the ray hits, and
    /// where (mm).
    pub fn ray_intersection(&self, s1: V3) -> Option<(usize, [f64; 2])> {
        self.panels.iter().enumerate().find_map(|(i, p)| {
            p.geom
                .ray_intersection(s1)
                .filter(|&mm| p.mm_on_panel(mm))
                .map(|mm| (i, mm))
        })
    }

    /// dxtbx `Detector::get_max_resolution`: the highest resolution (Å) at a panel corner.
    pub fn max_resolution(&self) -> f64 {
        let mut d_min = f64::INFINITY;
        for p in &self.panels {
            let [w, h] = p.geom.image_size.map(|v| v as f64);
            for c in [[0.0, 0.0], [0.0, h], [w, 0.0], [w, h]] {
                d_min = d_min.min(self.resolution_at_pixel(p, c));
            }
        }
        d_min
    }

    /// dxtbx `get_resolution_at_pixel`.
    fn resolution_at_pixel(&self, p: &PanelModel, px: [f64; 2]) -> f64 {
        let xyz = p.pixel_lab(px);
        let two_theta = angle(self.s0, xyz);
        1.0 / (2.0 * norm(self.s0) * (two_theta / 2.0).sin())
    }
}

/// The angle between two vectors (radians, scitbx `vec3::angle`).
pub fn angle(a: V3, b: V3) -> f64 {
    let c = dot(a, b) / (norm(a) * norm(b));
    c.clamp(-1.0, 1.0).acos()
}

/// The ellipsoid model's frame for a reflection: rows `e1 = s2 × s0`, `e2 = s2 × e1`,
/// `e3 = s2`, normalised (DIALS `compute_change_of_basis_operation`).
pub fn change_of_basis(s0: V3, s2: V3) -> Option<M3> {
    if norm(sub(s2, s0)) <= 1e-7 {
        return None;
    }
    let e1 = normalize(cross(s2, s0));
    let e2 = normalize(cross(s2, e1));
    let e3 = normalize(s2);
    Some([e1, e2, e3])
}

/// DIALS gaussian_rs `CoordinateSystem2d` for a beam vector `s1`.
#[derive(Debug, Clone, Copy)]
pub struct Kabsch2d {
    s1: V3,
    e1: V3,
    e2: V3,
}

impl Kabsch2d {
    pub fn new(s0: V3, s1: V3) -> Kabsch2d {
        let e1 = normalize(cross(s1, s0));
        let e2 = normalize(cross(s1, e1));
        Kabsch2d {
            s1: scale(normalize(s1), norm(s0)),
            e1,
            e2,
        }
    }

    pub fn from_beam_vector(&self, s: V3) -> [f64; 2] {
        let r = norm(self.s1);
        let d = sub(s, self.s1);
        [
            dot(scale(self.e1, 1.0 / r), d),
            dot(scale(self.e2, 1.0 / r), d),
        ]
    }

    pub fn to_beam_vector(&self, c: [f64; 2]) -> Option<V3> {
        let r = norm(self.s1);
        let n = scale(self.s1, 1.0 / r);
        let p = [0, 1, 2].map(|k| c[0] * self.e1[k] * r + c[1] * self.e2[k] * r);
        let b = r * r - dot(p, p);
        if b < 0.0 {
            return None;
        }
        let d = -dot(n, p) + b.sqrt();
        Some([0, 1, 2].map(|k| p[k] + d * n[k]))
    }
}
