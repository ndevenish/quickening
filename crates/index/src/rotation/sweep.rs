//! One rotation sweep's geometry for indexing: DIALS `centroid_px_to_mm`,
//! `map_centroids_to_reciprocal_space` and `calculate_entering_flags`.

use crate::detector::Panel;
use crate::linalg::{
    M3, V3, cross, dot, inverse, mat_vec, norm, normalize, rotate_around, scale, sub,
};

/// A single-panel monochromatic rotation sweep.
#[derive(Debug, Clone)]
pub struct Sweep {
    pub panel: Panel,
    /// `s0` (Å⁻¹), along the beam.
    pub s0: V3,
    /// The goniometer's datum rotation axis.
    pub axis: V3,
    /// Fixed rotation `F` and setting rotation `S`: `q = S R(φ) F A h`.
    pub fixed: M3,
    pub setting: M3,
    /// Oscillation start and width (degrees).
    pub osc_start: f64,
    pub osc_width: f64,
    /// The first image's array index (`image_range[0] - 1`).
    pub array_start: f64,
    pub num_images: usize,
}

impl Sweep {
    /// The rotation angle (radians) at array index `z` (dxtbx
    /// `get_angle_from_array_index`).
    pub fn phi(&self, z: f64) -> f64 {
        (self.osc_start + (z - self.array_start) * self.osc_width).to_radians()
    }

    /// The array index at rotation angle `phi` (radians).
    pub fn array_index(&self, phi: f64) -> f64 {
        self.array_start + (phi.to_degrees() - self.osc_start) / self.osc_width
    }

    /// The scan's angular range (radians), ordered.
    pub fn range(&self) -> (f64, f64) {
        let a = self.osc_start.to_radians();
        let b = (self.osc_start + self.osc_width * self.num_images as f64).to_radians();
        (a.min(b), a.max(b))
    }

    /// A pixel centroid and its variance in mm and radians.
    pub fn centroid_mm(&self, px: V3, var: V3) -> (V3, V3) {
        let [x, y] = self.panel.px_to_mm([px[0], px[1]]);
        let [sx, sy] = self.panel.pixel_size;
        let sz = self.osc_width.to_radians();
        (
            [x, y, self.phi(px[2])],
            [var[0] * sx * sx, var[1] * sy * sy, var[2] * sz * sz],
        )
    }

    /// The lab rotation axis `S · axis`.
    pub fn lab_axis(&self) -> V3 {
        mat_vec(&self.setting, self.axis)
    }

    /// `s1` (length 1/λ) and the reciprocal lattice point of a centroid in mm/rad:
    /// `rlp = F⁻¹ R(axis, −φ) S⁻¹ (s1 − s0)`.
    pub fn rlp(&self, mm: V3) -> (V3, V3) {
        let s1 = scale(
            normalize(self.panel.mm_to_lab([mm[0], mm[1]])),
            norm(self.s0),
        );
        let s_inv = inverse(&self.setting).expect("setting rotation");
        let f_inv = inverse(&self.fixed).expect("fixed rotation");
        let q = mat_vec(&s_inv, sub(s1, self.s0));
        let q = rotate_around(q, normalize(self.axis), -mm[2]);
        (s1, mat_vec(&f_inv, q))
    }

    /// Whether a reflection along `s1` is entering the Ewald sphere.
    pub fn entering(&self, s1: V3) -> bool {
        dot(s1, cross(self.s0, self.lab_axis())) < 0.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::IDENTITY;

    #[test]
    fn rlp_round_trips_through_rotation() {
        let s = Sweep {
            panel: Panel::new(
                [-100., 100., -200.],
                [1., 0., 0.],
                [0., -1., 0.],
                [0.1, 0.1],
                [2000, 2000],
                None,
            )
            .unwrap(),
            s0: [0., 0., -1.],
            axis: [1., 0., 0.],
            fixed: IDENTITY,
            setting: IDENTITY,
            osc_start: 10.,
            osc_width: 0.1,
            array_start: 0.,
            num_images: 900,
        };
        assert!((s.phi(100.) - 20f64.to_radians()).abs() < 1e-15);
        assert!((s.array_index(s.phi(37.5)) - 37.5).abs() < 1e-12);
        let mm = [120., 80., 0.4];
        let (s1, rlp) = s.rlp(mm);
        let q = rotate_around(rlp, s.axis, mm[2]);
        assert!(norm(sub(q, sub(s1, s.s0))) < 1e-14);
        assert!((norm(s1) - 1.).abs() < 1e-15);
    }
}
