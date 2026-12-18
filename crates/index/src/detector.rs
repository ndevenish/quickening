//! Detector geometry for indexing: panels with dxtbx's pixel↔millimetre conversions
//! (simple or parallax corrected), ray intersection, and the mapping of spot centroids
//! to reciprocal space.

use crate::linalg::{M3, V3, add, dot, from_cols, inverse, mat_vec, norm, normalize, scale, sub};

/// One flat panel. Lab position (mm) of panel coordinate `(x, y)` mm is
/// `origin + x·fast + y·slow`.
#[derive(Debug, Clone, PartialEq)]
pub struct Panel {
    pub origin: V3,
    pub fast: V3,
    pub slow: V3,
    /// `[fast, slow]` (mm).
    pub pixel_size: [f64; 2],
    /// `[fast, slow]` (pixels).
    pub image_size: [usize; 2],
    /// `(mu, t0)` (mm⁻¹, mm) for dxtbx's `ParallaxCorrectedPxMmStrategy`; `None` for
    /// `SimplePxMmStrategy`.
    pub parallax: Option<(f64, f64)>,
    /// Inverse of the matrix with columns `fast, slow, origin` (dxtbx's `D`).
    d_inv: M3,
}

impl Panel {
    pub fn new(
        origin: V3,
        fast: V3,
        slow: V3,
        pixel_size: [f64; 2],
        image_size: [usize; 2],
        parallax: Option<(f64, f64)>,
    ) -> Result<Panel, String> {
        let d_inv = inverse(&from_cols(fast, slow, origin))
            .ok_or("detector panel has a singular d matrix")?;
        Ok(Panel {
            origin,
            fast,
            slow,
            pixel_size,
            image_size,
            parallax,
            d_inv,
        })
    }

    pub fn mm_to_lab(&self, mm: [f64; 2]) -> V3 {
        add(
            self.origin,
            add(scale(self.fast, mm[0]), scale(self.slow, mm[1])),
        )
    }

    /// dxtbx `attenuation_length`: the mean depth an X-ray along the direction to `mm`
    /// travels into the sensor.
    fn attenuation_length(&self, mu: f64, t0: f64, mm: [f64; 2]) -> f64 {
        let s1 = normalize(self.mm_to_lab(mm));
        let mut n = crate::linalg::cross(self.fast, self.slow);
        if dot(self.origin, n) < 0.0 {
            n = scale(n, -1.0);
        }
        let cos_t = dot(s1, n);
        1.0 / mu - (t0 / cos_t + 1.0 / mu) * (-mu * t0 / cos_t).exp()
    }

    /// Mean sensor depth at a pixel, used for all corners of a rotation mask.
    pub fn depth_at_pixel(&self, px: [f64; 2]) -> f64 {
        let mm = [px[0] * self.pixel_size[0], px[1] * self.pixel_size[1]];
        self.parallax
            .map_or(0., |(mu, t)| self.attenuation_length(mu, t, mm))
    }

    /// Pixel coordinates corrected using a specified mean sensor depth.
    pub fn px_to_mm_at_depth(&self, px: [f64; 2], depth: f64) -> [f64; 2] {
        let mm = [px[0] * self.pixel_size[0], px[1] * self.pixel_size[1]];
        if depth == 0. {
            return mm;
        }
        let ray = normalize(self.mm_to_lab(mm));
        [
            mm[0] - dot(ray, self.fast) * depth,
            mm[1] - dot(ray, self.slow) * depth,
        ]
    }

    /// Pixel → millimetre coordinate (dxtbx `to_millimeter`; with parallax this is
    /// `parallax_correction_inv`).
    pub fn px_to_mm(&self, px: [f64; 2]) -> [f64; 2] {
        let mm = [px[0] * self.pixel_size[0], px[1] * self.pixel_size[1]];
        match self.parallax {
            None => mm,
            Some((mu, t0)) => {
                let s1 = normalize(self.mm_to_lab(mm));
                let o = self.attenuation_length(mu, t0, mm);
                [
                    mm[0] - dot(s1, self.fast) * o,
                    mm[1] - dot(s1, self.slow) * o,
                ]
            }
        }
    }

    /// Millimetre → pixel coordinate (dxtbx `to_pixel`; with parallax,
    /// `parallax_correction` first).
    pub fn mm_to_px(&self, mm: [f64; 2]) -> [f64; 2] {
        let mm = match self.parallax {
            None => mm,
            Some((mu, t0)) => {
                let s1 = normalize(self.mm_to_lab(mm));
                let o = self.attenuation_length(mu, t0, mm);
                [
                    mm[0] + dot(s1, self.fast) * o,
                    mm[1] + dot(s1, self.slow) * o,
                ]
            }
        };
        [mm[0] / self.pixel_size[0], mm[1] / self.pixel_size[1]]
    }

    /// Where the ray along `s1` meets the panel's plane, in mm (dxtbx
    /// `get_ray_intersection`); `None` if it points away from the plane.
    pub fn ray_intersection(&self, s1: V3) -> Option<[f64; 2]> {
        let v = mat_vec(&self.d_inv, s1);
        (v[2] > 0.0).then(|| [v[0] / v[2], v[1] / v[2]])
    }
}

/// The models a still's spots are indexed against: the beam and the detector.
#[derive(Debug, Clone, PartialEq)]
pub struct Geometry {
    /// Beam vector, `|s0| = 1/λ` (Å⁻¹), from the source towards the sample.
    pub s0: V3,
    pub panels: Vec<Panel>,
}

/// One observed spot, as indexing and refinement use it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Observation {
    pub panel: usize,
    /// Centroid (px) and its variance (px²).
    pub px: [f64; 2],
    pub px_var: [f64; 2],
    /// Centroid (mm) and its variance (mm²), as `centroid_px_to_mm`.
    pub mm: [f64; 2],
    pub mm_var: [f64; 2],
    /// Reciprocal-lattice point `s1 − s0` (Å⁻¹), φ = 0.
    pub rlp: V3,
}

impl Observation {
    /// Resolution (Å).
    pub fn d(&self) -> f64 {
        1.0 / norm(self.rlp)
    }
}

impl Geometry {
    pub fn wavelength(&self) -> f64 {
        1.0 / norm(self.s0)
    }

    /// A centroid at `px` (variance `px_var`) on `panel`, mapped to millimetres and
    /// reciprocal space as `centroid_px_to_mm` + `map_centroids_to_reciprocal_space`.
    pub fn observe(&self, panel: usize, px: [f64; 2], px_var: [f64; 2]) -> Observation {
        let p = &self.panels[panel];
        let mm = p.px_to_mm(px);
        let mm_var = [
            px_var[0] * p.pixel_size[0] * p.pixel_size[0],
            px_var[1] * p.pixel_size[1] * p.pixel_size[1],
        ];
        let s1 = scale(normalize(p.mm_to_lab(mm)), norm(self.s0));
        Observation {
            panel,
            px,
            px_var,
            mm,
            mm_var,
            rlp: sub(s1, self.s0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn panel(parallax: Option<(f64, f64)>) -> Panel {
        Panel::new(
            [-75.0, 80.0, -200.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.075, 0.075],
            [2000, 2000],
            parallax,
        )
        .unwrap()
    }

    #[test]
    fn px_mm_round_trip() {
        for par in [None, Some((3.96, 0.45))] {
            let p = panel(par);
            let mm = p.px_to_mm([1700.0, 300.0]);
            let px = p.mm_to_px(mm);
            // dxtbx's inverse is approximate (parallax_correction.h): ~1e-3 px.
            assert!((px[0] - 1700.0).abs() < 2e-3 && (px[1] - 300.0).abs() < 2e-3);
            let s1 = p.mm_to_lab(mm);
            let back = p.ray_intersection(s1).unwrap();
            assert!((back[0] - mm[0]).abs() < 1e-9 && (back[1] - mm[1]).abs() < 1e-9);
        }
        // Parallax pulls a spot towards the beam centre (at 1000, 1066.7 px).
        let a = panel(None).px_to_mm([1700.0, 300.0]);
        let b = panel(Some((3.96, 0.45))).px_to_mm([1700.0, 300.0]);
        assert!(b[0] < a[0] && b[1] > a[1]);
    }
}
