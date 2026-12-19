//! Gaussian reciprocal-space boxes and foreground selection for a rotation scan.
use crate::shoebox::{BACKGROUND, FOREGROUND};
use quicken_index::{
    detector::Panel,
    linalg::{V3, add, cross, dot, norm, normalize, scale},
};

/// Geometry after prediction always uses the static beam and setting rotation.
/// Scan indices are zero-based and the upper bound is exclusive.
#[derive(Debug, Clone, Copy)]
pub struct ScanGeometry<'a> {
    pub panel: &'a Panel,
    pub beam: V3,
    pub axis: V3,
    pub frames: [i32; 2],
    pub oscillation: f64,
    pub sigma_b: f64,
    pub sigma_m: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct BoxGeometry {
    pub bbox: [i32; 6],
    pub zeta: f64,
    pub partiality: f64,
}

// Unlike the stills coordinate system, the rotation frame retains the
// predicted length of s1, even when the incident beam varied during the step.
struct Frame {
    e1: V3,
    e2: V3,
    radius: f64,
    normal: V3,
}

impl Frame {
    fn new(s0: V3, s1: V3) -> Result<Self, String> {
        let e1 = normalize(cross(s1, s0));
        let e2 = normalize(cross(s1, e1));
        if !norm(e2).is_finite() {
            return Err("degenerate diffraction plane".into());
        }
        Ok(Self {
            e1,
            e2,
            radius: norm(s1),
            normal: normalize(s1),
        })
    }

    fn corner(&self, u: f64, v: f64) -> Result<V3, String> {
        let p = add(
            scale(self.e1, u * self.radius),
            scale(self.e2, v * self.radius),
        );
        let d = (self.radius * self.radius - dot(p, p)).sqrt() - dot(self.normal, p);
        if !d.is_finite() {
            return Err("profile extends beyond the Ewald sphere".into());
        }
        Ok(add(p, scale(self.normal, d)))
    }
}

impl ScanGeometry<'_> {
    pub fn bounds(&self, s1: V3, frame: f64) -> Result<BoxGeometry, String> {
        let [first, end] = self.frames;
        if first >= end
            || !(self.oscillation > 0.
                && self.sigma_b > 0.
                && self.sigma_m > 0.
                && frame.is_finite())
        {
            return Err("invalid scan or profile widths".into());
        }
        let cs = Frame::new(self.beam, s1)?;
        let zeta = dot(normalize(self.axis), cs.e1);
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        // The background extends to twice the three-sigma foreground radius.
        let d = 6. * self.sigma_b;
        for u in [-d, d] {
            for v in [-d, d] {
                let mm = self
                    .panel
                    .ray_intersection(cs.corner(u, v)?)
                    .ok_or("profile corner misses detector plane")?;
                let px = self.panel.mm_to_px(mm);
                for i in 0..2 {
                    lo[i] = lo[i].min(px[i]);
                    hi[i] = hi[i].max(px[i]);
                }
            }
        }
        // Near the spindle the box may span the entire scan. Reflections
        // outside the scan due to prediction padding retain one edge frame.
        let half = 3. * self.sigma_m / (zeta.abs() * self.oscillation);
        let z0 = ((frame - half).floor() as i32).clamp(first, end - 1);
        let z1 = ((frame + half).ceil() as i32).clamp(first + 1, end);
        let bbox = [
            lo[0].floor() as i32,
            hi[0].ceil() as i32,
            lo[1].floor() as i32,
            hi[1].ceil() as i32,
            z0,
            z1,
        ];
        if bbox[0] >= bbox[1] || bbox[2] >= bbox[3] || z0 >= z1 {
            return Err("empty rotation bounding box".into());
        }
        let c = zeta.abs() * self.oscillation / (std::f64::consts::SQRT_2 * self.sigma_m);
        let partiality =
            0.5 * (libm::erf(c * (z1 as f64 - frame)) - libm::erf(c * (z0 as f64 - frame)));
        Ok(BoxGeometry {
            bbox,
            zeta,
            partiality,
        })
    }

    /// One mask plane suffices for the entire depth. A pixel is foreground
    /// if any of its four corners lies inside the profile radius. Each row
    /// of corners is tested by [`corner_row`]; `mask_plane_reference` is
    /// the staged scalar reference.
    pub fn mask_plane(&self, s1: V3, bbox: [i32; 6]) -> Result<Vec<u8>, String> {
        let cs = Frame::new(self.beam, s1)?;
        let [x0, x1, y0, y1, _, _] = bbox;
        let panel = self.panel;
        let centre = panel.mm_to_px(
            panel
                .ray_intersection(s1)
                .ok_or("ray misses detector plane")?,
        );
        let width =
            usize::try_from(i64::from(x1) - i64::from(x0)).map_err(|_| "invalid box width")?;
        let height =
            usize::try_from(i64::from(y1) - i64::from(y0)).map_err(|_| "invalid box height")?;
        let mut result = Vec::with_capacity(width.checked_mul(height).ok_or("box size overflow")?);
        let g = Corners {
            origin: panel.origin,
            fast: panel.fast,
            slow: panel.slow,
            pixel: panel.pixel_size,
            depth: panel.depth_at_pixel(centre),
            radius: norm(self.beam),
            s1,
            e1: cs.e1,
            e2: cs.e2,
            limit: (3. * self.sigma_b * cs.radius).powi(2),
        };
        let mut previous = vec![false; width + 1];
        let mut current = vec![false; width + 1];
        corner_row(&g, y0 as f64, x0, &mut previous);
        for y in y0 + 1..=y1 {
            corner_row(&g, y as f64, x0, &mut current);
            let mut left = previous[0] || current[0];
            for i in 1..=width {
                let column = previous[i] || current[i];
                result.push(if left || column {
                    FOREGROUND
                } else {
                    BACKGROUND
                });
                left = column;
            }
            std::mem::swap(&mut previous, &mut current);
        }
        Ok(result)
    }

    /// The staged scalar reference for [`ScanGeometry::mask_plane`].
    #[cfg(test)]
    fn mask_plane_reference(&self, s1: V3, bbox: [i32; 6]) -> Result<Vec<u8>, String> {
        let cs = Frame::new(self.beam, s1)?;
        let [x0, x1, y0, y1, _, _] = bbox;
        let panel = self.panel;
        let centre = panel.mm_to_px(
            panel
                .ray_intersection(s1)
                .ok_or("ray misses detector plane")?,
        );
        let depth = panel.depth_at_pixel(centre);
        let radius = norm(self.beam);
        let width =
            usize::try_from(i64::from(x1) - i64::from(x0)).map_err(|_| "invalid box width")?;
        let height =
            usize::try_from(i64::from(y1) - i64::from(y0)).map_err(|_| "invalid box height")?;
        let mut result = Vec::with_capacity(width.checked_mul(height).ok_or("box size overflow")?);
        let mut previous = vec![false; width + 1];
        for y in y0..=y1 {
            let mut left = false;
            for (i, x) in (x0..=x1).enumerate() {
                let mm = panel.px_to_mm_at_depth([x as f64, y as f64], depth);
                let beam = scale(normalize(panel.mm_to_lab(mm)), radius);
                let delta = quicken_index::linalg::sub(beam, s1);
                let inside = dot(delta, cs.e1).powi(2) + dot(delta, cs.e2).powi(2)
                    <= (3. * self.sigma_b * cs.radius).powi(2);
                let column = previous[i] || inside;
                if y != y0 && i > 0 {
                    result.push(if left || column {
                        FOREGROUND
                    } else {
                        BACKGROUND
                    });
                }
                previous[i] = inside;
                left = column;
            }
        }
        Ok(result)
    }
}

/// What [`corner_row`] needs to test pixel corners against the profile radius.
#[derive(Clone, Copy)]
struct Corners {
    origin: V3,
    fast: V3,
    slow: V3,
    pixel: [f64; 2],
    depth: f64,
    radius: f64,
    s1: V3,
    e1: V3,
    e2: V3,
    limit: f64,
}

impl Corners {
    /// The corner at pixel `(x, y)` in the operation order of
    /// `px_to_mm_at_depth`, `mm_to_lab`, `normalize` and `dot`.
    #[inline(always)]
    fn inside(&self, x: f64, y: f64) -> bool {
        let (o, f, s) = (self.origin, self.fast, self.slow);
        let lab =
            |m: [f64; 2]| std::array::from_fn::<f64, 3, _>(|k| o[k] + (f[k] * m[0] + s[k] * m[1]));
        let dot = |a: V3, b: V3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let unit = |v: V3| {
            let inv = 1.0 / dot(v, v).sqrt();
            [v[0] * inv, v[1] * inv, v[2] * inv]
        };
        let mut mm = [x * self.pixel[0], y * self.pixel[1]];
        if self.depth != 0. {
            let ray = unit(lab(mm));
            mm = [
                mm[0] - dot(ray, f) * self.depth,
                mm[1] - dot(ray, s) * self.depth,
            ];
        }
        let b = unit(lab(mm));
        let delta = std::array::from_fn(|k| b[k] * self.radius - self.s1[k]);
        dot(delta, self.e1).powi(2) + dot(delta, self.e2).powi(2) <= self.limit
    }
}

quicken_accel::multiversion! {
    /// Whether each corner `(x0 + i, y)` lies inside the profile radius.
    fn corner_row(g: &Corners, y: f64, x0: i32, out: &mut [bool]) {
        for (i, o) in out.iter_mut().enumerate() {
            *o = g.inside(f64::from(x0 + i as i32), y);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_plane_matches_reference() {
        for parallax in [None, Some((3.9, 0.45))] {
            let panel = Panel::new(
                [-160.3, 170.1, -210.7],
                [0.9999, 0.0141, 0.],
                [0.0141, -0.9999, 0.0017],
                [0.075; 2],
                [4148, 4362],
                parallax,
            )
            .unwrap();
            for (sigma_b, ray) in [
                (0.0005, [0.21, 0.13, -0.97]),
                (0.002, [-0.33, 0.41, -0.85]),
                (0.0003, [0.05, -0.62, -0.78]),
            ] {
                let scan = ScanGeometry {
                    panel: &panel,
                    beam: [0., 0., -1.0332],
                    axis: [1., 0., 0.],
                    frames: [0, 100],
                    oscillation: 0.1f64.to_radians(),
                    sigma_b,
                    sigma_m: 0.003,
                };
                let s1 = scale(normalize(ray), 1.0332);
                let geometry = scan.bounds(s1, 50.).unwrap();
                let plane = scan.mask_plane(s1, geometry.bbox).unwrap();
                assert_eq!(plane, scan.mask_plane_reference(s1, geometry.bbox).unwrap());
                assert!(plane.contains(&FOREGROUND) && plane.contains(&BACKGROUND));
            }
        }
    }

    #[test]
    fn padding_clips_only_the_scan_dimension() {
        let panel = Panel::new(
            [-50., 50., -100.],
            [1., 0., 0.],
            [0., -1., 0.],
            [1.; 2],
            [100; 2],
            None,
        )
        .unwrap();
        let scan = ScanGeometry {
            panel: &panel,
            beam: [0., 0., -1.],
            axis: [0., 1., 0.],
            frames: [20, 30],
            oscillation: 0.01,
            sigma_b: 0.005,
            sigma_m: 0.005,
        };
        let ray = [0.49, 0., -1.];
        let low = scan.bounds(ray, 16.5).unwrap();
        let high = scan.bounds(ray, 33.5).unwrap();
        assert_eq!(low.bbox[4..], [20, 21]);
        assert_eq!(high.bbox[4..], [29, 30]);
        assert!(low.bbox[1] > 100);
        assert_eq!(low.partiality, high.partiality);
        let centre = scan.bounds(ray, 25.).unwrap();
        assert_eq!(centre.bbox[4..], [23, 27]);
        let plane = scan.mask_plane(ray, centre.bbox).unwrap();
        assert!(plane.contains(&FOREGROUND) && plane.contains(&BACKGROUND));
        let spindle = ScanGeometry {
            axis: [1., 0., 0.],
            ..scan
        }
        .bounds(ray, 25.)
        .unwrap();
        assert_eq!(spindle.bbox[4..], [20, 30]);
        assert_eq!(spindle.partiality, 0.);
    }
}
