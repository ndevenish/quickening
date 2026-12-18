//! Rotation prediction. Matrices here include setting, spindle and fixed rotations.
use quicken_index::detector::Panel;
use quicken_index::linalg::{
    M3, V3, add, col, dot, inverse, mat_vec, norm, norm_sq, normalize, scale, sub,
};
use quicken_index::symmetry::SpaceGroup;

#[derive(Clone, Copy, Debug)]
pub struct Boundary {
    pub a: M3,
    pub s0: V3,
}

/// Solve |s + r + t v|² = |s|², choosing the crossing in the image.
fn distance(s: V3, r: V3, v: V3) -> Option<f64> {
    let a = norm_sq(v);
    let b = dot(add(s, r), v);
    let c = norm_sq(r) + 2. * dot(s, r);
    let q = -b - (b * b - a * c).sqrt().copysign(b);
    [q / a, c / q].into_iter().find(|x| (0.0..=1.).contains(x))
}

#[derive(Debug, Clone, Copy)]
pub struct Prediction {
    pub hkl: [i32; 3],
    pub entering: bool,
    pub s1: V3,
    pub xyz_px: V3,
    pub xyz_mm: V3,
}

pub fn detector_limit(panel: &Panel, s0: V3) -> f64 {
    let [w, h] = panel.image_size.map(|n| n as f64);
    [[0., 0.], [w, 0.], [0., h], [w, h]]
        .into_iter()
        .map(|px| {
            let s1 = scale(normalize(panel.mm_to_lab(panel.px_to_mm(px))), norm(s0));
            1. / norm(sub(s1, s0))
        })
        .fold(f64::INFINITY, f64::min)
}

/// An integer interval of l inside the Ewald sphere for one (h,k) rod.
/// The symmetric difference of the two boundary intervals contains all
/// crossings, including when the rod is tangent at one end of the step.
fn inside(b: Boundary, h: i32, k: i32) -> [i32; 2] {
    let origin = add(b.s0, mat_vec(&b.a, [h as f64, k as f64, 0.]));
    let l = col(&b.a, 2);
    let a = norm_sq(l);
    let p = dot(origin, l);
    let det = p * p - a * (norm_sq(origin) - norm_sq(b.s0));
    if det <= 0. {
        return [0, 0];
    }
    let r = det.sqrt();
    [
        ((-p - r) / a).floor() as i32 + 1,
        ((-p + r) / a).ceil() as i32,
    ]
}

#[derive(Debug)]
pub struct Image<'a> {
    pub panel: &'a Panel,
    pub group: &'a SpaceGroup,
    pub boundaries: [Boundary; 2],
    pub frame: i32,
    /// Start and width in radians.
    pub phi: [f64; 2],
    pub d_min: f64,
}

impl Image<'_> {
    pub fn predict(&self) -> Result<Vec<Prediction>, String> {
        let [a, b] = self.boundaries;
        let inv = inverse(&a.a).ok_or("singular scan-point matrix")?;
        let bounds = inv.map(|row| (norm(row) / self.d_min).ceil() as i32);
        let mut out = Vec::new();
        for h in -bounds[0]..=bounds[0] {
            for k in -bounds[1]..=bounds[1] {
                let [u, v] = inside(a, h, k);
                let [x, y] = inside(b, h, k);
                let mut edges = [u, v, x, y];
                edges.sort_unstable();
                for pair in edges.as_chunks::<2>().0 {
                    for l in pair[0].max(-bounds[2])..pair[1].min(bounds[2] + 1) {
                        let hkl = [h, k, l];
                        if !self.group.is_absent(hkl)
                            && let Some(pred) = self.ray(hkl)
                        {
                            out.push(pred);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    pub fn ray(&self, hkl: [i32; 3]) -> Option<Prediction> {
        let [a, b] = self.boundaries;
        let h = hkl.map(f64::from);
        let r = mat_vec(&a.a, h);
        let end = mat_vec(&b.a, h);
        let entering = norm(add(r, a.s0)) >= norm(a.s0);
        if entering == (norm(add(end, b.s0)) >= norm(b.s0))
            || norm_sq(r) > self.d_min.recip().powi(2)
        {
            return None;
        }
        let dr = sub(end, r);
        let t = distance(a.s0, r, dr)?;
        let (alpha, s0) = if a.s0 == b.s0 {
            (t, a.s0)
        } else {
            let back = distance(b.s0, end, scale(dr, -1.))?;
            let alpha = t / (t + back);
            let start = normalize(a.s0);
            let beam = add(start, scale(sub(normalize(b.s0), start), alpha));
            (alpha, scale(beam, 0.5 * (norm(a.s0) + norm(b.s0))))
        };
        self.intersection(hkl, entering, add(add(r, scale(dr, alpha)), s0), alpha)
    }

    fn intersection(
        &self,
        hkl: [i32; 3],
        entering: bool,
        s1: V3,
        alpha: f64,
    ) -> Option<Prediction> {
        let mm = self.panel.ray_intersection(s1)?;
        if !(0..2).all(|i| {
            mm[i] >= 0. && mm[i] < self.panel.pixel_size[i] * self.panel.image_size[i] as f64
        }) {
            return None;
        }
        let px = self.panel.mm_to_px(mm);
        Some(Prediction {
            hkl,
            entering,
            s1,
            xyz_px: [px[0], px[1], self.frame as f64 + alpha],
            xyz_mm: [mm[0], mm[1], self.phi[0] + self.phi[1] * alpha],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quicken_index::linalg::{axis_angle, mat_mul};
    #[test]
    fn integer_intervals_match_exhaustive_search() {
        let panel = Panel::new(
            [-90., 90., -100.],
            [1., 0., 0.],
            [0., -1., 0.],
            [0.1; 2],
            [1800; 2],
            None,
        )
        .unwrap();
        let group = SpaceGroup::from_name("P 1").unwrap();
        let base = [[0.09, 0.002, 0.], [0., 0.1, 0.003], [0., 0., 0.11]];
        let boundary = |angle, s0| Boundary {
            a: mat_mul(&axis_angle([1., 0., 0.], angle), &base),
            s0,
        };
        for beam in [[0., 0., -1.], [0.0001, 0., -1.00001]] {
            let image = Image {
                panel: &panel,
                group: &group,
                frame: 101,
                phi: [0.45, 0.05],
                boundaries: [boundary(0.45, [0., 0., -1.]), boundary(0.5, beam)],
                d_min: 1.5,
            };
            let mut brute = Vec::new();
            for h in -9..=9 {
                for k in -9..=9 {
                    for l in -9..=9 {
                        if let Some(p) = image.ray([h, k, l]) {
                            brute.push(p.hkl);
                        }
                    }
                }
            }
            assert!(!brute.is_empty());
            assert_eq!(
                image
                    .predict()
                    .unwrap()
                    .iter()
                    .map(|p| p.hkl)
                    .collect::<Vec<_>>(),
                brute
            );
        }
    }
}
