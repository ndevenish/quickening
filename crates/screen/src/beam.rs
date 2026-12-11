//! Dataset beam-centre estimates from the spots of many frames (docs/spotfinding.md
//! §4): with random crystal orientations the accumulated spot positions are
//! rotationally symmetric about the true beam centre.
//!
//! - **Virtual powder:** the accumulated spots form rings at the lattice's low-order
//!   d-spacings; find and fit them as for one frame's spotty rings
//!   ([`crate::rings::RingGeometry::spot_rings`]).
//! - **Point symmetry:** the accumulated density is symmetric under 180° rotation about
//!   the centre `c`: maximise the mean density at the reflected positions `2c − p`
//!   over the usable detector.
//!
//! [`SpotCloud`] keeps a bounded uniform sample of the spots, tagged by frame parity so
//! that each estimate can be repeated on the even and odd frames for an uncertainty.

use crate::rings::{Offset, RingGeometry, fit_centre};

/// A bounded uniform sample (reservoir) of spot centroids from many frames.
#[derive(Debug, Clone)]
pub struct SpotCloud {
    cap: usize,
    seen: u64,
    rng: u64,
    /// `(x, y, odd frame)`.
    points: Vec<(f32, f32, bool)>,
}

impl SpotCloud {
    pub fn new(cap: usize) -> SpotCloud {
        SpotCloud {
            cap,
            seen: 0,
            rng: 0x9E37_79B9_7F4A_7C15,
            points: Vec::new(),
        }
    }

    /// Add frame `frame`'s spot centroids.
    pub fn add(&mut self, frame: usize, spots: &[(f32, f32)]) {
        for &(x, y) in spots {
            let p = (x, y, frame % 2 == 1);
            self.seen += 1;
            if self.points.len() < self.cap {
                self.points.push(p);
            } else {
                self.rng = self
                    .rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let j = (self.rng >> 1) % self.seen;
                if (j as usize) < self.cap {
                    self.points[j as usize] = p;
                }
            }
        }
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// The fraction of the points in 2×2-pixel cells holding at least 5 points and
    /// over 20 times the mean of their 8 px annulus about `centre`. With random crystal
    /// orientations the density is rotationally symmetric: even rings (smeared over
    /// a few pixels if `centre` is off) raise a whole annulus. With a preferred
    /// orientation (or fixed-pattern pixels) spots repeat at the same few positions,
    /// and the dataset estimates, which assume the symmetry, do not apply.
    pub fn recurrence(&self, centre: (f64, f64)) -> f64 {
        let n = self.recurrent(centre).iter().filter(|&&r| r).count();
        n as f64 / self.points.len().max(1) as f64
    }

    /// Per point, whether it is in a recurrent cell ([`Self::recurrence`]'s rule).
    pub fn recurrent(&self, centre: (f64, f64)) -> Vec<bool> {
        const ANNULUS: f64 = 8.0;
        let cell = |p: &(f32, f32, bool)| ((p.0 / 2.0).floor() as i32, (p.1 / 2.0).floor() as i32);
        let annulus = |p: &(f32, f32, bool)| {
            ((f64::from(p.0) - centre.0).hypot(f64::from(p.1) - centre.1) / ANNULUS) as usize
        };
        let mut cells: std::collections::HashMap<(i32, i32), u32> = Default::default();
        let mut radial: Vec<f64> = Vec::new();
        for p in &self.points {
            *cells.entry(cell(p)).or_default() += 1;
            let b = annulus(p);
            if radial.len() <= b {
                radial.resize(b + 1, 0.0);
            }
            radial[b] += 1.0;
        }
        // Mean points per 2×2 cell over each annulus (no mask: an underestimate of
        // the density where the detector covers only part of it).
        let mean = |b: usize| {
            let (r0, r1) = (b as f64 * ANNULUS, (b + 1) as f64 * ANNULUS);
            4.0 * radial[b] / (std::f64::consts::PI * (r1 * r1 - r0 * r0))
        };
        self.points
            .iter()
            .map(|p| {
                let c = f64::from(cells[&cell(p)]);
                c >= 5.0 && c > 20.0 * mean(annulus(p))
            })
            .collect()
    }

    /// The points of the even frames, the odd frames, or all, leaving out those where
    /// `keep` is false.
    fn points_where(&self, odd: Option<bool>, keep: &[bool]) -> Vec<(f64, f64)> {
        self.points
            .iter()
            .zip(keep)
            .filter(|(p, k)| **k && odd.is_none_or(|o| p.2 == o))
            .map(|(p, _)| (f64::from(p.0), f64::from(p.1)))
            .collect()
    }

    /// The points of the even frames, the odd frames, or all.
    pub fn points(&self, odd: Option<bool>) -> Vec<(f64, f64)> {
        self.points
            .iter()
            .filter(|p| odd.is_none_or(|o| p.2 == o))
            .map(|p| (f64::from(p.0), f64::from(p.1)))
            .collect()
    }
}

/// For rotation data: one reflection is recorded on several consecutive images, so
/// each would count several times and every spot would "recur". This follows each
/// reflection across consecutive images (a spot within [`SweepDedup::RADIUS`] px of one
/// on the previous image continues it) and gives it once, at the **mean** of its
/// positions, tagged with its first image.
///
/// Not the first image's position: while in diffraction a spot drifts by about
/// λ²/(2d²) rad per radian of rotation, the same way all over the detector to first
/// order, so leading-edge positions would shift the symmetric centre by half a rocking
/// width of drift (~0.2–0.5 px). The middle of the run is where the reflection crosses
/// the Ewald sphere.
#[derive(Debug, Clone, Default)]
pub struct SweepDedup {
    prev_image: Option<usize>,
    open: Vec<Run>,
    /// 2×2-pixel cell → index into `open`, for the last image's positions.
    cells: std::collections::HashMap<(i32, i32), usize>,
}

/// One reflection's run of consecutive images.
#[derive(Debug, Clone, Copy)]
struct Run {
    first: usize,
    sum_x: f64,
    sum_y: f64,
    n: u32,
    /// The position on the latest image, for matching the next.
    last: (f32, f32),
}

impl Run {
    fn mean(&self) -> (usize, (f32, f32)) {
        let n = f64::from(self.n);
        (
            self.first,
            ((self.sum_x / n) as f32, (self.sum_y / n) as f32),
        )
    }
}

impl SweepDedup {
    /// Spots this close to one on the previous image are the same reflection.
    pub const RADIUS: f32 = 2.0;

    pub fn new() -> SweepDedup {
        SweepDedup::default()
    }

    fn cell(x: f32, y: f32) -> (i32, i32) {
        ((x / 2.0).floor() as i32, (y / 2.0).floor() as i32)
    }

    /// Add `image`'s spots; returns the reflections whose runs ended before it, as
    /// `(first image, (x, y))`. Images must come in increasing order; a gap ends every
    /// open run.
    pub fn add(&mut self, image: usize, spots: &[(f32, f32)]) -> Vec<(usize, (f32, f32))> {
        let follows = self.prev_image.is_some_and(|p| p + 1 == image);
        let r = (Self::RADIUS / 2.0).ceil() as i32;
        let mut next: Vec<Run> = Vec::with_capacity(spots.len());
        let mut taken = vec![false; self.open.len()];
        for &(x, y) in spots {
            let (cx, cy) = Self::cell(x, y);
            let run = follows
                .then(|| {
                    (-r..=r)
                        .flat_map(|dy| (-r..=r).map(move |dx| (cx + dx, cy + dy)))
                        .filter_map(|c| self.cells.get(&c).copied())
                        .find(|&k| !taken[k])
                })
                .flatten();
            match run {
                Some(k) => {
                    taken[k] = true;
                    let o = self.open[k];
                    next.push(Run {
                        sum_x: o.sum_x + f64::from(x),
                        sum_y: o.sum_y + f64::from(y),
                        n: o.n + 1,
                        last: (x, y),
                        ..o
                    });
                }
                None => next.push(Run {
                    first: image,
                    sum_x: f64::from(x),
                    sum_y: f64::from(y),
                    n: 1,
                    last: (x, y),
                }),
            }
        }
        let ended: Vec<(usize, (f32, f32))> = self
            .open
            .iter()
            .zip(&taken)
            .filter(|(_, t)| !**t)
            .map(|(o, _)| o.mean())
            .collect();
        self.cells = next
            .iter()
            .enumerate()
            .map(|(k, o)| (Self::cell(o.last.0, o.last.1), k))
            .collect();
        self.open = next;
        self.prev_image = Some(image);
        ended
    }

    /// The reflections still open at the end of the data.
    pub fn finish(&mut self) -> Vec<(usize, (f32, f32))> {
        self.cells.clear();
        self.prev_image = None;
        self.open.drain(..).map(|o| o.mean()).collect()
    }
}

/// An estimate and its uncertainty from the even/odd split: `sigma` is half the
/// distance between the two halves' estimates (NaN if a half fails).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    /// Offset from the header centre (px).
    pub dx: f64,
    pub dy: f64,
    pub sigma: f64,
    /// Points used.
    pub n: usize,
}

fn with_halves(
    cloud: &SpotCloud,
    keep: &[bool],
    f: impl Fn(&[(f64, f64)]) -> Option<(f64, f64)>,
) -> Option<Estimate> {
    let all = cloud.points_where(None, keep);
    let (dx, dy) = f(&all)?;
    let halves: Vec<Option<(f64, f64)>> = [false, true]
        .iter()
        .map(|&o| f(&cloud.points_where(Some(o), keep)))
        .collect();
    let sigma = match (halves[0], halves[1]) {
        (Some(a), Some(b)) => (a.0 - b.0).hypot(a.1 - b.1) / 2.0,
        _ => f64::NAN,
    };
    Some(Estimate {
        dx,
        dy,
        sigma,
        n: all.len(),
    })
}

/// The virtual-powder estimate: rings in the accumulated spots, fitted as concentric
/// circles.
pub fn virtual_powder(geometry: &RingGeometry, cloud: &SpotCloud) -> Option<Estimate> {
    with_halves(cloud, &vec![true; cloud.len()], |pts| {
        let (rings, members, start) = geometry.spot_rings(pts);
        let mut obs = Vec::new();
        for (k, m) in members.into_iter().enumerate() {
            obs.extend(m.into_iter().map(|o| crate::rings::Obs { ring: k, ..o }));
        }
        let f: Offset = fit_centre(&obs, rings.len(), start)?;
        let (dx, dy) = (f.dx - geometry.centre.0, f.dy - geometry.centre.1);
        (dx.hypot(dy) <= geometry.max_offset()).then_some((dx, dy))
    })
}

/// A blurred image on the pixel grid, read with bilinear interpolation.
struct Field {
    w: usize,
    h: usize,
    v: Vec<f32>,
}

impl Field {
    fn blurred(w: usize, h: usize, mut v: Vec<f32>, sigma: f64) -> Field {
        let r = (3.0 * sigma).ceil() as isize;
        let k: Vec<f32> = (-r..=r)
            .map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp() as f32)
            .collect();
        let norm: f32 = k.iter().sum();
        let k: Vec<f32> = k.iter().map(|x| x / norm).collect();
        let mut tmp = vec![0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut a = 0.0;
                for (j, kk) in k.iter().enumerate() {
                    let xx = x as isize + j as isize - r;
                    if xx >= 0 && (xx as usize) < w {
                        a += kk * v[y * w + xx as usize];
                    }
                }
                tmp[y * w + x] = a;
            }
        }
        for y in 0..h {
            for x in 0..w {
                let mut a = 0.0;
                for (j, kk) in k.iter().enumerate() {
                    let yy = y as isize + j as isize - r;
                    if yy >= 0 && (yy as usize) < h {
                        a += kk * tmp[yy as usize * w + x];
                    }
                }
                v[y * w + x] = a;
            }
        }
        Field { w, h, v }
    }

    /// The value at pixel coordinate `(x, y)` (pixel centres at `+0.5`), or `None`
    /// off the grid.
    fn at(&self, x: f64, y: f64) -> Option<f64> {
        let (fx, fy) = (x - 0.5, y - 0.5);
        if fx < 0.0 || fy < 0.0 {
            return None;
        }
        let (x0, y0) = (fx as usize, fy as usize);
        if x0 + 1 >= self.w || y0 + 1 >= self.h {
            return None;
        }
        let (tx, ty) = ((fx - x0 as f64) as f32, (fy - y0 as f64) as f32);
        let i = y0 * self.w + x0;
        let v = &self.v;
        let top = v[i] * (1.0 - tx) + v[i + 1] * tx;
        let bot = v[i + self.w] * (1.0 - tx) + v[i + self.w + 1] * tx;
        Some(f64::from(top * (1.0 - ty) + bot * ty))
    }
}

/// The point-symmetry estimate: the centre `c` within `max_offset` of `centre` that
/// maximises `Σ D(2c − p) / Σ M(2c − p)` over the points `p`, with `D` the blurred spot
/// density and `M` the blurred usable-pixel mask. A coarse search (σ = 2 px, 1 px
/// steps) then a fine one (σ = 1 px, ¼ px steps).
///
/// Two kinds of point are left out, because each can pull `c` onto itself rather than
/// onto the symmetry centre, and does so identically in both halves, so the even/odd
/// uncertainty would not show it: points in recurrent cells ([`SpotCloud::recurrent`];
/// a fixed feature such as direct-beam leakage, however small a fraction of all
/// spots), and points close enough to `centre` to reflect onto themselves for some
/// candidate (`|c − p| ≲ 3σ`), within `max_offset + 6` px.
pub fn point_symmetry(
    width: usize,
    height: usize,
    static_mask: Option<&[bool]>,
    centre: (f64, f64),
    cloud: &SpotCloud,
    max_offset: f64,
) -> Option<Estimate> {
    let mask: Vec<f32> = (0..width * height)
        .map(|i| f32::from(u8::from(static_mask.is_none_or(|m| m[i]))))
        .collect();
    let masks = [
        Field::blurred(width, height, mask.clone(), 2.0),
        Field::blurred(width, height, mask, 1.0),
    ];
    let exclusion = max_offset + 6.0;
    let near = cloud
        .points_where(None, &vec![true; cloud.len()])
        .into_iter()
        .map(|(x, y)| (x - centre.0).hypot(y - centre.1) <= exclusion);
    let keep: Vec<bool> = cloud
        .recurrent(centre)
        .into_iter()
        .zip(near)
        .map(|(r, n)| !r && !n)
        .collect();
    with_halves(cloud, &keep, |pts| {
        if pts.len() < 100 {
            return None;
        }
        let mut density = vec![0f32; width * height];
        for &(x, y) in pts {
            if x >= 0.0 && y >= 0.0 && (x as usize) < width && (y as usize) < height {
                density[y as usize * width + x as usize] += 1.0;
            }
        }
        let fields = [
            Field::blurred(width, height, density.clone(), 2.0),
            Field::blurred(width, height, density, 1.0),
        ];
        let score = |level: usize, c: (f64, f64)| -> f64 {
            let (mut d, mut m) = (0.0, 0.0);
            for &(x, y) in pts {
                let (qx, qy) = (2.0 * c.0 - x, 2.0 * c.1 - y);
                if let (Some(a), Some(b)) = (fields[level].at(qx, qy), masks[level].at(qx, qy)) {
                    d += a;
                    m += b;
                }
            }
            if m > 0.0 { d / m } else { f64::NAN }
        };
        let search = |level: usize, around: (f64, f64), half: f64, step: f64| {
            let n = (half / step).round() as i32;
            let mut best = (f64::NEG_INFINITY, around);
            for j in -n..=n {
                for i in -n..=n {
                    let c = (
                        around.0 + f64::from(i) * step,
                        around.1 + f64::from(j) * step,
                    );
                    let s = score(level, c);
                    if s > best.0 {
                        best = (s, c);
                    }
                }
            }
            best.1
        };
        let coarse = search(0, centre, max_offset, 1.0);
        // A maximum on the edge of the search is no estimate: the density is not
        // point-symmetric (e.g. preferred orientation) or the offset is larger.
        if (coarse.0 - centre.0).abs().max((coarse.1 - centre.1).abs()) >= max_offset - 0.5 {
            return None;
        }
        let fine = search(1, coarse, 1.5, 0.25);
        Some((fine.0 - centre.0, fine.1 - centre.1))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rings::RingParams;
    use std::f64::consts::TAU;

    struct Rng(u64);
    impl Rng {
        /// splitmix64: consecutive outputs are independent enough to build points
        /// from several draws (an LCG's are not, and its points repeat).
        fn uniform(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
    }

    const W: usize = 600;

    /// Spots from many frames about `truth`: a rotationally symmetric density falling
    /// with radius, with powder-like concentrations at a few radii, inside a detector
    /// with a gap row band and an off-centre beamstop shadow.
    fn cloud(truth: (f64, f64), frames: usize) -> (SpotCloud, Vec<bool>) {
        let mut mask = vec![true; W * W];
        for y in 0..W {
            for x in 0..W {
                if (350..370).contains(&y) || (x as f64 - 300.0).hypot(y as f64 - 320.0) < 30.0 {
                    mask[y * W + x] = false;
                }
            }
        }
        let mut rng = Rng(3);
        let mut c = SpotCloud::new(200_000);
        for f in 0..frames {
            let mut spots = Vec::new();
            for _ in 0..60 {
                let r = if rng.uniform() < 0.3 {
                    [80.0, 130.0, 190.0][(rng.uniform() * 3.0) as usize] + (rng.uniform() - 0.5)
                } else {
                    40.0 + 260.0 * rng.uniform().sqrt()
                };
                let phi = rng.uniform() * TAU;
                let (x, y) = (truth.0 + r * phi.cos(), truth.1 + r * phi.sin());
                if x >= 0.0
                    && y >= 0.0
                    && x < W as f64
                    && y < W as f64
                    && mask[y as usize * W + x as usize]
                {
                    spots.push((x as f32, y as f32));
                }
            }
            c.add(f, &spots);
        }
        (c, mask)
    }

    #[test]
    fn point_symmetry_recovers_offset() {
        let truth = (306.0, 295.0);
        let (c, mask) = cloud(truth, 300);
        let e = point_symmetry(W, W, Some(&mask), (300.0, 300.0), &c, 16.0).unwrap();
        eprintln!("{e:?}");
        assert!(
            (e.dx - 6.0).abs() < 0.5 && (e.dy + 5.0).abs() < 0.5,
            "{e:?}"
        );
        assert!(e.sigma < 1.0);
    }

    /// A fixed feature near the beam (direct-beam leakage, a beamstop edge) found on
    /// most frames: one pixel with ~1% of all spots, 11 px from the header centre.
    /// Points there reflect onto themselves when the candidate centre sits on them, so
    /// unless they are dropped the search locks onto the cluster (as on dials_data
    /// lysozyme_ssx_25keV: (+3.5, −11) px against a refined (+2.6, +0.5), docs/
    /// validation.md), and both halves agree, so the uncertainty hides it.
    #[test]
    fn point_symmetry_ignores_a_fixed_cluster_near_the_beam() {
        let truth = (306.0, 295.0);
        let (mut c, mask) = cloud(truth, 300);
        let hot = (301.3f32, 289.2f32);
        for f in 0..300 {
            c.add(f, &[hot; 3]);
        }
        assert!(
            c.recurrence(truth) < 0.3,
            "the dataset check must not catch it"
        );
        let e = point_symmetry(W, W, Some(&mask), (300.0, 300.0), &c, 16.0).unwrap();
        eprintln!("{e:?}");
        assert!(
            (e.dx - 6.0).abs() < 0.5 && (e.dy + 5.0).abs() < 0.5,
            "{e:?}"
        );
    }

    #[test]
    fn virtual_powder_recovers_offset() {
        let truth = (306.0, 295.0);
        let (c, mask) = cloud(truth, 300);
        let centre = (300.0, 300.0);
        let g = RingGeometry::new(
            W,
            W,
            centre,
            Some(&mask),
            |x, y| 1000.0 / (x - centre.0).hypot(y - centre.1).max(1.0),
            RingParams::default(),
        );
        let e = virtual_powder(&g, &c).unwrap();
        eprintln!("{e:?}");
        assert!(
            (e.dx - 6.0).abs() < 0.3 && (e.dy + 5.0).abs() < 0.3,
            "{e:?}"
        );
    }

    #[test]
    fn recurrence() {
        let (c, _) = cloud((300.0, 300.0), 300);
        for centre in [(300.0, 300.0), (310.0, 292.0)] {
            let r = c.recurrence(centre);
            assert!(r < 0.05, "{centre:?}: {r}");
        }
        let mut c = SpotCloud::new(1000);
        for f in 0..100 {
            c.add(f, &[(10.5, 20.5), (100.0 + f as f32 * 3.0, 50.0)]);
        }
        assert!((c.recurrence((0.0, 0.0)) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn sweep_dedup_gives_each_reflection_once_at_its_mean() {
        let mut d = SweepDedup::new();
        // A reflection on images 10–12 drifting a pixel per image, a second on 11 only.
        assert!(d.add(10, &[(100.0, 50.0)]).is_empty());
        assert!(d.add(11, &[(101.0, 50.0), (300.0, 40.0)]).is_empty());
        // On 12 the second has ended; the first continues.
        assert_eq!(d.add(12, &[(102.0, 50.0)]), vec![(11, (300.0, 40.0))]);
        // A gap ends the first, at the mean of 100, 101, 102.
        assert_eq!(d.add(14, &[(150.0, 60.0)]), vec![(10, (101.0, 50.0))]);
        // Further than RADIUS (in 2 px cells) is a different reflection: the one from
        // image 14 ends.
        assert_eq!(d.add(15, &[(158.0, 60.0)]), vec![(14, (150.0, 60.0))]);
        assert_eq!(d.finish(), vec![(15, (158.0, 60.0))]);
    }

    #[test]
    fn reservoir_is_bounded() {
        let mut c = SpotCloud::new(100);
        for f in 0..50 {
            c.add(f, &[(1.0, 2.0); 10]);
        }
        assert_eq!(c.len(), 100);
        assert_eq!(c.seen, 500);
    }
}
