//! Reference profiles for rotation integration, as DIALS' `gaussian_rs`
//! modeller: each reference spot is transformed into an 11³ grid in the
//! Kabsch frame and added to the nearest profiles of a 3 × 3 detector grid
//! × 5° scan steps. Sources are in DIALS `algorithms/profile_model/`
//! (`gaussian_rs/transform/`, `modeller/grid_sampler.h`,
//! `modeller/empirical_modeller.h`) and `algorithms/polygon/`.
use quicken_index::{
    detector::Panel,
    linalg::{V3, cross, dot, norm, normalize, scale, sub},
};

/// Half the profile grid width (`grid_size`).
pub const HALF: usize = 5;
/// Profile grid points per axis.
pub const GRID: usize = 2 * HALF + 1;
/// Profile grid points.
pub const POINTS: usize = GRID * GRID * GRID;

/// DIALS `TransformSpec` with the frame mapping parameters. Angles are in
/// radians and frames are zero-based.
#[derive(Debug, Clone, Copy)]
pub struct Spec {
    pub sigma_b: f64,
    pub sigma_m: f64,
    /// Profile extent in sigmas: the box n_sigma (3) × 1.5.
    pub n_sigma: f64,
    pub first_frame: i32,
    pub first_angle: f64,
    pub oscillation: f64,
}

impl Spec {
    /// Grid steps along e3, e2 and e1, in DIALS' order.
    fn steps(&self) -> [f64; 3] {
        let d = HALF as f64 + 0.5;
        [
            self.sigma_m * self.n_sigma / d,
            self.sigma_b * self.n_sigma / d,
            self.sigma_b * self.n_sigma / d,
        ]
    }

    /// `MapFramesForward`: for each frame of the box, the fraction of its
    /// intensity falling into each e3 grid point, as `[frame][e3]`.
    pub fn map_frames(&self, frames: [i32; 2], phi: f64, zeta: f64) -> Result<Vec<f64>, String> {
        let [j0, j1] = frames;
        if j1 <= j0 || zeta == 0. || self.sigma_m <= 0. {
            return Err("invalid frame mapping".into());
        }
        let step = 2. * self.sigma_m * self.n_sigma / GRID as f64;
        let sigr2 = zeta.abs() / (std::f64::consts::SQRT_2 * self.sigma_m);
        let erf = libm::erf;
        let mut fraction = Vec::with_capacity((j1 - j0) as usize * GRID);
        for j in j0..j1 {
            let aj = self.first_angle + (j - self.first_frame) as f64 * self.oscillation;
            let bj = aj + self.oscillation;
            let integral = erf((bj - phi) * sigr2) - erf((aj - phi) * sigr2);
            if integral == 0. {
                fraction.extend([0.; GRID]);
                continue;
            }
            let reciprocal = 1. / integral;
            for v3 in 0..GRID as i32 {
                let offset = (v3 - HALF as i32) as f64;
                let mut b = ((offset - 0.5) * step) / zeta + phi;
                let mut a = ((offset + 0.5) * step) / zeta + phi;
                if a > b {
                    std::mem::swap(&mut a, &mut b);
                }
                let (a, b) = (a.max(aj), b.min(bj));
                fraction.push(if a >= b {
                    0.
                } else {
                    (erf((b - phi) * sigr2) - erf((a - phi) * sigr2)) * reciprocal
                });
            }
        }
        Ok(fraction)
    }
}

impl Spec {
    /// `MapFramesReverse`: for each e3 grid point, the fraction of its
    /// profile falling on each frame of the box, as `[e3][frame]`.
    fn map_frames_reverse(
        &self,
        frames: [i32; 2],
        phi: f64,
        zeta: f64,
    ) -> Result<Vec<f64>, String> {
        let [j0, j1] = frames;
        if j1 <= j0 || zeta == 0. || self.sigma_m <= 0. {
            return Err("invalid frame mapping".into());
        }
        let step = 2. * self.sigma_m * self.n_sigma / GRID as f64;
        let sigr2 = zeta.abs() / (std::f64::consts::SQRT_2 * self.sigma_m);
        let erf = libm::erf;
        let mut fraction = Vec::with_capacity((j1 - j0) as usize * GRID);
        for v3 in -(HALF as i32)..=HALF as i32 {
            let mut b = ((v3 as f64 - 0.5) * step) / zeta + phi;
            let mut a = ((v3 as f64 + 0.5) * step) / zeta + phi;
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            let integral = erf((b - phi) * sigr2) - erf((a - phi) * sigr2);
            if integral == 0. {
                fraction.extend((j0..j1).map(|_| 0.));
                continue;
            }
            let reciprocal = 1. / integral;
            for j in j0..j1 {
                let aj = self.first_angle + (j - self.first_frame) as f64 * self.oscillation;
                let bj = aj + self.oscillation;
                let (lo, hi) = (a.max(aj), b.min(bj));
                fraction.push(if lo >= hi {
                    0.
                } else {
                    (erf((hi - phi) * sigr2) - erf((lo - phi) * sigr2)) * reciprocal
                });
            }
        }
        Ok(fraction)
    }

    /// The transform's mask: e3 planes whose profile the box's frames
    /// cover by more than 0.99.
    pub fn grid_mask(&self, frames: [i32; 2], phi: f64, zeta: f64) -> Result<Vec<bool>, String> {
        let depth = (frames[1] - frames[0]) as usize;
        let reverse = self.map_frames_reverse(frames, phi, zeta)?;
        let mut mask = vec![false; POINTS];
        for (kk, plane) in mask
            .as_chunks_mut::<{ GRID * GRID }>()
            .0
            .iter_mut()
            .enumerate()
        {
            let covered: f64 = reverse[kk * depth..(kk + 1) * depth].iter().sum();
            if covered > 0.99 {
                plane.fill(true);
            }
        }
        Ok(mask)
    }
}

/// The local frame of one reflection (DIALS `CoordinateSystem`).
#[derive(Debug, Clone, Copy)]
pub struct Kabsch {
    pub s1: V3,
    pub e1: V3,
    pub e2: V3,
    pub zeta: f64,
    pub phi: f64,
}

impl Kabsch {
    /// `axis` is the goniometer axis with the setting rotation applied.
    pub fn new(axis: V3, s0: V3, s1: V3, phi: f64) -> Self {
        let e1 = normalize(cross(s1, s0));
        let e2 = normalize(cross(s1, e1));
        Self {
            s1,
            e1,
            e2,
            zeta: dot(normalize(axis), e1),
            phi,
        }
    }
}

type Point = [f64; 2];

fn area(poly: &[Point]) -> f64 {
    let Some(&last) = poly.last() else {
        return 0.;
    };
    let mut a = 0.;
    let mut v0 = last;
    for &v1 in poly {
        a += v0[0] * v1[1] - v1[0] * v0[1];
        v0 = v1;
    }
    a * 0.5
}

fn inside(p: Point, e1: Point, e2: Point) -> bool {
    (e2[0] - e1[0]) * (p[1] - e1[1]) > (e2[1] - e1[1]) * (p[0] - e1[0])
}

fn intersection(p1: Point, p2: Point, e1: Point, e2: Point) -> Point {
    let dc = [e1[0] - e2[0], e1[1] - e2[1]];
    let dp = [p1[0] - p2[0], p1[1] - p2[1]];
    let n1 = e1[0] * e2[1] - e1[1] * e2[0];
    let n2 = p1[0] * p2[1] - p1[1] * p2[0];
    let n4 = 1.0 / (dc[0] * dp[1] - dc[1] * dp[0]);
    [
        (n1 * dp[0] - n2 * dc[0]) * n4,
        (n1 * dp[1] - n2 * dc[1]) * n4,
    ]
}

/// Area of a quad clipped to the unit cell at (i, j), by DIALS'
/// `sutherland_hodgman_simple_convex` (at most eight vertices).
fn cell_overlap(quad: &[Point; 4], i: f64, j: f64) -> f64 {
    let cell = [[i, j], [i + 1., j], [i + 1., j + 1.], [i, j + 1.]];
    let mut a = [[0.; 2]; 8];
    let mut b = [[0.; 2]; 8];
    a[..4].copy_from_slice(quad);
    let (mut input, mut output) = (&mut b, &mut a);
    let mut n = 4;
    let mut e1 = cell[3];
    for &e2 in &cell {
        std::mem::swap(&mut input, &mut output);
        let count = n;
        n = 0;
        if count == 0 {
            break;
        }
        let mut p1 = input[count - 1];
        for &p2 in &input[..count] {
            if inside(p2, e1, e2) {
                if !inside(p1, e1, e2) {
                    output[n] = intersection(p1, p2, e1, e2);
                    n += 1;
                }
                output[n] = p2;
                n += 1;
            } else if inside(p1, e1, e2) {
                output[n] = intersection(p1, p2, e1, e2);
                n += 1;
            }
            p1 = p2;
        }
        e1 = e2;
    }
    area(&output[..n])
}

/// DIALS `quad_to_grid` on the GRID × GRID e1/e2 plane: the grid cells a
/// pixel's quad overlaps, as (cell, fraction of the quad's area).
fn quad_to_grid(mut quad: [Point; 4], out: &mut Vec<(usize, f64)>) -> Result<(), String> {
    out.clear();
    let fold = |f: fn(f64, f64) -> f64, k: usize| quad.iter().map(|p| p[k]).reduce(f).unwrap();
    let x0 = (fold(f64::min, 0).floor() as i32).max(0);
    let y0 = (fold(f64::min, 1).floor() as i32).max(0);
    let x1 = (fold(f64::max, 0).ceil() as i32).min(GRID as i32);
    let y1 = (fold(f64::max, 1).ceil() as i32).min(GRID as i32);
    if x0 >= x1 || y0 >= y1 {
        return Ok(());
    }
    let mut target = area(&quad);
    if target == 0. {
        return Err("degenerate pixel in profile grid".into());
    }
    if target < 0. {
        quad.swap(0, 3);
        quad.swap(1, 2);
        target = -target;
    }
    for jj in y0..y1 {
        for ii in x0..x1 {
            let overlap = cell_overlap(&quad, ii as f64, jj as f64);
            if overlap > 0. {
                out.push((ii as usize + jj as usize * GRID, overlap / target));
            }
        }
    }
    Ok(())
}

/// One spot's pixels with its Valid-and-Foreground mask, in DIALS'
/// (z, y, x) order. Modelling passes background-subtracted data and no
/// background; fitting passes both separately.
#[derive(Debug, Clone, Copy)]
pub struct Pixels<'a> {
    pub bbox: [i32; 6],
    pub data: &'a [f64],
    pub background: Option<&'a [f64]>,
    pub mask: &'a [bool],
}

// Keep each cell's e3 axis contiguous during scatter. Independent lanes
// vectorize without changing the order of contributions to any grid point.
struct ForwardGrid(Vec<[f64; GRID]>);

impl ForwardGrid {
    fn new() -> Self {
        Self(vec![[0.; GRID]; GRID * GRID])
    }

    #[cfg(test)]
    fn add(&mut self, cell: usize, value: f64, weights: &[f64; GRID]) {
        self.add_range(cell, value, weights, 0..GRID);
    }

    /// [`Self::add`] over the lanes where a frame's weights can be nonzero.
    /// A lane starts at +0 and `x + ±0 == x` for every finite sum other
    /// than -0, which a column never holds, so skipped zero products
    /// leave every bit unchanged.
    #[inline]
    fn add_range(
        &mut self,
        cell: usize,
        value: f64,
        weights: &[f64; GRID],
        lanes: std::ops::Range<usize>,
    ) {
        let column = &mut self.0[cell];
        for k in lanes {
            column[k] += value * weights[k];
        }
    }

    fn into_planes(self) -> Vec<f64> {
        let mut planes = vec![0.; POINTS];
        for (cell, column) in self.0.into_iter().enumerate() {
            for (k, value) in column.into_iter().enumerate() {
                planes[k * GRID * GRID + cell] = value;
            }
        }
        planes
    }
}

/// DIALS `TransformForward`: the spot (and its background, if given)
/// mapped onto the profile grid, as `[e3][e2][e1]`.
pub fn transform(
    spec: &Spec,
    panel: &Panel,
    cs: &Kabsch,
    pixels: Pixels<'_>,
) -> Result<(Vec<f64>, Option<Vec<f64>>), String> {
    transform_with::<false>(spec, panel, cs, pixels)
}

/// The staged reference of [`transform`]: every e3 lane for every frame.
pub fn transform_reference(
    spec: &Spec,
    panel: &Panel,
    cs: &Kabsch,
    pixels: Pixels<'_>,
) -> Result<(Vec<f64>, Option<Vec<f64>>), String> {
    transform_with::<true>(spec, panel, cs, pixels)
}

/// The staged reference adds all `GRID` e3 lanes for every frame. A frame
/// overlaps a short run of e3 cells, so the kernel adds only that run
/// (see [`ForwardGrid::add_range`]); both give the same bits.
fn transform_with<const DENSE: bool>(
    spec: &Spec,
    panel: &Panel,
    cs: &Kabsch,
    pixels: Pixels<'_>,
) -> Result<(Vec<f64>, Option<Vec<f64>>), String> {
    let [x0, x1, y0, y1, z0, z1] = pixels.bbox;
    let (width, height, depth) = ((x1 - x0) as usize, (y1 - y0) as usize, (z1 - z0) as usize);
    if pixels.data.len() != width * height * depth
        || pixels.mask.len() != pixels.data.len()
        || pixels
            .background
            .is_some_and(|b| b.len() != pixels.data.len())
    {
        return Err("profile transform shoebox size mismatch".into());
    }
    let zfraction = spec.map_frames([z0, z1], cs.phi, cs.zeta)?;
    let steps = spec.steps();
    let centre = HALF as f64 + 0.5;
    let length = norm(cs.s1);
    let (e1, e2) = (scale(cs.e1, 1. / length), scale(cs.e2, 1. / length));
    let centroid = panel.mm_to_px(
        panel
            .ray_intersection(cs.s1)
            .ok_or("reference ray misses detector")?,
    );
    let depth_mm = panel.depth_at_pixel(centroid);
    let corners: Vec<Point> = (0..=height)
        .flat_map(|j| (0..=width).map(move |i| (i, j)))
        .map(|(i, j)| {
            let px = [(x0 + i as i32) as f64, (y0 + j as i32) as f64];
            let lab = panel.mm_to_lab(panel.px_to_mm_at_depth(px, depth_mm));
            let ds = sub(scale(normalize(lab), length), cs.s1);
            [
                centre + dot(e1, ds) / steps[2],
                centre + dot(e2, ds) / steps[1],
            ]
        })
        .collect();
    let [w, h] = panel.image_size.map(|n| n as i32);
    let mut profile = ForwardGrid::new();
    let mut background = pixels.background.map(|_| ForwardGrid::new());
    let (weights, remainder) = zfraction.as_chunks::<GRID>();
    debug_assert!(remainder.is_empty() && weights.len() == depth);
    let lanes: Vec<std::ops::Range<usize>> = weights
        .iter()
        .map(|w| {
            if DENSE {
                return 0..GRID;
            }
            match w.iter().position(|&v| v != 0.) {
                Some(lo) => lo..GRID - w.iter().rev().position(|&v| v != 0.).unwrap_or(0),
                None => 0..0,
            }
        })
        .collect();
    let mut matches = Vec::new();
    let plane = width * height;
    for j in 0..height {
        if !(0..h).contains(&(y0 + j as i32)) {
            continue;
        }
        for i in 0..width {
            if !(0..w).contains(&(x0 + i as i32)) {
                continue;
            }
            let c = |jj: usize, ii: usize| corners[jj * (width + 1) + ii];
            quad_to_grid(
                [c(j, i), c(j, i + 1), c(j + 1, i + 1), c(j + 1, i)],
                &mut matches,
            )?;
            for &(cell, fraction) in &matches {
                for (k, (zf, run)) in weights.iter().zip(&lanes).enumerate() {
                    let p = k * plane + j * width + i;
                    if !run.is_empty() && pixels.mask[p] {
                        profile.add_range(cell, pixels.data[p] * fraction, zf, run.clone());
                        if let (Some(out), Some(b)) = (&mut background, pixels.background) {
                            out.add_range(cell, b[p] * fraction, zf, run.clone());
                        }
                    }
                }
            }
        }
    }
    Ok((
        profile.into_planes(),
        background.map(ForwardGrid::into_planes),
    ))
}

/// DIALS `check1`, then the forward transform: the profile of a measured
/// reference spot, or None if DIALS would not model it. Pass 1 measures a
/// reference exactly as pass 2 does, so `m` comes from the single pass.
pub fn reference_profile(
    spec: &Spec,
    panel: &Panel,
    cs: &Kabsch,
    partiality: f64,
    m: &crate::rotation_pixels::Measurement,
) -> Result<Option<Vec<f64>>, String> {
    use crate::shoebox::{FOREGROUND, VALID};
    let [x0, x1, y0, y1, _, _] = m.pixels.bbox;
    let [w, h] = panel.image_size.map(|n| n as i32);
    let inside = x0 >= 0 && y0 >= 0 && x1 <= w && y1 <= h;
    if !(partiality > 0.99 && m.sum.success && inside && m.counts.invalid_foreground == 0) {
        return Ok(None);
    }
    let sb = &m.pixels;
    let data: Vec<f64> = sb
        .data
        .iter()
        .zip(&sb.background)
        .map(|(&d, &b)| f64::from(d) - f64::from(b))
        .collect();
    let mask: Vec<bool> = sb
        .mask
        .iter()
        .map(|&c| c & (VALID | FOREGROUND) == VALID | FOREGROUND)
        .collect();
    let pixels = Pixels {
        bbox: sb.bbox,
        data: &data,
        background: None,
        mask: &mask,
    };
    transform(spec, panel, cs, pixels).map(|(profile, _)| Some(profile))
}

/// A profile-fitted intensity (DIALS `ProfileFitter`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fit {
    pub intensity: f64,
    pub variance: f64,
    pub correlation: f64,
}

const LANES: usize = 8;

/// The grid points one ML iteration visits (masked, positive profile),
/// gathered once per fit: `d − b`, `p` and the variance floor `1e-10 + |b|`.
struct Active {
    signal: Vec<f64>,
    profile: Vec<f64>,
    floor: Vec<f64>,
}

impl Active {
    fn gather(d: &[f64], b: &[f64], m: &[bool], p: &[f64]) -> Self {
        let mut a = Self {
            signal: Vec::new(),
            profile: Vec::new(),
            floor: Vec::new(),
        };
        for i in 0..p.len() {
            if m[i] && p[i] > 0. {
                a.signal.push(d[i] - b[i]);
                a.profile.push(p[i]);
                a.floor.push(1e-10 + b[i].abs());
            }
        }
        a
    }
}

/// One point's terms of `Σ (d − b)·p/v` and `Σ p²/v`, `v = 1e-10 + |b| + |I₀p|`.
#[inline(always)]
fn ml_terms(signal: f64, p: f64, floor: f64, i0: f64) -> (f64, f64, bool) {
    let v = floor + (i0 * p).abs();
    (signal * p / v, p * p / v, v.is_nan() || v <= 0.)
}

#[inline(always)]
fn combine(l: [f64; LANES]) -> f64 {
    ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]))
}

quicken_accel::multiversion! {
    /// One ML iteration's sums, point `i` in lane `i % LANES`
    /// ([`ml_step_reference`] is its staged reference). None if a variance
    /// is not positive.
    fn ml_step(a: &Active, i0: f64) -> Option<(f64, f64)> {
        let (mut l1, mut l2) = ([0.0; LANES], [0.0; LANES]);
        let mut bad = false;
        let (s, _) = a.signal.as_chunks::<LANES>();
        let (p, _) = a.profile.as_chunks::<LANES>();
        let (f, _) = a.floor.as_chunks::<LANES>();
        for ((s, p), f) in s.iter().zip(p).zip(f) {
            for k in 0..LANES {
                let (t1, t2, b) = ml_terms(s[k], p[k], f[k], i0);
                l1[k] += t1;
                l2[k] += t2;
                bad |= b;
            }
        }
        let done = a.signal.len() / LANES * LANES;
        for i in done..a.signal.len() {
            let (t1, t2, b) = ml_terms(a.signal[i], a.profile[i], a.floor[i], i0);
            l1[i - done] += t1;
            l2[i - done] += t2;
            bad |= b;
        }
        (!bad).then(|| (combine(l1), combine(l2)))
    }
}

/// The staged scalar reference for [`ml_step`]: one point at a time.
fn ml_step_reference(a: &Active, i0: f64) -> Option<(f64, f64)> {
    let (mut l1, mut l2) = ([0.0; LANES], [0.0; LANES]);
    for i in 0..a.signal.len() {
        let (t1, t2, bad) = ml_terms(a.signal[i], a.profile[i], a.floor[i], i0);
        if bad {
            return None;
        }
        l1[i % LANES] += t1;
        l2[i % LANES] += t2;
    }
    Some((combine(l1), combine(l2)))
}

/// DIALS' single-profile `ProfileFitter::fit`, iterating the Poisson
/// maximum-likelihood estimate. Where DIALS asserts, this fails.
pub fn fit_profile(
    d: &[f64],
    b: &[f64],
    m: &[bool],
    p: &[f64],
    eps: f64,
    maxiter: usize,
) -> Result<Fit, String> {
    fit_profile_with(d, b, m, p, eps, maxiter, ml_step)
}

/// [`fit_profile`] with the given ML iteration sums.
fn fit_profile_with(
    d: &[f64],
    b: &[f64],
    m: &[bool],
    p: &[f64],
    eps: f64,
    maxiter: usize,
    step: fn(&Active, f64) -> Option<(f64, f64)>,
) -> Result<Fit, String> {
    let fail = |what: &str| Err(format!("profile fit failed: {what}"));
    let (mut sumd, mut sumb, mut sump) = (0., 0., 0.);
    for i in 0..m.len() {
        if m[i] {
            if p[i] < 0. {
                return fail("negative profile");
            }
            sumd += d[i];
            sumb += b[i];
            sump += p[i];
        }
    }
    if sumb < 0. || sumd < 0. || sump <= 0. || sumb.is_nan() || sumd.is_nan() || sump.is_nan() {
        return fail("nonpositive sums");
    }
    let mut i0 = sumd - sumb;
    let (mut intensity, mut variance) = (0., 0.);
    let mut niter = 0;
    let active = Active::gather(d, b, m, p);
    while niter < maxiter {
        let Some((sum1, sum2)) = step(&active, i0) else {
            return fail("nonpositive variance");
        };
        if sum2.is_nan() || sum2 <= 0. {
            return fail("empty profile");
        }
        intensity = sum1 / sum2;
        variance = intensity.abs() + sumb.abs();
        if (intensity - i0).abs() < eps {
            break;
        }
        i0 = intensity;
        niter += 1;
    }
    if niter >= maxiter {
        intensity = sumd - sumb;
        variance = intensity.abs() + sumb.abs();
    }
    if variance.is_nan() || variance < 0. || variance < intensity {
        return fail("variance below intensity");
    }
    // DIALS `compute_correlation`.
    let (mut xb, mut yb, mut count) = (0., 0., 0usize);
    for i in 0..p.len() {
        if m[i] {
            xb += intensity * p[i] + b[i];
            yb += d[i];
            count += 1;
        }
    }
    if count == 0 {
        return fail("no masked points");
    }
    xb /= count as f64;
    yb /= count as f64;
    let (mut sdxdy, mut sdx2, mut sdy2) = (0., 0., 0.);
    for i in 0..p.len() {
        if m[i] {
            let dx = (intensity * p[i] + b[i]) - xb;
            let dy = d[i] - yb;
            sdxdy += dx * dy;
            sdx2 += dx * dx;
            sdy2 += dy * dy;
        }
    }
    let correlation = if sdx2 > 0. && sdy2 > 0. {
        sdxdy / (sdx2.sqrt() * sdy2.sqrt())
    } else {
        0.
    };
    Ok(Fit {
        intensity,
        variance,
        correlation,
    })
}

/// DIALS `fit_reciprocal_space` for one measured reflection: the nearest
/// finalised profile fitted to the spot and its background in the Kabsch
/// grid. None where DIALS' fit throws and the reflection stays unfitted.
/// The caller skips reflections flagged `dont_integrate`.
pub fn fit_reflection(
    spec: &Spec,
    panel: &Panel,
    cs: &Kabsch,
    sampler: &Sampler,
    profiles: &Profiles,
    xyz_px: V3,
    sb: &quicken_reflection::table::Shoebox,
) -> Option<Fit> {
    let reference = profiles.data[sampler.nearest(xyz_px)?].as_deref()?;
    FitGrid::transform(spec, panel, cs, sb)?.fit(spec, cs, reference)
}

/// A measured spot transformed while its pixels are still hot. Only the
/// final fit requires the reference profile.
#[derive(Debug)]
pub struct FitGrid {
    frames: [i32; 2],
    counts: Vec<f64>,
    background: Vec<f64>,
}

impl FitGrid {
    pub const BYTES: usize = 2 * POINTS * size_of::<f64>();

    pub fn transform(
        spec: &Spec,
        panel: &Panel,
        cs: &Kabsch,
        sb: &quicken_reflection::table::Shoebox,
    ) -> Option<Self> {
        use crate::shoebox::{FOREGROUND, VALID};
        let data: Vec<f64> = sb.data.iter().map(|&d| f64::from(d)).collect();
        let background: Vec<f64> = sb.background.iter().map(|&b| f64::from(b)).collect();
        let mask: Vec<bool> = sb
            .mask
            .iter()
            .map(|&c| c & (VALID | FOREGROUND) == VALID | FOREGROUND)
            .collect();
        let pixels = Pixels {
            bbox: sb.bbox,
            data: &data,
            background: Some(&background),
            mask: &mask,
        };
        let (c, b) = transform(spec, panel, cs, pixels).ok()?;
        Some(Self {
            frames: [sb.bbox[4], sb.bbox[5]],
            counts: c,
            background: b?,
        })
    }

    pub fn fit(&self, spec: &Spec, cs: &Kabsch, reference: &[f64]) -> Option<Fit> {
        let mask = spec.grid_mask(self.frames, cs.phi, cs.zeta).ok()?;
        fit_profile(&self.counts, &self.background, &mask, reference, 1e-3, 100).ok()
    }

    /// [`FitGrid::fit`] with the staged reference of the ML iteration.
    pub fn fit_reference(&self, spec: &Spec, cs: &Kabsch, reference: &[f64]) -> Option<Fit> {
        let mask = spec.grid_mask(self.frames, cs.phi, cs.zeta).ok()?;
        let (c, b) = (&self.counts, &self.background);
        fit_profile_with(c, b, &mask, reference, 1e-3, 100, ml_step_reference).ok()
    }
}

/// DIALS `GridSampler`: profiles on a 3 × 3 detector grid × scan steps.
#[derive(Debug, Clone, Copy)]
pub struct Sampler {
    image: [f64; 2],
    /// Zero-based scan frame range, end exclusive.
    scan: [i32; 2],
    grid: [usize; 3],
    step: [f64; 3],
}

impl Sampler {
    /// `degrees` is the scan's oscillation range; DIALS uses one scan
    /// step per started 5°.
    pub fn new(image_size: [usize; 2], scan: [i32; 2], degrees: f64) -> Result<Self, String> {
        let points = (degrees / 5.).ceil();
        if scan[1] <= scan[0] || points.is_nan() || points < 1. || image_size.contains(&0) {
            return Err("invalid profile sampler".into());
        }
        let grid = [3, 3, points as usize];
        let image = image_size.map(|n| n as f64);
        Ok(Self {
            image,
            scan,
            grid,
            step: [
                image[0] / 3.,
                image[1] / 3.,
                (scan[1] - scan[0]) as f64 / grid[2] as f64,
            ],
        })
    }

    pub fn len(&self) -> usize {
        self.grid.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The profile containing a point, or None outside the image or scan,
    /// where DIALS asserts.
    pub fn nearest(&self, xyz: V3) -> Option<usize> {
        if !(xyz[0] >= 0.
            && xyz[1] >= 0.
            && xyz[0] < self.image[0]
            && xyz[1] < self.image[1]
            && xyz[2] >= self.scan[0] as f64
            && xyz[2] < self.scan[1] as f64)
        {
            return None;
        }
        let z = xyz[2] - self.scan[0] as f64;
        let cell = |v: f64, k: usize| {
            ((v / self.step[k]).floor() as i64).clamp(0, self.grid[k] as i64 - 1) as usize
        };
        let (ix, iy, iz) = (cell(xyz[0], 0), cell(xyz[1], 1), cell(z, 2));
        Some(ix + iy * self.grid[0] + iz * self.grid[0] * self.grid[1])
    }

    /// DIALS `nearest_n`: the neighbouring profiles, then the nearest.
    pub fn nearest_n(&self, xyz: V3) -> Option<Vec<usize>> {
        let index = self.nearest(xyz)?;
        let [xs, ys, zs] = self.grid.map(|n| n as i64);
        let (i, j, k) = (
            index as i64 % xs,
            index as i64 / xs % ys,
            index as i64 / (xs * ys),
        );
        let mut result = Vec::with_capacity(27);
        for kk in -1..=1 {
            for jj in -1..=1 {
                for ii in -1..=1 {
                    let (a, b, c) = (i + ii, j + jj, k + kk);
                    if (0..xs).contains(&a)
                        && (0..ys).contains(&b)
                        && (0..zs).contains(&c)
                        && (ii, jj, kk) != (0, 0, 0)
                    {
                        result.push((a + b * xs + c * xs * ys) as usize);
                    }
                }
            }
        }
        result.push(index);
        Some(result)
    }

    /// The profiles a reference at `xyz` adds to, with their weights.
    pub fn targets(&self, xyz: V3) -> Option<Vec<(usize, f64)>> {
        let near = self.nearest_n(xyz)?;
        Some(near.into_iter().map(|i| (i, self.weight(i, xyz))).collect())
    }

    pub fn coord(&self, index: usize) -> V3 {
        let i = index % self.grid[0];
        let j = index / self.grid[0] % self.grid[1];
        let k = index / (self.grid[0] * self.grid[1]);
        [
            (i as f64 + 0.5) * self.step[0],
            (j as f64 + 0.5) * self.step[1],
            (k as f64 + 0.5) * self.step[2] + self.scan[0] as f64,
        ]
    }

    pub fn weight(&self, index: usize, xyz: V3) -> f64 {
        let c = self.coord(index);
        let d2: f64 = (0..3)
            .map(|k| ((c[k] - xyz[k]) / self.step[k]).powi(2))
            .sum();
        (-4.0 * d2 * std::f64::consts::LN_2).exp()
    }
}

/// DIALS `EmpiricalProfileModeller`: weighted sums of normalised spots.
#[derive(Debug, Clone)]
pub struct Profiles {
    pub data: Vec<Option<Vec<f64>>>,
    pub count: Vec<usize>,
}

impl Profiles {
    pub fn new(len: usize) -> Self {
        Self {
            data: vec![None; len],
            count: vec![0; len],
        }
    }

    /// Add one transformed spot; spots with no positive total are skipped.
    pub fn add(&mut self, targets: &[(usize, f64)], profile: &[f64]) {
        let total: f64 = profile.iter().sum();
        // NaN totals are skipped too, as in DIALS.
        if total.is_nan() || total <= 0. {
            return;
        }
        for &(index, weight) in targets {
            let data = self.data[index].get_or_insert_with(|| vec![0.; POINTS]);
            for (d, &p) in data.iter_mut().zip(profile) {
                *d += weight * p / total;
            }
            self.count[index] += 1;
        }
    }

    /// Clamp negative points to zero and normalise each created profile
    /// to unit sum. The `threshold` parameter is unused, as in DIALS.
    pub fn finalize(&mut self) -> Result<(), String> {
        (0..self.data.len()).try_for_each(|i| self.finalize_one(i))
    }

    /// [`Profiles::finalize`] for one profile, which then takes no more
    /// spots. Profiles are independent, so finalising them one at a time
    /// in any order gives the same result.
    pub fn finalize_one(&mut self, index: usize) -> Result<(), String> {
        if let Some(data) = self.data[index].as_mut() {
            let mut sum = 0.;
            for d in data.iter_mut() {
                if *d >= 0. {
                    sum += *d;
                } else {
                    *d = 0.;
                }
            }
            if sum.is_nan() || sum <= 0. {
                return Err("reference profile has no signal".into());
            }
            for d in data.iter_mut() {
                *d /= sum;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_scatter_matches_plane_order() {
        let mut grid = ForwardGrid::new();
        let mut scalar = vec![0.0_f64; POINTS];
        for frame in 0..7 {
            let weights = std::array::from_fn(|k| ((frame + 3 * k) % GRID) as f64 / 17.);
            for cell in 0..GRID * GRID {
                let value = (cell as f64 - 75.) / (frame + 1) as f64;
                grid.add(cell, value, &weights);
                for (k, &weight) in weights.iter().enumerate() {
                    scalar[k * GRID * GRID + cell] += value * weight;
                }
            }
        }
        for (actual, expected) in grid.into_planes().into_iter().zip(scalar) {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn sparse_transform_matches_dense_reference() {
        let panel = Panel::new(
            [-50., 50., -100.],
            [1., 0., 0.],
            [0., -1., 0.],
            [1.; 2],
            [100; 2],
            None,
        )
        .unwrap();
        let s0 = [0., 0., -1.];
        let s1 = scale(normalize([0.2, 0.1, -1.]), 1.);
        let bbox = [62, 79, 32, 49, 20, 34];
        let n = 17 * 17 * 14;
        // A frame spans few e3 cells (9XYK-like), or many (8BXT-like).
        for (sigma_m, oscillation) in [(0.007, 0.0035), (0.0009, 0.0087)] {
            let spec = Spec {
                sigma_b: 0.0006,
                sigma_m,
                n_sigma: 4.5,
                first_frame: 0,
                first_angle: 0.,
                oscillation,
            };
            let cs = Kabsch::new([0., 1., 0.], s0, s1, 27. * oscillation);
            let data: Vec<f64> = (0..n).map(|i| ((i * 37 % 101) as f64 - 9.) / 7.).collect();
            let background: Vec<f64> = (0..n).map(|i| (i % 13) as f64 / 3.).collect();
            let mask: Vec<bool> = (0..n).map(|i| i % 11 != 0).collect();
            let pixels = Pixels {
                bbox,
                data: &data,
                background: Some(&background),
                mask: &mask,
            };
            let zf = spec.map_frames([20, 34], cs.phi, cs.zeta).unwrap();
            let nonzero = zf.iter().filter(|&&v| v != 0.).count();
            if sigma_m > oscillation {
                assert!(2 * nonzero < zf.len());
            }
            let (a, ab) = transform_with::<false>(&spec, &panel, &cs, pixels).unwrap();
            let (b, bb) = transform_with::<true>(&spec, &panel, &cs, pixels).unwrap();
            assert!(a.iter().any(|&v| v != 0.));
            for (x, y) in a
                .iter()
                .chain(&ab.unwrap())
                .zip(b.iter().chain(&bb.unwrap()))
            {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
    }

    #[test]
    fn unit_square_overlaps() {
        let mut out = Vec::new();
        // A unit pixel centred on a grid corner splits into four quarters.
        quad_to_grid([[4.5, 4.5], [5.5, 4.5], [5.5, 5.5], [4.5, 5.5]], &mut out).unwrap();
        assert_eq!(out.len(), 4);
        for &(_, f) in &out {
            assert!((f - 0.25).abs() < 1e-12);
        }
        // Reversed winding gives the same cells.
        quad_to_grid([[4.5, 5.5], [5.5, 5.5], [5.5, 4.5], [4.5, 4.5]], &mut out).unwrap();
        assert_eq!(out.len(), 4);
        // Partly off the grid keeps only the in-grid fraction.
        quad_to_grid([[-0.5, 0.], [0.5, 0.], [0.5, 1.], [-0.5, 1.]], &mut out).unwrap();
        assert_eq!(out, [(0, 0.5)]);
    }

    #[test]
    fn frame_fractions_sum_to_one_inside_the_profile() {
        let spec = Spec {
            sigma_b: 0.001,
            sigma_m: 0.002,
            n_sigma: 4.5,
            first_frame: 0,
            first_angle: 0.,
            oscillation: 0.002,
        };
        let f = spec.map_frames([0, 10], 0.01, 0.8).unwrap();
        // The central frame lies well inside the ±4.5σ grid.
        let row: f64 = f[5 * GRID..6 * GRID].iter().sum();
        assert!((row - 1.).abs() < 1e-9, "{row}");
    }

    #[test]
    fn sampler_neighbours_and_weights() {
        let s = Sampler::new([300, 300], [0, 100], 10.).unwrap();
        assert_eq!(s.len(), 18);
        let n = s.nearest_n([150., 150., 10.]).unwrap();
        assert_eq!(*n.last().unwrap(), 4);
        assert_eq!(n.len(), 18);
        assert!((s.weight(4, s.coord(4)) - 1.).abs() < 1e-15);
        assert!(s.nearest([300., 0., 0.]).is_none());
    }

    #[test]
    fn ml_step_matches_reference() {
        let n = 1331;
        let d: Vec<f64> = (0..n).map(|i| (i * 37 % 101) as f64 / 3.).collect();
        let b: Vec<f64> = (0..n).map(|i| (i * 11 % 13) as f64 / 7. - 0.2).collect();
        let p: Vec<f64> = (0..n)
            .map(|i| {
                if i % 5 == 0 {
                    0.
                } else {
                    (i * 7 % 29) as f64 / 900.
                }
            })
            .collect();
        for len in [0, 1, 7, 8, 9, 100, n] {
            let m: Vec<bool> = (0..len).map(|i| i % 3 != 1).collect();
            let a = Active::gather(&d[..len], &b[..len], &m, &p[..len]);
            for i0 in [0., 1.5, -40., 1e6] {
                let lanes = ml_step(&a, i0).map(|(x, y)| (x.to_bits(), y.to_bits()));
                let reference = ml_step_reference(&a, i0).map(|(x, y)| (x.to_bits(), y.to_bits()));
                assert_eq!(lanes, reference, "{len} {i0}");
                // DIALS' order, to rounding.
                let (mut s1, mut s2) = (0., 0.);
                for i in 0..len {
                    if m[i] && p[i] > 0. {
                        let v = 1e-10 + b[i].abs() + (i0 * p[i]).abs();
                        s1 += (d[i] - b[i]) * p[i] / v;
                        s2 += p[i] * p[i] / v;
                    }
                }
                let (l1, l2) = ml_step(&a, i0).unwrap();
                assert!((l1 - s1).abs() <= 1e-12 * s1.abs().max(1.));
                assert!((l2 - s2).abs() <= 1e-12 * s2.abs().max(1.));
            }
        }
        let a = Active::gather(&[1.], &[f64::NAN], &[true], &[0.5]);
        assert_eq!(ml_step(&a, 1.), None);
        assert_eq!(ml_step_reference(&a, 1.), None);
    }

    #[test]
    fn fits_noiseless_spot() {
        let p: Vec<f64> = (0..20)
            .map(|i| f64::from(10 - (i - 10_i32).abs()) / 100.)
            .collect();
        let b = vec![2.; 20];
        let d: Vec<f64> = p.iter().zip(&b).map(|(p, b)| 500. * p + b).collect();
        let m = vec![true; 20];
        let fit = fit_profile(&d, &b, &m, &p, 1e-3, 100).unwrap();
        assert!((fit.intensity - 500.).abs() < 1e-6, "{fit:?}");
        assert!((fit.variance - (fit.intensity + 40.)).abs() < 1e-9);
        assert!((fit.correlation - 1.).abs() < 1e-12);
        let negative = vec![-1.; 20];
        assert!(fit_profile(&d, &negative, &m, &p, 1e-3, 100).is_err());
    }

    #[test]
    fn normalised_profiles() {
        let mut p = Profiles::new(2);
        let mut spot = vec![0.; POINTS];
        spot[0] = 2.;
        spot[1] = -1.;
        spot[2] = 1.;
        p.add(&[(1, 0.5)], &spot);
        p.add(&[(0, 1.)], &vec![0.; POINTS]);
        p.finalize().unwrap();
        assert!(p.data[0].is_none() && p.count == [0, 1]);
        let d = p.data[1].as_ref().unwrap();
        assert_eq!(&d[..3], &[2. / 3., 0., 1. / 3.]);
    }
}
