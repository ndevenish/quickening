//! Reference profiles for rotation integration, as DIALS' `gaussian_rs`
//! modeller: each reference spot is transformed into an 11³ grid in the
//! Kabsch frame and added to the nearest profiles of a 3 × 3 detector grid
//! × 5° scan steps. Sources are in DIALS `algorithms/profile_model/`
//! (`gaussian_rs/transform/`, `modeller/grid_sampler.h`,
//! `modeller/empirical_modeller.h`) and `algorithms/polygon/`.
use quicken_index::{
    detector::Panel,
    linalg::{V3, cross, dot, norm, normalize},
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
        let mut fraction = Vec::new();
        self.map_frames_into(frames, phi, zeta, &mut fraction)?;
        Ok(fraction)
    }

    /// [`Spec::map_frames`] into a reused buffer.
    fn map_frames_into(
        &self,
        frames: [i32; 2],
        phi: f64,
        zeta: f64,
        fraction: &mut Vec<f64>,
    ) -> Result<(), String> {
        let [j0, j1] = frames;
        if j1 <= j0 || zeta == 0. || self.sigma_m <= 0. {
            return Err("invalid frame mapping".into());
        }
        let step = 2. * self.sigma_m * self.n_sigma / GRID as f64;
        let sigr2 = zeta.abs() / (std::f64::consts::SQRT_2 * self.sigma_m);
        let erf = libm::erf;
        fraction.clear();
        fraction.reserve((j1 - j0) as usize * GRID);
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
        Ok(())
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
        fraction: &mut Vec<f64>,
    ) -> Result<(), String> {
        let [j0, j1] = frames;
        if j1 <= j0 || zeta == 0. || self.sigma_m <= 0. {
            return Err("invalid frame mapping".into());
        }
        let step = 2. * self.sigma_m * self.n_sigma / GRID as f64;
        let sigr2 = zeta.abs() / (std::f64::consts::SQRT_2 * self.sigma_m);
        let erf = libm::erf;
        fraction.clear();
        fraction.reserve((j1 - j0) as usize * GRID);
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
        Ok(())
    }

    /// The transform's mask: e3 planes whose profile the box's frames
    /// cover by more than 0.99.
    pub fn grid_mask(&self, frames: [i32; 2], phi: f64, zeta: f64) -> Result<Vec<bool>, String> {
        let (mut reverse, mut mask) = (Vec::new(), Vec::new());
        self.grid_mask_into(frames, phi, zeta, &mut reverse, &mut mask)?;
        Ok(mask)
    }

    /// [`Spec::grid_mask`] into reused buffers.
    fn grid_mask_into(
        &self,
        frames: [i32; 2],
        phi: f64,
        zeta: f64,
        reverse: &mut Vec<f64>,
        mask: &mut Vec<bool>,
    ) -> Result<(), String> {
        let depth = (frames[1] - frames[0]) as usize;
        self.map_frames_reverse(frames, phi, zeta, reverse)?;
        mask.clear();
        mask.resize(POINTS, false);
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
        Ok(())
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

#[cfg(test)]
type Point = [f64; 2];
/// A pixel corner on the e1/e2 grid as the transform clips it (plan §6.4,
/// change 2).
type Point32 = [f32; 2];

#[cfg(test)]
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

/// Signed area about the first vertex, which keeps small polygons far from
/// the grid origin accurate.
fn local_area(poly: &[Point32]) -> f32 {
    let Some(&[ox, oy]) = poly.first() else {
        return 0.;
    };
    let mut a = 0.;
    for w in poly.windows(2).skip(1) {
        let ([x1, y1], [x2, y2]) = (w[0], w[1]);
        a += (x1 - ox) * (y2 - oy) - (x2 - ox) * (y1 - oy);
    }
    a * 0.5
}

#[cfg(test)]
fn inside(p: Point, e1: Point, e2: Point) -> bool {
    (e2[0] - e1[0]) * (p[1] - e1[1]) > (e2[1] - e1[1]) * (p[0] - e1[0])
}

#[cfg(test)]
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
#[cfg(test)]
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

/// A convex polygon of at most eight vertices: a quad clipped by up to
/// four axis-aligned half-planes.
#[derive(Clone, Copy)]
struct Poly {
    v: [Point32; 8],
    n: usize,
}

impl Poly {
    /// The part with `p[axis] > at` (`keep_above`) or `p[axis] < at`.
    /// Crossing points lie exactly on the line.
    #[inline]
    fn clip(&self, axis: usize, at: f32, keep_above: bool) -> Self {
        let other = 1 - axis;
        let inside = |p: Point32| {
            if keep_above {
                p[axis] > at
            } else {
                p[axis] < at
            }
        };
        let mut out = Self {
            v: [[0.; 2]; 8],
            n: 0,
        };
        if self.n == 0 {
            return out;
        }
        let mut p1 = self.v[self.n - 1];
        let mut in1 = inside(p1);
        for &p2 in &self.v[..self.n] {
            let in2 = inside(p2);
            if in1 != in2 {
                let t = (at - p1[axis]) / (p2[axis] - p1[axis]);
                let mut q = [0.; 2];
                q[axis] = at;
                q[other] = p1[other] + t * (p2[other] - p1[other]);
                out.v[out.n] = q;
                out.n += 1;
            }
            if in2 {
                out.v[out.n] = p2;
                out.n += 1;
            }
            p1 = p2;
            in1 = in2;
        }
        out
    }

    fn range(&self, axis: usize) -> (f32, f32) {
        self.v[..self.n]
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), p| {
                (lo.min(p[axis]), hi.max(p[axis]))
            })
    }
}

/// DIALS `quad_to_grid` on the GRID × GRID e1/e2 plane: the grid cells a
/// pixel's quad overlaps, as (cell, fraction of the quad's area), in
/// DIALS' row-major cell order. DIALS clips the quad by all four edges of
/// every cell in its bounding box. This clips it once to each row of
/// cells, then each row piece to the cells it spans, with crossing points
/// placed exactly on the cell lines. It clips in f32 (plan §6.4): the
/// fractions agree with DIALS' to about 1e-5.
fn quad_to_grid(mut quad: [Point32; 4], out: &mut Vec<(usize, f32)>) -> Result<(), String> {
    out.clear();
    let fold = |f: fn(f32, f32) -> f32, k: usize| quad.iter().map(|p| p[k]).reduce(f).unwrap();
    let y0 = (fold(f32::min, 1).floor() as i32).max(0);
    let y1 = (fold(f32::max, 1).ceil() as i32).min(GRID as i32);
    let x_lo = fold(f32::min, 0);
    let x_hi = fold(f32::max, 0);
    if (x_lo.floor() as i32).max(0) >= (x_hi.ceil() as i32).min(GRID as i32) || y0 >= y1 {
        return Ok(());
    }
    let mut target = local_area(&quad);
    if target == 0. {
        return Err("degenerate pixel in profile grid".into());
    }
    if target < 0. {
        quad.swap(0, 3);
        quad.swap(1, 2);
        target = -target;
    }
    let mut whole = Poly {
        v: [[0.; 2]; 8],
        n: 4,
    };
    whole.v[..4].copy_from_slice(&quad);
    for jj in y0..y1 {
        let row = whole
            .clip(1, jj as f32, true)
            .clip(1, (jj + 1) as f32, false);
        if row.n == 0 {
            continue;
        }
        let (lo, hi) = row.range(0);
        let x0 = (lo.floor() as i32).max(0);
        let x1 = (hi.ceil() as i32).min(GRID as i32);
        for ii in x0..x1 {
            let cell = row.clip(0, ii as f32, true).clip(0, (ii + 1) as f32, false);
            let overlap = local_area(&cell.v[..cell.n]);
            if overlap > 0. {
                out.push((ii as usize + jj as usize * GRID, overlap / target));
            }
        }
    }
    Ok(())
}

/// DIALS `quad_to_grid` as written: each cell clipped by the four cell
/// edges in turn. The oracle for [`quad_to_grid`].
#[cfg(test)]
fn quad_to_grid_dials(mut quad: [Point; 4], out: &mut Vec<(usize, f64)>) -> Result<(), String> {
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

// DIALS' per-pixel scatter: each cell's e3 axis contiguous. Kept for the
// test oracle of DIALS' summation order.
#[cfg(test)]
struct ForwardGrid(Vec<[f64; GRID]>);

#[cfg(test)]
impl ForwardGrid {
    fn new() -> Self {
        Self(vec![[0.; GRID]; GRID * GRID])
    }

    fn add(&mut self, cell: usize, value: f64, weights: &[f64; GRID]) {
        let column = &mut self.0[cell];
        for k in 0..GRID {
            column[k] += value * weights[k];
        }
    }

    /// The grid as `[e3][e2][e1]` planes, leaving it zeroed for reuse.
    fn take_planes(&mut self) -> Vec<f64> {
        let mut planes = vec![0.; POINTS];
        for (cell, column) in self.0.iter_mut().enumerate() {
            for (k, value) in column.iter_mut().enumerate() {
                planes[k * GRID * GRID + cell] = std::mem::take(value);
            }
        }
        planes
    }
}

/// Cells in one e3 plane of the grid.
const PLANE: usize = GRID * GRID;

/// A transform's working buffers, reused across boxes on a thread.
#[derive(Default)]
struct TransformScratch {
    zfraction: Vec<f64>,
    /// `zfraction` as the f32 weights the spread uses.
    weights: Vec<f32>,
    corners: Vec<Point32>,
    lanes: Vec<std::ops::Range<usize>>,
    matches: Vec<(usize, f32)>,
    /// Per frame, the e1/e2 plane of the spot, of the background and of
    /// the modelled spot (`data − background`).
    spot: Vec<f32>,
    background: Vec<f32>,
    model: Vec<f32>,
    /// Pixel columns with valid foreground in a used frame.
    needed: Vec<bool>,
    /// The per-frame planes cell-major (`[cell][frame]`) while pixels are
    /// added, and one pixel's per-frame values, per channel.
    cells: [Vec<f32>; 3],
    values: [Vec<f32>; 3],
}

thread_local! {
    static TRANSFORM: std::cell::RefCell<TransformScratch> =
        std::cell::RefCell::new(TransformScratch::default());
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

/// The staged reference adds every frame's products to all `GRID` e3
/// lanes. A frame overlaps a short run of e3 cells, so the kernel adds only
/// that run. Every sum starts at +0 and a finite sum of nonzero terms is
/// never −0, so skipping zero products gives the same bits.
fn transform_with<const DENSE: bool>(
    spec: &Spec,
    panel: &Panel,
    cs: &Kabsch,
    pixels: Pixels<'_>,
) -> Result<(Vec<f64>, Option<Vec<f64>>), String> {
    let n = pixels.data.len();
    if pixels.mask.len() != n || pixels.background.is_some_and(|b| b.len() != n) {
        return Err("profile transform shoebox size mismatch".into());
    }
    let (d, m) = (pixels.data, pixels.mask);
    match pixels.background {
        Some(b) => transform_core::<DENSE>(
            spec,
            panel,
            cs,
            pixels.bbox,
            n,
            |p| d[p] as f32,
            Some(|p| b[p] as f32),
            None::<fn(usize) -> f32>,
            |p| m[p],
        )
        .map(|g| (widen(&g.spot), g.background.as_deref().map(widen))),
        None => transform_core::<DENSE>(
            spec,
            panel,
            cs,
            pixels.bbox,
            n,
            |p| d[p] as f32,
            None::<fn(usize) -> f32>,
            None::<fn(usize) -> f32>,
            |p| m[p],
        )
        .map(|g| (widen(&g.spot), g.background.as_deref().map(widen))),
    }
}

/// An f32 grid as the f64 the profile sums use.
fn widen(grid: &[f32]) -> Vec<f64> {
    grid.iter().map(|&v| f64::from(v)).collect()
}

/// The valid foreground of a mask code.
#[inline(always)]
fn foreground(code: u8) -> bool {
    use crate::shoebox::{FOREGROUND, VALID};
    code & (VALID | FOREGROUND) == VALID | FOREGROUND
}

/// [`transform`] reading a measured shoebox's planes in place. With
/// `subtract`, the spot is `data − background` and no background grid is
/// made (modelling); otherwise both are transformed (fitting).
fn transform_shoebox(
    spec: &Spec,
    panel: &Panel,
    cs: &Kabsch,
    sb: &quicken_reflection::table::Shoebox,
    subtract: bool,
) -> Result<(Vec<f32>, Option<Vec<f32>>), String> {
    let (d, b, m) = (&sb.data, &sb.background, &sb.mask);
    let n = d.len();
    if m.len() != n || b.len() != n {
        return Err("profile transform shoebox size mismatch".into());
    }
    let fg = |p: usize| foreground(m[p]);
    if subtract {
        transform_core::<false>(
            spec,
            panel,
            cs,
            sb.bbox,
            n,
            |p| d[p] - b[p],
            None::<fn(usize) -> f32>,
            None::<fn(usize) -> f32>,
            fg,
        )
        .map(|g| (g.spot, g.background))
    } else {
        transform_core::<false>(
            spec,
            panel,
            cs,
            sb.bbox,
            n,
            |p| d[p],
            Some(|p| b[p]),
            None::<fn(usize) -> f32>,
            fg,
        )
        .map(|g| (g.spot, g.background))
    }
}

/// A reference spot's modelling grid and its fit grids from one pass:
/// the same sums as [`reference_profile`] and [`FitGrid::transform`], which
/// share the pixel corners and clipping. For spots [`reference_eligible`]
/// accepts.
pub fn transform_for_reference(
    spec: &Spec,
    panel: &Panel,
    cs: &Kabsch,
    sb: &quicken_reflection::table::Shoebox,
) -> Result<(Vec<f64>, FitGrid), String> {
    let (d, b, m) = (&sb.data, &sb.background, &sb.mask);
    let n = d.len();
    if m.len() != n || b.len() != n {
        return Err("profile transform shoebox size mismatch".into());
    }
    let g = transform_core::<false>(
        spec,
        panel,
        cs,
        sb.bbox,
        n,
        |p| d[p],
        Some(|p| b[p]),
        Some(|p| d[p] - b[p]),
        |p| foreground(m[p]),
    )?;
    let model = g.model.expect("model channel requested");
    let background = g.background.expect("background channel requested");
    Ok((
        widen(&model),
        FitGrid::from_grids(sb.bbox, g.spot, background),
    ))
}

/// DIALS `TransformForward` in the shape of plan §6.1. Clip each pixel's
/// quad against the e1/e2 cells once (DIALS' `quad_to_grid`), project
/// each frame's valid foreground onto that frame's plane,
/// `Y[k][cell] = Σ_pixel fraction · value` in raster order, then spread the
/// frames over e3: `grid[e3][cell] = Σ_k zfraction[k][e3] · Y[k][cell]` in
/// frame order. DIALS scatters every pixel straight into the grid; the
/// sums are the same up to rounding (§4 allows the order).
#[allow(clippy::too_many_arguments)]
fn transform_core<const DENSE: bool>(
    spec: &Spec,
    panel: &Panel,
    cs: &Kabsch,
    bbox: [i32; 6],
    len: usize,
    value: impl Fn(usize) -> f32,
    background_value: Option<impl Fn(usize) -> f32>,
    model_value: Option<impl Fn(usize) -> f32>,
    mask: impl Fn(usize) -> bool,
) -> Result<Grids, String> {
    let [x0, x1, y0, y1, z0, z1] = bbox;
    let (width, height, depth) = ((x1 - x0) as usize, (y1 - y0) as usize, (z1 - z0) as usize);
    if len != width * height * depth {
        return Err("profile transform shoebox size mismatch".into());
    }
    TRANSFORM.with_borrow_mut(|scratch| {
        let TransformScratch {
            zfraction,
            weights: weights32,
            corners,
            lanes,
            matches,
            spot,
            background,
            model,
            needed,
            cells,
            values,
        } = scratch;
        spec.map_frames_into([z0, z1], cs.phi, cs.zeta, zfraction)?;
        let [w, h] = panel.image_size.map(|n| n as i32);
        weights32.clear();
        weights32.extend(zfraction.iter().map(|&w| w as f32));
        let (weights, remainder) = weights32.as_chunks::<GRID>();
        debug_assert!(remainder.is_empty() && weights.len() == depth);
        lanes.clear();
        lanes.extend(weights.iter().map(|w| {
            if DENSE {
                return 0..GRID;
            }
            match w.iter().position(|&v| v != 0.) {
                Some(lo) => lo..GRID - w.iter().rev().position(|&v| v != 0.).unwrap_or(0),
                None => 0..0,
            }
        }));
        let with_background = background_value.is_some();
        spot.clear();
        spot.resize(depth * PLANE, 0.);
        background.clear();
        if with_background {
            background.resize(depth * PLANE, 0.);
        }
        let with_model = model_value.is_some();
        model.clear();
        if with_model {
            model.resize(depth * PLANE, 0.);
        }
        let plane = width * height;
        // Frames whose zfraction is all zero add nothing to the grid.
        let used = |k: usize| DENSE || !lanes[k].is_empty();
        // Only valid foreground on the detector adds to the grids: skip the
        // corners and clipping of pixels with none in any used frame.
        needed.clear();
        needed.extend((0..plane).map(|column| {
            let (j, i) = (column / width, column % width);
            (0..h).contains(&(y0 + j as i32))
                && (0..w).contains(&(x0 + i as i32))
                && (0..depth).any(|k| used(k) && mask(k * plane + column))
        }));
        pixel_corners(spec, panel, cs, bbox, corners, |j, i| {
            // A corner is needed by any of the up to four pixels sharing it.
            let pixel = |jj: usize, ii: usize| jj < height && ii < width && needed[jj * width + ii];
            pixel(j, i)
                || (i > 0 && pixel(j, i - 1))
                || (j > 0 && pixel(j - 1, i))
                || (i > 0 && j > 0 && pixel(j - 1, i - 1))
        })?;
        // Only the run of frames with nonzero e3 weight adds to the grids.
        let first = (0..depth).find(|&k| used(k)).unwrap_or(depth);
        let last = (0..depth).rev().find(|&k| used(k)).map_or(first, |k| k + 1);
        let run = last - first;
        // Channels: spot, then background and model where asked for.
        let channels = 1 + usize::from(with_background) + usize::from(with_model);
        for (c, v) in cells.iter_mut().zip(values.iter_mut()).take(channels) {
            c.clear();
            c.resize(run * PLANE, 0.);
            v.clear();
            v.resize(run, 0.);
        }
        for j in 0..height {
            for i in 0..width {
                let column = j * width + i;
                if !needed[column] {
                    continue;
                }
                let c = |jj: usize, ii: usize| corners[jj * (width + 1) + ii];
                quad_to_grid(
                    [c(j, i), c(j, i + 1), c(j + 1, i + 1), c(j + 1, i)],
                    matches,
                )?;
                // The pixel's value in each frame; frames that add nothing
                // carry +0, which leaves every sum unchanged.
                let [vs, vb, vm] = values;
                for (r, k) in (first..last).enumerate() {
                    let p = k * plane + column;
                    let ok = used(k) && mask(p);
                    vs[r] = if ok { value(p) } else { 0. };
                    if let Some(b) = &background_value {
                        vb[r] = if ok { b(p) } else { 0. };
                    }
                    if let Some(f) = &model_value {
                        vm[r] = if ok { f(p) } else { 0. };
                    }
                }
                let [cs_, cb, cm] = &mut *cells;
                add_pixel(cs_, vs, matches);
                if with_background {
                    add_pixel(cb, vb, matches);
                }
                if with_model {
                    add_pixel(cm, vm, matches);
                }
            }
        }
        // Back to frame-major planes for the spread over e3.
        let [cs_, cb, cm] = &*cells;
        let transpose = |from: &[f32], to: &mut Vec<f32>| {
            for (cell, frames) in from.chunks_exact(run.max(1)).enumerate() {
                for (r, &v) in frames.iter().enumerate() {
                    to[(first + r) * PLANE + cell] = v;
                }
            }
        };
        transpose(cs_, spot);
        if with_background {
            transpose(cb, background);
        }
        if with_model {
            transpose(cm, model);
        }
        let spread = |frames: &[f32]| spread_frames(weights, lanes, frames);
        Ok(Grids {
            spot: spread(spot),
            background: with_background.then(|| spread(background)),
            model: with_model.then(|| spread(model)),
        })
    })
}

quicken_accel::multiversion! {
    /// Add one pixel's per-frame `values` to the cell-major planes of the
    /// cells it overlaps, `cells[cell][k] += fraction · values[k]` with fused
    /// multiply-adds (plan §6.4, changes 2a and 6). Frames are contiguous, so
    /// this vectorises across frames; each cell's sums still take pixels in
    /// raster order.
    fn add_pixel(cells: &mut [f32], values: &[f32], matches: &[(usize, f32)]) {
        let depth = values.len();
        for &(cell, fraction) in matches {
            let row = &mut cells[cell * depth..(cell + 1) * depth];
            for (o, &v) in row.iter_mut().zip(values) {
                *o = fraction.mul_add(v, *o);
            }
        }
    }

    /// Spread the per-frame planes over e3:
    /// `grid[e3][cell] = Σ_k zfraction[k][e3] · Y[k][cell]` in frame order,
    /// with fused multiply-adds (plan §6.4, change 6), over each frame's
    /// run of nonzero e3 lanes.
    fn spread_frames(
        weights: &[[f32; GRID]],
        lanes: &[std::ops::Range<usize>],
        frames: &[f32],
    ) -> Vec<f32> {
        let mut grid = vec![0f32; POINTS];
        for (k, (zf, run)) in weights.iter().zip(lanes.iter()).enumerate() {
            let y = &frames[k * PLANE..(k + 1) * PLANE];
            for kk in run.clone() {
                let weight = zf[kk];
                let out = &mut grid[kk * PLANE..(kk + 1) * PLANE];
                for (o, &v) in out.iter_mut().zip(y) {
                    *o = weight.mul_add(v, *o);
                }
            }
        }
        grid
    }
}

/// The grids of one [`transform_core`] pass: the spot, and the background
/// and model channels where asked for.
struct Grids {
    spot: Vec<f32>,
    background: Option<Vec<f32>>,
    model: Option<Vec<f32>>,
}

/// The e1/e2 grid coordinates of the pixel corners in `bbox`, row-major
/// over `(width + 1) × (height + 1)` corners. Corners `wanted(j, i)`
/// rejects are left as NaN.
fn pixel_corners(
    spec: &Spec,
    panel: &Panel,
    cs: &Kabsch,
    bbox: [i32; 6],
    corners: &mut Vec<Point32>,
    wanted: impl Fn(usize, usize) -> bool,
) -> Result<(), String> {
    let g = CornerFrame::new(spec, panel, cs, bbox)?;
    let [x0, x1, y0, y1, _, _] = bbox;
    let (width, height) = ((x1 - x0) as usize, (y1 - y0) as usize);
    corners.clear();
    corners.resize((width + 1) * (height + 1), [f32::NAN; 2]);
    for (j, row) in corners.chunks_exact_mut(width + 1).enumerate() {
        // Compute the span from the first to the last wanted corner, which
        // vectorises, then blank the unwanted ones inside it.
        let Some(lo) = (0..=width).find(|&i| wanted(j, i)) else {
            continue;
        };
        let hi = (lo..=width).rev().find(|&i| wanted(j, i)).unwrap_or(lo);
        corner_row(&g, lo, j, &mut row[lo..=hi]);
        for (i, c) in row.iter_mut().enumerate().take(hi + 1).skip(lo) {
            if !wanted(j, i) {
                *c = [f32::NAN; 2];
            }
        }
    }
    Ok(())
}

/// What a box's pixel corners need, relative to `c`, the point where `s1`
/// meets the panel (plan §6.4, "reformulate the corner geometry").
///
/// A corner's grid coordinate is `centre + (e·b − e·s1/L)/step` with
/// `b = unit(lab)` and `e` one of e1, e2. The direct form forms `L·b − s1`,
/// the difference of two vectors of length 1/λ, and loses about four
/// digits. Here `lab = c + f·Δ₀ + s·Δ₁`, with `Δ` the corner's offset from
/// `c` in mm, so `e·lab = e·c + (e·f)Δ₀ + (e·s)Δ₁` and
/// `|lab|² = |c|² + 2(c·f Δ₀ + c·s Δ₁) + (f·f)Δ₀² + (s·s)Δ₁² + 2(f·s)Δ₀Δ₁`. `e·c` and
/// `e·s1/L` vanish up to rounding and stay per-box constants; every
/// per-corner term is small or well conditioned, so f32 keeps about seven
/// digits. Parallax moves `Δ` by `depth·(ray·f, ray·s)` with `ray` the unit
/// vector to the uncorrected point, written the same way.
#[derive(Clone, Copy)]
///
/// Notation: `c` is the lab position (mm) where `s1` meets the panel, `f` and
/// `s` the panel's fast and slow axes, `e1` and `e2` the profile frame's axes
/// (both perpendicular to `s1`), and `L = |s1|`. A field `x_y` is the dot
/// product `x·y`; index `a` of a pair is 0 for `e1` and 1 for `e2`.
struct CornerFrame {
    /// Offset of the box's corner (0, 0) from `c` along fast and slow, mm:
    /// `x0·pixel_fast − c_mm₀`, `y0·pixel_slow − c_mm₁`.
    origin: [f32; 2],
    /// Pixel size along fast and slow, mm.
    pixel: [f32; 2],
    /// Mean sensor depth for the parallax correction, mm (0 without).
    depth: f32,
    /// `c·c`: the squared distance from the sample to `c`.
    c_c: f32,
    /// `c·f`, `c·s`: `c` projected on the fast and slow axes.
    c_f: f32,
    c_s: f32,
    /// `f·s`, `f·f`, `s·s`: the panel axes against each other (0, 1, 1 for an
    /// orthonormal panel).
    f_s: f32,
    f_f: f32,
    s_s: f32,
    /// `e_a·c`: zero up to rounding, as `c` is parallel to `s1`.
    e_c: [f32; 2],
    /// `e_a·f`, `e_a·s`: the fast and slow axes projected on `e1` and `e2`.
    e_f: [f32; 2],
    e_s: [f32; 2],
    /// `centre − (e_a·s1/L)/step_a`: the grid coordinate of `s1` itself,
    /// with the rounding residue of `e_a·s1`.
    base: [f32; 2],
    /// `1/step_a`: grid cells per radian along `e_a`.
    inv_step: [f32; 2],
}

impl CornerFrame {
    fn new(spec: &Spec, panel: &Panel, cs: &Kabsch, bbox: [i32; 6]) -> Result<Self, String> {
        let consts = CornerFrame64::new(spec, panel, cs, bbox)?;
        let n = |v: f64| v as f32;
        Ok(Self {
            origin: consts.origin.map(n),
            pixel: consts.pixel.map(n),
            depth: n(consts.depth),
            c_c: n(consts.c_c),
            c_f: n(consts.c_f),
            c_s: n(consts.c_s),
            f_s: n(consts.f_s),
            f_f: n(consts.f_f),
            s_s: n(consts.s_s),
            e_c: consts.e_c.map(n),
            e_f: consts.e_f.map(n),
            e_s: consts.e_s.map(n),
            base: consts.base.map(n),
            inv_step: consts.inv_step.map(n),
        })
    }

    /// Corner `(i, j)` of the box on the grid. `d` is the corner's offset
    /// from `c` in mm, moved by the parallax correction; `k` is
    /// `depth/|lab|` at the uncorrected point; `inv` is `1/|lab|`; `e` is
    /// `e_a·lab`.
    #[inline(always)]
    fn corner(&self, i: f32, j: f32) -> Point32 {
        let mut d = [
            self.origin[0] + i * self.pixel[0],
            self.origin[1] + j * self.pixel[1],
        ];
        let norm = |d: [f32; 2]| {
            (self.c_c
                + 2. * (self.c_f * d[0] + self.c_s * d[1])
                + (self.f_f * d[0] * d[0] + self.s_s * d[1] * d[1])
                + 2. * self.f_s * d[0] * d[1])
                .sqrt()
        };
        if self.depth != 0. {
            let k = self.depth / norm(d);
            d = [
                d[0] - (self.c_f + self.f_f * d[0] + self.f_s * d[1]) * k,
                d[1] - (self.c_s + self.f_s * d[0] + self.s_s * d[1]) * k,
            ];
        }
        let inv = 1. / norm(d);
        std::array::from_fn(|a| {
            let e = self.e_c[a] + self.e_f[a] * d[0] + self.e_s[a] * d[1];
            self.base[a] + e * inv * self.inv_step[a]
        })
    }
}

/// [`CornerFrame`]'s constants and the same algebra in f64, for tests; the
/// fields mean the same.
struct CornerFrame64 {
    origin: [f64; 2],
    pixel: [f64; 2],
    depth: f64,
    c_c: f64,
    c_f: f64,
    c_s: f64,
    f_s: f64,
    f_f: f64,
    s_s: f64,
    e_c: [f64; 2],
    e_f: [f64; 2],
    e_s: [f64; 2],
    base: [f64; 2],
    inv_step: [f64; 2],
}

impl CornerFrame64 {
    fn new(spec: &Spec, panel: &Panel, cs: &Kabsch, bbox: [i32; 6]) -> Result<Self, String> {
        let steps = spec.steps();
        let centre = HALF as f64 + 0.5;
        let length = norm(cs.s1);
        let mm_c = panel
            .ray_intersection(cs.s1)
            .ok_or("reference ray misses detector")?;
        let depth = panel.depth_at_pixel(panel.mm_to_px(mm_c));
        let c = panel.mm_to_lab(mm_c);
        let (f, s) = (panel.fast, panel.slow);
        let e = [cs.e1, cs.e2];
        // e1 against the e1 step, e2 against the e2 step, as before.
        let step = [steps[2], steps[1]];
        Ok(Self {
            origin: [
                f64::from(bbox[0]) * panel.pixel_size[0] - mm_c[0],
                f64::from(bbox[2]) * panel.pixel_size[1] - mm_c[1],
            ],
            pixel: panel.pixel_size,
            depth,
            c_c: dot(c, c),
            c_f: dot(c, f),
            c_s: dot(c, s),
            f_s: dot(f, s),
            f_f: dot(f, f),
            s_s: dot(s, s),
            e_c: e.map(|e| dot(e, c)),
            e_f: e.map(|e| dot(e, f)),
            e_s: e.map(|e| dot(e, s)),
            base: [0, 1].map(|a| centre - dot(e[a], cs.s1) / length / step[a]),
            inv_step: step.map(|s| 1. / s),
        })
    }

    #[cfg(test)]
    fn corner(&self, i: f64, j: f64) -> [f64; 2] {
        let mut d = [
            self.origin[0] + i * self.pixel[0],
            self.origin[1] + j * self.pixel[1],
        ];
        let norm = |d: [f64; 2]| {
            (self.c_c
                + 2. * (self.c_f * d[0] + self.c_s * d[1])
                + (self.f_f * d[0] * d[0] + self.s_s * d[1] * d[1])
                + 2. * self.f_s * d[0] * d[1])
                .sqrt()
        };
        if self.depth != 0. {
            let k = self.depth / norm(d);
            d = [
                d[0] - (self.c_f + self.f_f * d[0] + self.f_s * d[1]) * k,
                d[1] - (self.c_s + self.f_s * d[0] + self.s_s * d[1]) * k,
            ];
        }
        let inv = 1. / norm(d);
        std::array::from_fn(|a| {
            let e = self.e_c[a] + self.e_f[a] * d[0] + self.e_s[a] * d[1];
            self.base[a] + e * inv * self.inv_step[a]
        })
    }
}

quicken_accel::multiversion! {
    /// Row `j` of a box's corners ([`corner_row_reference`] is its staged
    /// reference): independent corners, so it vectorises across the row.
    fn corner_row(g: &CornerFrame, first: usize, j: usize, row: &mut [Point32]) {
        let jf = j as f32;
        for (i, c) in row.iter_mut().enumerate() {
            *c = g.corner((first + i) as f32, jf);
        }
    }
}

/// The staged scalar reference for [`corner_row`].
#[cfg(test)]
fn corner_row_reference(g: &CornerFrame, first: usize, j: usize, row: &mut [Point32]) {
    for (i, c) in row.iter_mut().enumerate() {
        *c = g.corner((first + i) as f32, j as f32);
    }
}

/// The direct corner formula this module used before the reformulation,
/// in f64: the oracle for [`CornerFrame`].
#[cfg(test)]
fn corner_direct(spec: &Spec, panel: &Panel, cs: &Kabsch, px: [f64; 2]) -> [f64; 2] {
    use quicken_index::linalg::{scale, sub};
    let steps = spec.steps();
    let centre = HALF as f64 + 0.5;
    let length = norm(cs.s1);
    let (e1, e2) = (scale(cs.e1, 1. / length), scale(cs.e2, 1. / length));
    let centroid = panel.mm_to_px(panel.ray_intersection(cs.s1).unwrap());
    let depth_mm = panel.depth_at_pixel(centroid);
    let lab = panel.mm_to_lab(panel.px_to_mm_at_depth(px, depth_mm));
    let ds = sub(scale(normalize(lab), length), cs.s1);
    [
        centre + dot(e1, ds) / steps[2],
        centre + dot(e2, ds) / steps[1],
    ]
}

/// DIALS' own summation order, pixel by pixel straight into the grid: the
/// oracle for the transform's change of order.
#[cfg(test)]
fn transform_dials_order(
    spec: &Spec,
    panel: &Panel,
    cs: &Kabsch,
    pixels: Pixels<'_>,
) -> Result<(Vec<f64>, Option<Vec<f64>>), String> {
    let [x0, x1, y0, y1, z0, z1] = pixels.bbox;
    let (width, height) = ((x1 - x0) as usize, (y1 - y0) as usize);
    let mut zfraction = Vec::new();
    spec.map_frames_into([z0, z1], cs.phi, cs.zeta, &mut zfraction)?;
    let mut corners = Vec::new();
    pixel_corners(spec, panel, cs, pixels.bbox, &mut corners, |_, _| true)?;
    let [w, h] = panel.image_size.map(|n| n as i32);
    let (weights, _) = zfraction.as_chunks::<GRID>();
    let (mut profile, mut background) = (ForwardGrid::new(), ForwardGrid::new());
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
            let c = |jj: usize, ii: usize| corners[jj * (width + 1) + ii].map(f64::from);
            quad_to_grid_dials(
                [c(j, i), c(j, i + 1), c(j + 1, i + 1), c(j + 1, i)],
                &mut matches,
            )?;
            for &(cell, fraction) in &matches {
                for (k, zf) in weights.iter().enumerate() {
                    let p = k * plane + j * width + i;
                    if pixels.mask[p] {
                        profile.add(cell, pixels.data[p] * fraction, zf);
                        if let Some(b) = pixels.background {
                            background.add(cell, b[p] * fraction, zf);
                        }
                    }
                }
            }
        }
    }
    let spot = profile.take_planes();
    let back = background.take_planes();
    Ok((spot, pixels.background.is_some().then_some(back)))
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
    if !reference_eligible(panel, partiality, m) {
        return Ok(None);
    }
    transform_shoebox(spec, panel, cs, &m.pixels, true).map(|(profile, _)| Some(widen(&profile)))
}

/// Whether [`reference_profile`] models a measured reference spot.
pub fn reference_eligible(
    panel: &Panel,
    partiality: f64,
    m: &crate::rotation_pixels::Measurement,
) -> bool {
    let [x0, x1, y0, y1, _, _] = m.pixels.bbox;
    let [w, h] = panel.image_size.map(|n| n as i32);
    let inside = x0 >= 0 && y0 >= 0 && x1 <= w && y1 <= h;
    partiality > 0.99 && m.sum.success && inside && m.counts.invalid_foreground == 0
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
    const fn new() -> Self {
        Self {
            signal: Vec::new(),
            profile: Vec::new(),
            floor: Vec::new(),
        }
    }

    fn gather(&mut self, d: &[f64], b: &[f64], m: &[bool], p: &[f64]) {
        let a = self;
        a.signal.clear();
        a.profile.clear();
        a.floor.clear();
        for i in 0..p.len() {
            if m[i] && p[i] > 0. {
                a.signal.push(d[i] - b[i]);
                a.profile.push(p[i]);
                a.floor.push(1e-10 + b[i].abs());
            }
        }
    }
}

/// The fit's working buffers, reused across boxes on a thread.
struct FitScratch {
    reverse: Vec<f64>,
    mask: Vec<bool>,
    active: Active,
    counts: Vec<f64>,
    background: Vec<f64>,
}

thread_local! {
    static FIT: std::cell::RefCell<FitScratch> = const {
        std::cell::RefCell::new(FitScratch {
            reverse: Vec::new(),
            mask: Vec::new(),
            active: Active::new(),
            counts: Vec::new(),
            background: Vec::new(),
        })
    };
}

/// One point's `q = p/v`, `v = 1e-10 + |b| + |I₀p|`, for its terms
/// `(d − b)·q` and `p·q` of `Σ (d − b)·p/v` and `Σ p²/v`; and whether `v`
/// is not positive. One division for both terms (plan §6.4, change 3);
/// DIALS divides each.
#[inline(always)]
fn ml_terms(p: f64, floor: f64, i0: f64) -> (f64, bool) {
    let v = floor + (i0 * p).abs();
    (p / v, v.is_nan() || v <= 0.)
}

/// Add one point's terms `signal·q` and `p·q` to its lanes with fused
/// multiply-adds (plan §6.4, change 6).
#[inline(always)]
fn ml_add(l1: &mut f64, l2: &mut f64, signal: f64, q: f64, p: f64) {
    *l1 = signal.mul_add(q, *l1);
    *l2 = p.mul_add(q, *l2);
}

#[inline(always)]
fn combine(l: [f64; LANES]) -> f64 {
    ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]))
}

/// One ML iteration's sums, point `i` in lane `i % LANES`
/// ([`ml_step_reference`] is its staged reference). None if a variance
/// is not positive.
fn ml_step(a: &Active, i0: f64) -> Option<(f64, f64)> {
    let (mut l1, mut l2) = ([0.0; LANES], [0.0; LANES]);
    let mut bad = false;
    let (s, _) = a.signal.as_chunks::<LANES>();
    let (p, _) = a.profile.as_chunks::<LANES>();
    let (f, _) = a.floor.as_chunks::<LANES>();
    #[cfg(target_arch = "x86_64")]
    let vectorized = match quicken_accel::level() {
        quicken_accel::Level::Avx512 => {
            // SAFETY: dispatch checked AVX-512 support, and the inputs have equal lengths.
            bad = unsafe { ml_step_avx512(s, p, f, i0, &mut l1, &mut l2) };
            true
        }
        quicken_accel::Level::Avx2 => {
            // SAFETY: dispatch checked AVX2 support, and the inputs have equal lengths.
            bad = unsafe { ml_step_avx2(s, p, f, i0, &mut l1, &mut l2) };
            true
        }
        _ => false,
    };
    #[cfg(not(target_arch = "x86_64"))]
    let vectorized = false;
    if !vectorized {
        for ((s, p), f) in s.iter().zip(p).zip(f) {
            for k in 0..LANES {
                let (q, b) = ml_terms(p[k], f[k], i0);
                ml_add(&mut l1[k], &mut l2[k], s[k], q, p[k]);
                bad |= b;
            }
        }
    }
    let done = a.signal.len() / LANES * LANES;
    for i in done..a.signal.len() {
        let (q, b) = ml_terms(a.profile[i], a.floor[i], i0);
        ml_add(
            &mut l1[i - done],
            &mut l2[i - done],
            a.signal[i],
            q,
            a.profile[i],
        );
        bad |= b;
    }
    (!bad).then(|| (combine(l1), combine(l2)))
}

#[cfg(target_arch = "x86_64")]
macro_rules! ml_step_x86 {
    ($name:ident, $feature:literal, $width:literal, $splat:ident, $load:ident,
     $store:ident, $add:ident, $mul:ident, $fma:ident, $div:ident, $abs:ident,
     $bad:ident) => {
        /// [`ml_step`]'s lanes, `LANES / width` vectors at a time: the same
        /// operations as [`ml_terms`] and [`ml_add`] per lane, so the sums are
        /// bit-identical to the scalar loop.
        #[target_feature(enable = $feature)]
        fn $name(
            signal: &[[f64; LANES]],
            profile: &[[f64; LANES]],
            floor: &[[f64; LANES]],
            i0: f64,
            l1: &mut [f64; LANES],
            l2: &mut [f64; LANES],
        ) -> bool {
            use std::arch::x86_64::*;
            let intensity = $splat(i0);
            let zero = $splat(0.);
            let mut numerator = [zero; LANES / $width];
            let mut denominator = [zero; LANES / $width];
            let mut bad = false;
            for ((s, p), f) in signal.iter().zip(profile).zip(floor) {
                for i in 0..LANES / $width {
                    let offset = i * $width;
                    // SAFETY: each vector is entirely within the fixed-size array.
                    let (s, p, f) = unsafe {
                        (
                            $load(s.as_ptr().add(offset)),
                            $load(p.as_ptr().add(offset)),
                            $load(f.as_ptr().add(offset)),
                        )
                    };
                    let variance = $add(f, $abs($mul(intensity, p)));
                    bad |= $bad(variance, zero);
                    let q = $div(p, variance);
                    numerator[i] = $fma(s, q, numerator[i]);
                    denominator[i] = $fma(p, q, denominator[i]);
                }
            }
            for i in 0..LANES / $width {
                // SAFETY: each vector is entirely within the fixed-size array.
                unsafe {
                    $store(l1.as_mut_ptr().add(i * $width), numerator[i]);
                    $store(l2.as_mut_ptr().add(i * $width), denominator[i]);
                }
            }
            bad
        }
    };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn abs_avx2(v: std::arch::x86_64::__m256d) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;
    _mm256_andnot_pd(_mm256_set1_pd(-0.), v)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn bad_variance_avx2(v: std::arch::x86_64::__m256d, zero: std::arch::x86_64::__m256d) -> bool {
    use std::arch::x86_64::*;
    _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_NGT_UQ>(v, zero)) != 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn bad_variance_avx512(v: std::arch::x86_64::__m512d, zero: std::arch::x86_64::__m512d) -> bool {
    use std::arch::x86_64::*;
    _mm512_cmp_pd_mask::<_CMP_NGT_UQ>(v, zero) != 0
}

#[cfg(target_arch = "x86_64")]
ml_step_x86!(
    ml_step_avx2,
    "avx2,fma",
    4,
    _mm256_set1_pd,
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_add_pd,
    _mm256_mul_pd,
    _mm256_fmadd_pd,
    _mm256_div_pd,
    abs_avx2,
    bad_variance_avx2
);
#[cfg(target_arch = "x86_64")]
ml_step_x86!(
    ml_step_avx512,
    "avx512f",
    8,
    _mm512_set1_pd,
    _mm512_loadu_pd,
    _mm512_storeu_pd,
    _mm512_add_pd,
    _mm512_mul_pd,
    _mm512_fmadd_pd,
    _mm512_div_pd,
    _mm512_abs_pd,
    bad_variance_avx512
);

/// The staged scalar reference for [`ml_step`]: one point at a time.
fn ml_step_reference(a: &Active, i0: f64) -> Option<(f64, f64)> {
    let (mut l1, mut l2) = ([0.0; LANES], [0.0; LANES]);
    for i in 0..a.signal.len() {
        let (q, bad) = ml_terms(a.profile[i], a.floor[i], i0);
        if bad {
            return None;
        }
        let (l1, l2) = (&mut l1[i % LANES], &mut l2[i % LANES]);
        ml_add(l1, l2, a.signal[i], q, a.profile[i]);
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
    fit_profile_with(d, b, m, p, eps, maxiter, ml_step, &mut Active::new())
}

/// [`fit_profile`] with the given ML iteration sums.
#[allow(clippy::too_many_arguments)]
fn fit_profile_with(
    d: &[f64],
    b: &[f64],
    m: &[bool],
    p: &[f64],
    eps: f64,
    maxiter: usize,
    step: fn(&Active, f64) -> Option<(f64, f64)>,
    active: &mut Active,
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
    active.gather(d, b, m, p);
    while niter < maxiter {
        let Some((sum1, sum2)) = step(active, i0) else {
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
/// A reflection's transformed counts and background, kept as f32 while it
/// waits for its profile (plan §6: store as f32, accumulate in f64). Every
/// fit goes through it, so the result does not depend on the wait.
pub struct FitGrid {
    frames: [i32; 2],
    counts: Vec<f32>,
    background: Vec<f32>,
}

impl FitGrid {
    pub const BYTES: usize = 2 * POINTS * size_of::<f32>();

    pub fn transform(
        spec: &Spec,
        panel: &Panel,
        cs: &Kabsch,
        sb: &quicken_reflection::table::Shoebox,
    ) -> Option<Self> {
        let (c, b) = transform_shoebox(spec, panel, cs, sb, false).ok()?;
        Some(Self::from_grids(sb.bbox, c, b?))
    }

    fn from_grids(bbox: [i32; 6], counts: Vec<f32>, background: Vec<f32>) -> Self {
        Self {
            frames: [bbox[4], bbox[5]],
            counts,
            background,
        }
    }

    pub fn fit(&self, spec: &Spec, cs: &Kabsch, reference: &[f64]) -> Option<Fit> {
        self.fit_with(spec, cs, reference, ml_step)
    }

    /// [`FitGrid::fit`] with the staged reference of the ML iteration.
    pub fn fit_reference(&self, spec: &Spec, cs: &Kabsch, reference: &[f64]) -> Option<Fit> {
        self.fit_with(spec, cs, reference, ml_step_reference)
    }

    fn fit_with(
        &self,
        spec: &Spec,
        cs: &Kabsch,
        reference: &[f64],
        step: fn(&Active, f64) -> Option<(f64, f64)>,
    ) -> Option<Fit> {
        FIT.with_borrow_mut(
            |FitScratch {
                 reverse,
                 mask,
                 active,
                 counts,
                 background,
             }| {
                spec.grid_mask_into(self.frames, cs.phi, cs.zeta, reverse, mask)
                    .ok()?;
                counts.clear();
                counts.extend(self.counts.iter().map(|&x| f64::from(x)));
                background.clear();
                background.extend(self.background.iter().map(|&x| f64::from(x)));
                let (c, b) = (&*counts, &*background);
                fit_profile_with(c, b, mask, reference, 1e-3, 100, step, active).ok()
            },
        )
    }
}

/// A transformed reference spot: the profiles it adds to with their
/// weights, and its profile on the grid.
pub type ReferenceSpot = (Vec<(usize, f64)>, Vec<f64>);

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
            let factor = weight / total;
            for (d, &p) in data.iter_mut().zip(profile) {
                *d += factor * p;
            }
            self.count[index] += 1;
        }
    }

    /// [`Profiles::add`] for each spot in order, profiles in parallel. Each
    /// profile takes its spots in the given order, so the sums are those of
    /// adding the spots one at a time.
    pub fn add_all(&mut self, spots: &[ReferenceSpot]) {
        use rayon::prelude::*;
        // Spot totals, and each profile's (spot, weight) in spot order.
        let totals: Vec<f64> = spots.iter().map(|(_, p)| p.iter().sum()).collect();
        let mut by_profile: Vec<Vec<(usize, f64)>> = vec![Vec::new(); self.data.len()];
        for (i, ((targets, _), &total)) in spots.iter().zip(&totals).enumerate() {
            // NaN totals are skipped too, as in DIALS.
            if total.is_nan() || total <= 0. {
                continue;
            }
            for &(index, weight) in targets {
                by_profile[index].push((i, weight));
            }
        }
        // Grid points are independent too: split each profile into its e3
        // planes so a frame's few active profiles still fill the pool.
        const PLANE: usize = GRID * GRID;
        let mut work = Vec::new();
        for ((data, count), list) in self.data.iter_mut().zip(&mut self.count).zip(&by_profile) {
            if list.is_empty() {
                continue;
            }
            *count += list.len();
            let data = data.get_or_insert_with(|| vec![0.; POINTS]);
            for (k, plane) in data.as_chunks_mut::<PLANE>().0.iter_mut().enumerate() {
                work.push((k * PLANE, plane, list));
            }
        }
        work.into_par_iter().for_each(|(start, plane, list)| {
            for &(i, weight) in list {
                // One division per spot, not per point (plan §6.4, change 3).
                let factor = weight / totals[i];
                let profile = &spots[i].1[start..start + PLANE];
                for (d, &p) in plane.iter_mut().zip(profile) {
                    *d += factor * p;
                }
            }
        });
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
    use quicken_index::linalg::scale;

    #[test]
    fn parallel_profile_adds_match_sequential_adds() {
        let spots: Vec<ReferenceSpot> = (0..40)
            .map(|s| {
                let targets = vec![(s % 5, 0.25 + (s % 3) as f64 / 7.), ((s * 3 + 1) % 5, 0.5)];
                let profile = (0..POINTS)
                    .map(|i| ((i * 31 + s * 17) % 101) as f64 / 13. - (s % 4) as f64)
                    .collect();
                (targets, profile)
            })
            .collect();
        let (mut one, mut all) = (Profiles::new(5), Profiles::new(5));
        for (targets, profile) in &spots {
            one.add(targets, profile);
        }
        all.add_all(&spots);
        assert_eq!(one.count, all.count);
        for (a, b) in one.data.iter().zip(&all.data) {
            let bits = |v: &Option<Vec<f64>>| {
                v.as_ref()
                    .map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
            };
            assert_eq!(bits(a), bits(b));
        }
    }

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
        for (actual, expected) in grid.take_planes().into_iter().zip(scalar) {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
        assert!(
            grid.0.iter().flatten().all(|&v| v.to_bits() == 0),
            "take_planes leaves the grid zeroed"
        );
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
            let (ab, bb) = (ab.unwrap(), bb.unwrap());
            for (x, y) in a.iter().chain(&ab).zip(b.iter().chain(&bb)) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
            // DIALS' per-pixel order in f64 gives the same sums up to f32
            // rounding (plan §6.4, change 2).
            let (c, cb) = transform_dials_order(&spec, &panel, &cs, pixels).unwrap();
            for (ours, dials) in [(&a, &c), (&ab, &cb.unwrap())] {
                let largest = dials.iter().fold(0f64, |m, v| m.max(v.abs()));
                let worst = ours
                    .iter()
                    .zip(dials.iter())
                    .fold(0f64, |m, (x, y)| m.max((x - y).abs()));
                assert!(worst <= 2e-6 * largest, "{worst} against {largest}");
            }
        }
    }

    #[test]
    fn reference_transform_matches_separate_transforms() {
        use crate::shoebox::{FOREGROUND, VALID};
        let panel = Panel::new(
            [-50., 50., -100.],
            [1., 0., 0.],
            [0., -1., 0.],
            [1.; 2],
            [100; 2],
            None,
        )
        .unwrap();
        let s1 = scale(normalize([0.2, 0.1, -1.]), 1.);
        let bbox = [62, 79, 32, 49, 20, 34];
        let n = 17 * 17 * 14;
        let spec = Spec {
            sigma_b: 0.0006,
            sigma_m: 0.007,
            n_sigma: 4.5,
            first_frame: 0,
            first_angle: 0.,
            oscillation: 0.0035,
        };
        let cs = Kabsch::new([0., 1., 0.], [0., 0., -1.], s1, 27. * 0.0035);
        let sb = quicken_reflection::table::Shoebox {
            panel: 0,
            bbox,
            data: (0..n).map(|i| ((i * 37 % 101) as f32 - 9.) / 7.).collect(),
            background: (0..n).map(|i| (i % 13) as f32 / 3.).collect(),
            mask: (0..n)
                .map(|i| if i % 11 == 0 { 0 } else { VALID | FOREGROUND })
                .collect(),
        };
        let (model, grid) = transform_for_reference(&spec, &panel, &cs, &sb).unwrap();
        let (alone, _) = transform_shoebox(&spec, &panel, &cs, &sb, true).unwrap();
        let fit = FitGrid::transform(&spec, &panel, &cs, &sb).unwrap();
        assert!(model.iter().any(|&v| v != 0.));
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let bits32 = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&model), bits(&widen(&alone)));
        assert_eq!(bits32(&grid.counts), bits32(&fit.counts));
        assert_eq!(bits32(&grid.background), bits32(&fit.background));
        assert_eq!(grid.frames, fit.frames);
    }

    #[test]
    fn corners_match_the_direct_formula() {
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
            let s0 = [0., 0., -1.0332];
            for (sigma_b, ray) in [
                (0.0005, [0.21, 0.13, -0.97]),
                (0.002, [-0.33, 0.41, -0.85]),
                (0.0003, [0.05, -0.62, -0.78]),
            ] {
                let spec = Spec {
                    sigma_b,
                    sigma_m: 0.003,
                    n_sigma: 4.5,
                    first_frame: 0,
                    first_angle: 0.,
                    oscillation: 0.002,
                };
                let s1 = scale(normalize(ray), 1.0332);
                let cs = Kabsch::new([1., 0., 0.], s0, s1, 0.3);
                let px = panel.mm_to_px(panel.ray_intersection(s1).unwrap());
                let (x0, y0) = (px[0].floor() as i32 - 9, px[1].floor() as i32 - 7);
                let bbox = [x0, x0 + 19, y0, y0 + 15, 0, 3];
                let g64 = CornerFrame64::new(&spec, &panel, &cs, bbox).unwrap();
                let g = CornerFrame::new(&spec, &panel, &cs, bbox).unwrap();
                let (mut worst64, mut worst32) = (0f64, 0f64);
                for j in 0..=15 {
                    let mut row = vec![[0f32; 2]; 20];
                    let mut reference = row.clone();
                    corner_row(&g, 0, j, &mut row);
                    corner_row_reference(&g, 0, j, &mut reference);
                    for i in 0..=19 {
                        assert_eq!(row[i].map(f32::to_bits), reference[i].map(f32::to_bits));
                        let direct = corner_direct(
                            &spec,
                            &panel,
                            &cs,
                            [f64::from(x0) + i as f64, f64::from(y0) + j as f64],
                        );
                        let ours = g64.corner(i as f64, j as f64);
                        for a in 0..2 {
                            worst64 = worst64.max((ours[a] - direct[a]).abs());
                            worst32 = worst32.max((f64::from(row[i][a]) - ours[a]).abs());
                        }
                    }
                }
                // The same corners as the direct form, whose own rounding is
                // about 1e-12 cells; f32 keeps them to a few 1e-6 cells.
                assert!(worst64 < 1e-11, "{worst64} cells");
                assert!(worst32 < 1e-5, "{worst32} cells");
            }
        }
    }

    #[test]
    fn row_clipping_matches_dials_cell_clipping() {
        // Pixels of many sizes, shears and rotations, some off the grid.
        let (mut ours, mut ours32, mut dials) = (Vec::new(), Vec::new(), Vec::new());
        let mut seed = 12345u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..20000 {
            let (cx, cy) = (next() * 13. - 1., next() * 13. - 1.);
            let size = 0.05 + next() * 3.;
            let (angle, shear) = (next() * std::f64::consts::TAU, next() * 0.6 - 0.3);
            let (c, s) = (angle.cos(), angle.sin());
            let aspect = 0.5 + next();
            let corner = |u: f64, v: f64| {
                let (u, v) = (u * size, (v + shear * u) * size * aspect);
                [cx + c * u - s * v, cy + s * u + c * v]
            };
            let quad = [
                corner(-0.5, -0.5),
                corner(0.5, -0.5),
                corner(0.5, 0.5),
                corner(-0.5, 0.5),
            ];
            if area(&quad).abs() < 1e-6 {
                continue;
            }
            // Both clip the same f32 corners; ours clips in f32.
            let quad32 = quad.map(|p| p.map(|v| v as f32));
            quad_to_grid(quad32, &mut ours32).unwrap();
            ours.clear();
            ours.extend(ours32.iter().map(|&(c, f)| (c, f64::from(f))));
            quad_to_grid_dials(quad32.map(|p| p.map(f64::from)), &mut dials).unwrap();
            let total = |m: &[(usize, f64)]| m.iter().map(|x| x.1).sum::<f64>();
            let close = 2e-5;
            assert!(
                (total(&ours) - total(&dials)).abs() < close,
                "{quad:?}: {ours:?} vs {dials:?}"
            );
            // Cells DIALS finds with a non-negligible share appear in the
            // same order with the same fraction to rounding.
            let mut j = 0;
            for &(cell, f) in &dials {
                let found = ours[j..].iter().position(|&(c, _)| c == cell);
                match found {
                    Some(k) => {
                        assert!(
                            (ours[j + k].1 - f).abs() < close,
                            "{cell}: {} vs {f}",
                            ours[j + k].1
                        );
                        j += k + 1;
                    }
                    None => assert!(f < close, "cell {cell} with {f} missing"),
                }
            }
            for &(_, f) in &ours {
                assert!(f > 0.);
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
            let mut a = Active::new();
            a.gather(&d[..len], &b[..len], &m, &p[..len]);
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
        let mut a = Active::new();
        a.gather(
            &[1.; LANES + 1],
            &[0.; LANES + 1],
            &[true; LANES + 1],
            &[0.5; LANES + 1],
        );
        for index in [0, LANES - 1, LANES] {
            for floor in [f64::NAN, -0.5, -1.] {
                a.floor[index] = floor;
                assert_eq!(ml_step(&a, 1.), None);
                assert_eq!(ml_step_reference(&a, 1.), None);
            }
            a.floor[index] = 1e-10;
        }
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
