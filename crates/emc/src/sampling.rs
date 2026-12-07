//! Rotation sampling (plan Design §Rotation sampling; [L&E] Appendix C, emc.md §2.4).
//!
//! The 600-cell's 120 vertices are the binary icosahedral group 2I. Each of its 600
//! tetrahedral cells is refined into an fcc lattice with `n` divisions per edge, and
//! the points are projected onto S³. One of each ±q pair is a rotation: M_rot(n) =
//! 10(5n³ + n). A sample's weight is its Voronoi volume, `f_k / |q̃|⁴` for a point q̃
//! on the polytope (`f_k` the angular deficit of a vertex, edge, face or interior
//! point; `(q·c)/|q̃|³` with `q·c = h/|q̃|` for every cell, `h` the same for all),
//! normalised to Σw = 1.
//!
//! **Fundamental zone.** Orientations `R` and `g·R` are equivalent for `g` in the Laue
//! group G. A sample is kept when it is closest to the identity among its G-images
//! (`|q₀| ≥ |(g·q)₀|`, the Dirichlet zone), ties going to the lexicographically
//! largest canonical quaternion. The sample set is invariant under left multiplication
//! by 2I, so when G is conjugate to a subgroup of the icosahedral rotation group
//! (1, 2, 222, 3, 32, 23), the samples are first rotated by a fixed `u` that maps that
//! subgroup onto G. Then the zone holds exactly one sample of each G-orbit, and the
//! zone samples expanded by G are the full set. For groups with 4- or 6-fold axes
//! (not in 2I), `u` aligns the largest such subgroup and the remaining boundaries are
//! approximate: the expanded zone covers SO(3) with a slightly larger radius
//! (measured; parity record, packet 2).
//!
//! **Order.** Samples are sorted along a 4D Hilbert curve of their canonical
//! quaternion, so consecutive orientations are close (model reads stay in cache).

use std::collections::HashMap;
use std::sync::OnceLock;

use rayon::prelude::*;

use crate::quaternion::{
    IDENTITY, Quat, angle, axis_angle, canonical, conj, dot, mul, neg, normalize,
};

/// The golden ratio τ.
pub const TAU: f64 = std::f64::consts::GOLDEN_RATIO;

/// M_rot(n) over SO(3).
pub fn m_rot(n: u32) -> u64 {
    let n = u64::from(n);
    10 * (5 * n * n * n + n)
}

/// The covering angle δθ(n) = 4/(nτ³) ≈ 0.944/n (radians) of [L&E] (C7).
pub fn delta_theta(n: u32) -> f64 {
    4.0 / (f64::from(n) * TAU.powi(3))
}

/// The angular deficit factor of a vertex (`k = 0`: 20(3α − π)/(4π) ≈ 0.877), an edge
/// (`k = 1`: 5α/(2π) ≈ 0.980) or a face or cell interior (1), α = acos(1/3).
fn deficit(k: usize) -> f64 {
    let alpha = (1.0f64 / 3.0).acos();
    match k {
        0 => 20.0 * (3.0 * alpha - std::f64::consts::PI) / (4.0 * std::f64::consts::PI),
        1 => 5.0 * alpha / (2.0 * std::f64::consts::PI),
        _ => 1.0,
    }
}

/// The 600-cell: vertices (2I), edges, faces and cells by vertex index.
#[derive(Debug)]
pub struct Polytope {
    pub vertices: Vec<Quat>,
    pub edges: Vec<[u16; 2]>,
    pub faces: Vec<[u16; 3]>,
    pub cells: Vec<[u16; 4]>,
}

fn even_permutations() -> Vec<[usize; 4]> {
    let mut out = Vec::new();
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..4 {
                for d in 0..4 {
                    let p = [a, b, c, d];
                    let distinct = (0..4).all(|i| (i + 1..4).all(|j| p[i] != p[j]));
                    let inversions = (0..4)
                        .flat_map(|i| (i + 1..4).map(move |j| (i, j)))
                        .filter(|&(i, j)| p[i] > p[j])
                        .count();
                    if distinct && inversions % 2 == 0 {
                        out.push(p);
                    }
                }
            }
        }
    }
    out
}

/// The 600-cell, built once.
pub fn polytope() -> &'static Polytope {
    static P: OnceLock<Polytope> = OnceLock::new();
    P.get_or_init(|| {
        let mut v: Vec<Quat> = Vec::with_capacity(120);
        for i in 0..4 {
            for s in [1.0, -1.0] {
                let mut q = [0.0; 4];
                q[i] = s;
                v.push(q);
            }
        }
        for s in 0..16 {
            v.push([0, 1, 2, 3].map(|i| if s >> i & 1 == 1 { -0.5 } else { 0.5 }));
        }
        let base = [TAU / 2.0, 0.5, 0.5 / TAU, 0.0];
        for p in even_permutations() {
            for s in 0..8 {
                let mut q = [0.0; 4];
                for k in 0..3 {
                    q[p[k]] = if s >> k & 1 == 1 { -base[k] } else { base[k] };
                }
                v.push(q);
            }
        }
        debug_assert_eq!(v.len(), 120);
        // Neighbours are at q·p = τ/2 (edge length 1/τ).
        let adjacent = |a: usize, b: usize| (dot(v[a], v[b]) - TAU / 2.0).abs() < 1e-9;
        let nv = v.len();
        let mut edges = Vec::new();
        let mut faces = Vec::new();
        let mut cells = Vec::new();
        for a in 0..nv {
            for b in a + 1..nv {
                if !adjacent(a, b) {
                    continue;
                }
                edges.push([a as u16, b as u16]);
                for c in b + 1..nv {
                    if !(adjacent(a, c) && adjacent(b, c)) {
                        continue;
                    }
                    faces.push([a as u16, b as u16, c as u16]);
                    for d in c + 1..nv {
                        if adjacent(a, d) && adjacent(b, d) && adjacent(c, d) {
                            cells.push([a as u16, b as u16, c as u16, d as u16]);
                        }
                    }
                }
            }
        }
        Polytope {
            vertices: v,
            edges,
            faces,
            cells,
        }
    })
}

/// The 60 rotations of the icosahedral group (2I modulo ±1), canonical.
pub fn icosahedral_rotations() -> Vec<Quat> {
    let mut out: Vec<Quat> = Vec::new();
    for &q in &polytope().vertices {
        let c = canonical(q);
        if !out.iter().any(|p| angle(*p, c) < 1e-9) {
            out.push(c);
        }
    }
    out
}

/// Lexicographic comparison with a tolerance: `Some(true)` if `a > b`.
fn lex_greater(a: Quat, b: Quat, tol: f64) -> Option<bool> {
    for i in 0..4 {
        if a[i] - b[i] > tol {
            return Some(true);
        }
        if b[i] - a[i] > tol {
            return Some(false);
        }
    }
    None
}

const TOL: f64 = 1e-10;

/// Whether the canonical `q` is its G-orbit's representative in the Dirichlet zone.
fn in_zone(q: Quat, group: &[Quat]) -> bool {
    let q0 = q[0].abs();
    for &g in &group[1..] {
        let p = mul(g, q);
        let p0 = p[0].abs();
        if p0 > q0 + TOL {
            return false;
        }
        if (p0 - q0).abs() <= TOL && lex_greater(canonical(p), q, TOL) == Some(true) {
            return false;
        }
    }
    true
}

/// A set of sample rotations with weights.
#[derive(Debug, Clone, PartialEq)]
pub struct Sampling {
    pub n: u32,
    /// The Laue group G (identity first); `[IDENTITY]` for all of SO(3).
    pub group: Vec<Quat>,
    /// The fixed rotation applied to the 600-cell samples (`q = u·q̃`).
    pub align: Quat,
    /// The order of the subgroup of G that `align` makes an exact symmetry of the
    /// samples (|G| when the zone is exact).
    pub exact_order: usize,
    /// Canonical unit quaternions, in Hilbert order.
    pub quats: Vec<Quat>,
    /// Voronoi weights, Σ = 1.
    pub weights: Vec<f64>,
    /// Σ of the kept samples' raw weights over Σ for all of SO(3): 1/|G| when exact.
    pub zone_fraction: f64,
}

impl Sampling {
    /// All of SO(3) at order `n`.
    pub fn full(n: u32) -> Sampling {
        Sampling::generate(n, &[IDENTITY], IDENTITY, 1)
    }

    /// The fundamental zone of `group` (identity first) at order `n`.
    pub fn zone(n: u32, group: &[Quat]) -> Sampling {
        let (align, exact_order) = alignment(group);
        Sampling::generate(n, group, align, exact_order)
    }

    /// The samples `u·q̃` in the zone of `group`.
    pub fn generate(n: u32, group: &[Quat], align: Quat, exact_order: usize) -> Sampling {
        assert!(n >= 1, "sampling order n must be ≥ 1");
        assert!(
            group.first() == Some(&IDENTITY),
            "the group must start with the identity"
        );
        let p = polytope();
        let nf = f64::from(n);
        let v = |i: u16| p.vertices[i as usize];
        // Every point of one element: barycentric coordinates ≥ 1 on its vertices.
        let element = |verts: &[Quat]| -> (Vec<(Quat, f64)>, f64) {
            let k = verts.len() - 1;
            let f = deficit(k);
            let mut kept = Vec::new();
            let mut total = 0.0;
            let mut visit = |coeffs: &[u32]| {
                let mut qt = [0.0; 4];
                for (c, vert) in coeffs.iter().zip(verts) {
                    for i in 0..4 {
                        qt[i] += f64::from(*c) * vert[i];
                    }
                }
                let qt = qt.map(|x| x / nf);
                let len2 = dot(qt, qt);
                let w = f / (len2 * len2);
                total += w;
                let q = mul(align, normalize(qt));
                if q == canonical(q) && in_zone(q, group) {
                    kept.push((q, w));
                }
            };
            match k {
                0 => visit(&[n]),
                1 => (1..n).for_each(|i| visit(&[n - i, i])),
                2 => {
                    for i in 1..n {
                        for j in 1..n - i {
                            visit(&[i, j, n - i - j]);
                        }
                    }
                }
                _ => {
                    for i in 1..n {
                        for j in 1..n - i {
                            for l in 1..n - i - j {
                                visit(&[i, j, l, n - i - j - l]);
                            }
                        }
                    }
                }
            }
            (kept, total)
        };
        let mut parts: Vec<(Vec<(Quat, f64)>, f64)> = Vec::new();
        parts.par_extend(p.vertices.par_iter().map(|&q| element(&[q])));
        parts.par_extend(p.edges.par_iter().map(|e| element(&[v(e[0]), v(e[1])])));
        parts.par_extend(
            p.faces
                .par_iter()
                .map(|f| element(&[v(f[0]), v(f[1]), v(f[2])])),
        );
        parts.par_extend(
            p.cells
                .par_iter()
                .map(|c| element(&[v(c[0]), v(c[1]), v(c[2]), v(c[3])])),
        );
        // Each rotation appears twice on S³ (±q).
        let full_sum: f64 = parts.iter().map(|p| p.1).sum::<f64>() / 2.0;
        let mut kept: Vec<(u64, Quat, f64)> = parts
            .into_iter()
            .flat_map(|p| p.0)
            .map(|(q, w)| (hilbert_key(q), q, w))
            .collect();
        kept.par_sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.partial_cmp(&b.1).expect("finite"))
        });
        let kept_sum: f64 = kept.iter().map(|k| k.2).sum();
        Sampling {
            n,
            group: group.to_vec(),
            align,
            exact_order,
            quats: kept.iter().map(|k| k.1).collect(),
            weights: kept.iter().map(|k| k.2 / kept_sum).collect(),
            zone_fraction: kept_sum / full_sum,
        }
    }

    pub fn len(&self) -> usize {
        self.quats.len()
    }

    pub fn is_empty(&self) -> bool {
        self.quats.is_empty()
    }

    /// The zone's representative of rotation `q`: `(g·q)` canonical, for the `g` that
    /// brings it closest to the identity.
    pub fn reduce(&self, q: Quat) -> Quat {
        let best = self
            .group
            .iter()
            .map(|&g| mul(g, q))
            .max_by(|a, b| a[0].abs().total_cmp(&b[0].abs()))
            .expect("non-empty group");
        canonical(best)
    }
}

/// A 64-bit key along a 4D Hilbert curve (Skilling 2004) of the canonical quaternion,
/// each component quantised to 16 bits.
pub fn hilbert_key(q: Quat) -> u64 {
    const B: u32 = 16;
    let c = canonical(q);
    let mut x: [u32; 4] =
        c.map(|v| (((v + 1.0) * 0.5 * 65535.0).round()).clamp(0.0, 65535.0) as u32);
    // AxesToTranspose.
    let m: u32 = 1 << (B - 1);
    let mut qb = m;
    while qb > 1 {
        let p = qb - 1;
        for i in 0..4 {
            if x[i] & qb != 0 {
                x[0] ^= p;
            } else {
                let t = (x[0] ^ x[i]) & p;
                x[0] ^= t;
                x[i] ^= t;
            }
        }
        qb >>= 1;
    }
    for i in 1..4 {
        x[i] ^= x[i - 1];
    }
    let mut t = 0;
    qb = m;
    while qb > 1 {
        if x[3] & qb != 0 {
            t ^= qb - 1;
        }
        qb >>= 1;
    }
    for xi in &mut x {
        *xi ^= t;
    }
    let mut key = 0u64;
    for bit in (0..B).rev() {
        for xi in &x {
            key = (key << 1) | u64::from(xi >> bit & 1);
        }
    }
    key
}

/// An orthonormal frame with `a` first and `b` in the plane of its first two axes.
fn frame(a: [f64; 3], b: [f64; 3]) -> [[f64; 3]; 3] {
    let n = |v: [f64; 3]| {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        v.map(|x| x / l)
    };
    let e1 = n(a);
    let d = e1[0] * b[0] + e1[1] * b[1] + e1[2] * b[2];
    let e2 = n([b[0] - d * e1[0], b[1] - d * e1[1], b[2] - d * e1[2]]);
    let e3 = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    [e1, e2, e3]
}

/// Any vector perpendicular to `a`.
fn perpendicular(a: [f64; 3]) -> [f64; 3] {
    let t = if a[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    [
        a[1] * t[2] - a[2] * t[1],
        a[2] * t[0] - a[0] * t[2],
        a[0] * t[1] - a[1] * t[0],
    ]
}

/// The closure of `gens` under multiplication (rotations, canonical).
fn closure(gens: &[Quat]) -> Vec<Quat> {
    let mut g: Vec<Quat> = vec![IDENTITY];
    let mut i = 0;
    let add = |g: &mut Vec<Quat>, q: Quat| {
        let c = canonical(q);
        if !g.iter().any(|p| angle(*p, c) < 1e-9) {
            g.push(c);
        }
    };
    for &q in gens {
        add(&mut g, q);
    }
    while i < g.len() {
        for j in 0..g.len() {
            let p = mul(g[i], g[j]);
            add(&mut g, p);
            if g.len() > 120 {
                return g;
            }
        }
        i += 1;
    }
    g
}

/// A rotation `u` with `u⁻¹·g·u` in 2I for every `g` of `sub`, if there is one.
fn conjugate_into_icosahedral(sub: &[Quat], ico: &[Quat]) -> Option<Quat> {
    let nontrivial: Vec<Quat> = sub
        .iter()
        .copied()
        .filter(|g| angle(*g, IDENTITY) > 1e-9)
        .collect();
    if nontrivial.is_empty() {
        return Some(IDENTITY);
    }
    let (ax_a, th_a) = axis_angle(nontrivial[0]);
    let second = nontrivial.iter().copied().find(|g| {
        let (ax, _) = axis_angle(*g);
        (ax[0] * ax_a[0] + ax[1] * ax_a[1] + ax[2] * ax_a[2]).abs() < 1.0 - 1e-9
    });
    let in_ico = |q: Quat| ico.iter().any(|h| angle(*h, q) < 1e-7);
    let check = |u: Quat| sub.iter().all(|&g| in_ico(mul(mul(conj(u), g), u)));
    for &ha in ico {
        let (hax, hth) = axis_angle(ha);
        if (hth - th_a).abs() > 1e-7 {
            continue;
        }
        match second {
            None => {
                let fg = frame(ax_a, perpendicular(ax_a));
                let fh = frame(hax, perpendicular(hax));
                let u = from_frames(&fg, &fh);
                if check(u) {
                    return Some(u);
                }
            }
            Some(gb) => {
                let (ax_b, th_b) = axis_angle(gb);
                let cos_g = ax_a[0] * ax_b[0] + ax_a[1] * ax_b[1] + ax_a[2] * ax_b[2];
                for &hb in ico {
                    let (hbx, hbth) = axis_angle(hb);
                    if (hbth - th_b).abs() > 1e-7 {
                        continue;
                    }
                    for sign in [1.0, -1.0] {
                        let hbx = hbx.map(|x| x * sign);
                        let cos_h = hax[0] * hbx[0] + hax[1] * hbx[1] + hax[2] * hbx[2];
                        if (cos_h - cos_g).abs() > 1e-7 {
                            continue;
                        }
                        let u = from_frames(&frame(ax_a, ax_b), &frame(hax, hbx));
                        if check(u) {
                            return Some(u);
                        }
                    }
                }
            }
        }
    }
    None
}

/// The rotation taking frame `fh` (rows) to frame `fg` (rows): `U = Fgᵀ·Fh`.
fn from_frames(fg: &[[f64; 3]; 3], fh: &[[f64; 3]; 3]) -> Quat {
    let mut m = [[0.0; 3]; 3];
    for (i, row) in m.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..3).map(|k| fg[k][i] * fh[k][j]).sum();
        }
    }
    crate::quaternion::from_matrix(&m)
}

/// The alignment `u` for `group`, and the order of the subgroup it makes exact: the
/// whole group if it is conjugate into the icosahedral group, else its largest
/// subgroup (generated by one or two elements) that is.
pub fn alignment(group: &[Quat]) -> (Quat, usize) {
    let ico = icosahedral_rotations();
    if let Some(u) = conjugate_into_icosahedral(group, &ico) {
        return (u, group.len());
    }
    let mut subs: Vec<Vec<Quat>> = Vec::new();
    for i in 0..group.len() {
        for j in i..group.len() {
            let s = closure(&[group[i], group[j]]);
            if s.len() < group.len() {
                subs.push(s);
            }
        }
    }
    subs.sort_by_key(|s| std::cmp::Reverse(s.len()));
    for s in subs {
        if let Some(u) = conjugate_into_icosahedral(&s, &ico) {
            return (u, s.len());
        }
    }
    (IDENTITY, 1)
}

/// Nearest-sample lookup on S³ (both ±q of each sample), by a 4D grid.
#[derive(Debug)]
pub struct NearestIndex<'a> {
    sampling: &'a Sampling,
    cell: f64,
    grid: HashMap<[i32; 4], Vec<u32>>,
}

impl<'a> NearestIndex<'a> {
    /// The grid's cell is twice the covering radius on S³ (δθ, as a quaternion
    /// distance ≈ δθ/2): a sample within that distance is always found.
    pub fn new(sampling: &'a Sampling) -> NearestIndex<'a> {
        let cell = delta_theta(sampling.n) * 1.5;
        let mut grid: HashMap<[i32; 4], Vec<u32>> = HashMap::new();
        for (i, &q) in sampling.quats.iter().enumerate() {
            for s in [q, neg(q)] {
                grid.entry(s.map(|x| (x / cell).floor() as i32))
                    .or_default()
                    .push(i as u32);
            }
        }
        NearestIndex {
            sampling,
            cell,
            grid,
        }
    }

    /// The sample nearest `q` (as a rotation, no group), with the angle, if one lies
    /// within the search radius.
    pub fn nearest_plain(&self, q: Quat) -> Option<(u32, f64)> {
        let key = q.map(|x| (x / self.cell).floor() as i32);
        let mut best: Option<(u32, f64)> = None;
        for d in 0..81 {
            let off = [d % 3, d / 3 % 3, d / 9 % 3, d / 27].map(|o| o - 1);
            let k = [0, 1, 2, 3].map(|i| key[i] + off[i]);
            if let Some(list) = self.grid.get(&k) {
                for &i in list {
                    let c = dot(q, self.sampling.quats[i as usize]).abs();
                    if best.is_none_or(|b| c > b.1) {
                        best = Some((i, c));
                    }
                }
            }
        }
        best.map(|(i, c)| (i, 2.0 * c.min(1.0).acos()))
    }

    /// The sample nearest rotation `q` modulo the group: the zone sample `z` and the
    /// angle to the nearest `g·z`.
    pub fn nearest(&self, q: Quat) -> Option<(u32, f64)> {
        self.sampling
            .group
            .iter()
            .filter_map(|&g| self.nearest_plain(mul(conj(g), q)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }
}

/// Each fine sample's coarse parent: the coarse sample whose Voronoi cell (modulo the
/// group) holds it, i.e. the nearest. `None` if a fine sample has no coarse sample
/// within the search radius (never for a covering coarse set).
pub fn parents(fine: &Sampling, coarse: &Sampling) -> Option<Vec<u32>> {
    let index = NearestIndex::new(coarse);
    fine.quats
        .par_iter()
        .map(|&q| index.nearest(q).map(|(i, _)| i))
        .collect()
}

/// Count uniform rotations in the zone's Voronoi cells. Also mark cells hit
/// through a nonidentity group image after reducing the draw into the zone.
pub fn voronoi_counts(zone: &Sampling, draws: usize, seed: u64) -> (Vec<u64>, Vec<bool>) {
    let index = NearestIndex::new(zone);
    let chunk = 1 << 16;
    let empty = || (vec![0; zone.len()], vec![false; zone.len()]);
    (0..draws.div_ceil(chunk))
        .into_par_iter()
        .map(|c| {
            let mut rng =
                crate::rng::Rng::new(seed ^ (c as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let (mut counts, mut boundary) = empty();
            for _ in 0..chunk.min(draws - c * chunk) {
                let q = zone.reduce(rng.quaternion());
                let best = zone
                    .group
                    .iter()
                    .enumerate()
                    .filter_map(|(g, &op)| {
                        index
                            .nearest_plain(mul(conj(op), q))
                            .map(|(j, distance)| (g, j, distance))
                    })
                    .min_by(|a, b| a.2.total_cmp(&b.2));
                if let Some((g, j, _)) = best {
                    counts[j as usize] += 1;
                    boundary[j as usize] |= g != 0;
                }
            }
            (counts, boundary)
        })
        .reduce(empty, |mut a, b| {
            for i in 0..a.0.len() {
                a.0[i] += b.0[i];
                a.1[i] |= b.1[i];
            }
            a
        })
}

impl Sampling {
    /// Replace approximate weights in an inexact zone with the measured
    /// Voronoi volumes. Use one draw's worth of the original prior to keep
    /// all weights positive even when a small cell gets no hits.
    pub fn calibrate_weights(&mut self, draws: usize, seed: u64) {
        if draws == 0 || self.exact_order == self.group.len() {
            return;
        }
        let (counts, _) = voronoi_counts(self, draws, seed);
        let norm = counts.iter().sum::<u64>() as f64 + 1.;
        for (weight, count) in self.weights.iter_mut().zip(counts) {
            *weight = (*weight + count as f64) / norm;
        }
    }
}

/// Covering statistics from random rotations: the largest and mean angle (radians)
/// to the nearest sample modulo the group, the fraction farther than δθ(n), and how
/// many found none in range.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Covering {
    pub max: f64,
    pub mean: f64,
    pub beyond: f64,
    pub misses: usize,
}

pub fn covering(sampling: &Sampling, randoms: usize, seed: u64) -> Covering {
    let index = NearestIndex::new(sampling);
    let dt = delta_theta(sampling.n);
    let chunk = 4096;
    let results: Vec<(f64, f64, usize, usize)> = (0..randoms.div_ceil(chunk))
        .into_par_iter()
        .map(|c| {
            let mut rng = crate::rng::Rng::new(seed ^ (c as u64).wrapping_mul(0x9e37_79b9));
            let (mut max, mut sum, mut beyond, mut misses) = (0.0f64, 0.0, 0, 0);
            for _ in 0..chunk.min(randoms - c * chunk) {
                match index.nearest(rng.quaternion()) {
                    Some((_, a)) => {
                        max = max.max(a);
                        sum += a;
                        beyond += usize::from(a > dt);
                    }
                    None => misses += 1,
                }
            }
            (max, sum, beyond, misses)
        })
        .collect();
    let misses: usize = results.iter().map(|r| r.3).sum();
    let found = (randoms - misses).max(1) as f64;
    Covering {
        max: results.iter().map(|r| r.0).fold(0.0, f64::max),
        mean: results.iter().map(|r| r.1).sum::<f64>() / found,
        beyond: results.iter().map(|r| r.2).sum::<usize>() as f64 / found,
        misses,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symmetry::{b_matrix, laue_rotations};
    use quicken_index::symmetry::SpaceGroup;

    #[test]
    fn polytope_counts() {
        let p = polytope();
        assert_eq!(
            (
                p.vertices.len(),
                p.edges.len(),
                p.faces.len(),
                p.cells.len()
            ),
            (120, 720, 1200, 600)
        );
        assert_eq!(icosahedral_rotations().len(), 60);
        assert!((deficit(0) - 0.877_398).abs() < 1e-6 && (deficit(1) - 0.979_566).abs() < 1e-6);
    }

    #[test]
    fn full_counts_and_weights() {
        for n in 1..=8 {
            let s = Sampling::full(n);
            assert_eq!(s.len() as u64, m_rot(n), "n = {n}");
            assert!((s.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!((s.zone_fraction - 1.0).abs() < 1e-12);
        }
        // The lightest (vertex) to heaviest (cell centre) weight, [L&E] (C14): ≈ 0.644.
        let s = Sampling::full(4);
        let (lo, hi) = s
            .weights
            .iter()
            .fold((f64::MAX, 0.0f64), |(l, h), &w| (l.min(w), h.max(w)));
        assert!((lo / hi - 0.644).abs() < 0.01, "{}", lo / hi);
    }

    fn group(sg: &str, cell: [f64; 6]) -> Vec<Quat> {
        laue_rotations(
            &SpaceGroup::from_name(sg).unwrap(),
            &b_matrix(cell).unwrap(),
        )
        .unwrap()
    }

    const CUBIC: [f64; 6] = [51.07, 51.07, 51.07, 90.0, 90.0, 90.0];
    const HEX: [f64; 6] = [50.0, 50.0, 60.0, 90.0, 90.0, 120.0];
    const TET: [f64; 6] = [79.1, 79.1, 37.9, 90.0, 90.0, 90.0];

    /// For groups inside the icosahedral group, the zone holds M_rot/|G| samples and
    /// expands by G to exactly the (aligned) full set.
    #[test]
    fn exact_zones_expand_to_the_full_set() {
        for (sg, cell) in [
            ("C2", [20.0, 10.0, 12.0, 90.0, 110.0, 90.0]),
            ("P222", [20.0, 30.0, 40.0, 90.0, 90.0, 90.0]),
            ("P3", HEX),
            ("P321", HEX),
            ("I23", CUBIC),
        ] {
            let g = group(sg, cell);
            let n = 5;
            let zone = Sampling::zone(n, &g);
            assert_eq!(zone.exact_order, g.len(), "{sg}");
            assert_eq!(zone.len() as u64 * g.len() as u64, m_rot(n), "{sg}");
            assert!(
                (zone.zone_fraction * g.len() as f64 - 1.0).abs() < 1e-12,
                "{sg}"
            );
            let full = Sampling::generate(n, &[IDENTITY], zone.align, 1);
            let index = NearestIndex::new(&full);
            let mut hit = vec![false; full.len()];
            for &z in &zone.quats {
                for &gg in &g {
                    let (i, a) = index.nearest_plain(mul(gg, z)).unwrap();
                    assert!(a < 1e-7, "{sg}: expanded sample not in the full set");
                    hit[i as usize] = true;
                }
            }
            assert!(hit.iter().all(|&h| h), "{sg}: full set not reproduced");
        }
    }

    #[test]
    fn inexact_zones_are_close() {
        for (sg, cell) in [("P43212", TET), ("P6122", HEX), ("I432", CUBIC)] {
            let g = group(sg, cell);
            let n = 6;
            let zone = Sampling::zone(n, &g);
            assert!(zone.exact_order < g.len());
            let ratio = zone.len() as f64 * g.len() as f64 / m_rot(n) as f64;
            assert!((ratio - 1.0).abs() < 0.1, "{sg}: {ratio}");
            let c = covering(&zone, 20_000, 3);
            assert_eq!(c.misses, 0);
            assert!(
                c.max < 1.5 * delta_theta(n),
                "{sg}: {} vs {}",
                c.max,
                delta_theta(n)
            );
        }
    }

    #[test]
    fn covering_radius() {
        let n = 6;
        let c = covering(&Sampling::full(n), 100_000, 1);
        assert_eq!(c.misses, 0);
        assert!(
            c.max <= delta_theta(n) * 1.001 && c.max > 0.8 * delta_theta(n),
            "{c:?}"
        );
    }

    #[test]
    fn parents_are_nearest() {
        let g = group("I23", CUBIC);
        let (coarse, fine) = (Sampling::zone(3, &g), Sampling::zone(7, &g));
        let p = parents(&fine, &coarse).unwrap();
        for (k, &f) in fine.quats.iter().enumerate() {
            // Brute force over the coarse zone expanded by G.
            let best = (0..coarse.len())
                .map(|j| {
                    let a = g
                        .iter()
                        .map(|&gg| angle(mul(gg, coarse.quats[j]), f))
                        .fold(f64::MAX, f64::min);
                    (j, a)
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            let chosen = g
                .iter()
                .map(|&gg| angle(mul(gg, coarse.quats[p[k] as usize]), f))
                .fold(f64::MAX, f64::min);
            assert!(chosen <= best.1 + 1e-12, "fine {k}");
        }
    }

    #[test]
    fn hilbert_order_is_local() {
        let s = Sampling::full(10);
        let step: f64 =
            s.quats.windows(2).map(|w| angle(w[0], w[1])).sum::<f64>() / (s.len() - 1) as f64;
        // Close to the sample spacing (~δθ), far below a random order's ~2 rad.
        assert!(step < 3.0 * delta_theta(10), "{step}");
    }
}
