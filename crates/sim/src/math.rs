//! Small fixed-size linear algebra and the transcendental functions, all from `libm`
//! so results are the same on every platform (docs/sim.md §1).

pub type V3 = [f64; 3];
/// Row-major: `m[row][col]`.
pub type M3 = [[f64; 3]; 3];

pub use libm::{atan2, cos, erf, exp, lgamma, log, pow, sin};

pub const PI: f64 = std::f64::consts::PI;

pub fn sq(x: f64) -> f64 {
    x * x
}

pub fn deg(x: f64) -> f64 {
    x * (PI / 180.0)
}

pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

pub fn normalize(a: V3) -> V3 {
    scale(a, 1.0 / norm(a))
}

pub fn mat_vec(m: &M3, v: V3) -> V3 {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

/// `m · [h, k, l]` for integer indices.
pub fn mat_hkl(m: &M3, h: [i32; 3]) -> V3 {
    mat_vec(m, h.map(f64::from))
}

pub fn mat_mul(a: &M3, b: &M3) -> M3 {
    let mut o = [[0.0; 3]; 3];
    for (i, row) in o.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    o
}

pub fn transpose(m: &M3) -> M3 {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

pub fn det(m: &M3) -> f64 {
    dot(m[0], cross(m[1], m[2]))
}

pub fn inverse(m: &M3) -> M3 {
    let d = det(m);
    let c0 = cross(m[1], m[2]);
    let c1 = cross(m[2], m[0]);
    let c2 = cross(m[0], m[1]);
    // Columns of the inverse are the cofactor rows / det.
    transpose(&[scale(c0, 1.0 / d), scale(c1, 1.0 / d), scale(c2, 1.0 / d)])
}

/// Right-handed rotation by `angle` (radians) about unit `axis` (Rodrigues).
pub fn axis_angle(axis: V3, angle: f64) -> M3 {
    let [x, y, z] = axis;
    let (s, c) = (sin(angle), cos(angle));
    let t = 1.0 - c;
    [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
}

/// The rotation matrix of a unit quaternion `(w, x, y, z)`.
pub fn quaternion(q: [f64; 4]) -> M3 {
    let [w, x, y, z] = q;
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// dxtbx's `B` for a cell (a, b, c in Å, angles in degrees): the transpose of the
/// fractionalisation matrix, so `r = U·B·h` has columns `a*, b*, c*` (lower triangular).
pub fn b_matrix(cell: [f64; 6]) -> M3 {
    inverse(&transpose(&orthogonalisation(cell)))
}

/// cctbx's orthogonalisation matrix `O` (columns: a, b, c in Cartesian, a along x, b in
/// the xy plane).
pub fn orthogonalisation(cell: [f64; 6]) -> M3 {
    let [a, b, c, al, be, ga] = cell;
    let (ca, cb, cg) = (cos(deg(al)), cos(deg(be)), cos(deg(ga)));
    let sg = sin(deg(ga));
    let v = a * b * c * (1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg).sqrt();
    [
        [a, b * cg, c * cb],
        [0.0, b * sg, c * (ca - cb * cg) / sg],
        [0.0, 0.0, v / (a * b * sg)],
    ]
}

/// The cell parameters of real-space basis vectors (rows of `A⁻¹`).
pub fn cell_of_a(a_mat: &M3) -> [f64; 6] {
    let r = inverse(a_mat);
    let (a, b, c) = (r[0], r[1], r[2]);
    let ang = |u: V3, v: V3| {
        libm::acos((dot(u, v) / (norm(u) * norm(v))).clamp(-1.0, 1.0)) * (180.0 / PI)
    };
    [norm(a), norm(b), norm(c), ang(b, c), ang(a, c), ang(a, b)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b_matrix_gives_reciprocal_lengths() {
        let cell = [40.0, 50.0, 60.0, 80.0, 95.0, 100.0];
        let b = b_matrix(cell);
        // Lower triangular (the transpose of the upper-triangular fractionalisation).
        assert!(b[0][1].abs() < 1e-15 && b[0][2].abs() < 1e-15 && b[1][2].abs() < 1e-15);
        // Round trip: the cell of B is the cell.
        let back = cell_of_a(&b);
        for (x, y) in back.iter().zip(cell) {
            assert!((x - y).abs() < 1e-9, "{back:?}");
        }
    }

    #[test]
    fn rotations_are_orthonormal() {
        let r = axis_angle(normalize([1.0, -2.0, 0.5]), 1.1);
        let i = mat_mul(&r, &transpose(&r));
        for (a, row) in i.iter().enumerate() {
            for (b, v) in row.iter().enumerate() {
                assert!((v - f64::from(u8::from(a == b))).abs() < 1e-14);
            }
        }
        assert!((det(&r) - 1.0).abs() < 1e-14);
    }
}
