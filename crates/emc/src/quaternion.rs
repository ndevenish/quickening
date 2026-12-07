//! Unit quaternions `[w, x, y, z]` as rotations.
//!
//! `matrix(q)` is the active rotation of `q` (Hamilton convention): `R(q)·v` rotates
//! `v` by `2 acos(w)` about `(x, y, z)`, and `R(p·q) = R(p)·R(q)`. In `quicken-emc`
//! an orientation maps lab-frame vectors into the crystal's Cartesian frame:
//! `q_crystal = R·q_lab`.

pub type Quat = [f64; 4];
pub type M3 = [[f64; 3]; 3];

pub const IDENTITY: Quat = [1.0, 0.0, 0.0, 0.0];

/// The Hamilton product `a·b`.
pub fn mul(a: Quat, b: Quat) -> Quat {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

pub fn conj(q: Quat) -> Quat {
    [q[0], -q[1], -q[2], -q[3]]
}

pub fn dot(a: Quat, b: Quat) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

pub fn norm(q: Quat) -> f64 {
    dot(q, q).sqrt()
}

pub fn normalize(q: Quat) -> Quat {
    let n = norm(q);
    q.map(|v| v / n)
}

pub fn neg(q: Quat) -> Quat {
    q.map(|v| -v)
}

/// The rotation angle (radians, in [0, π]) between the rotations `a` and `b`.
pub fn angle(a: Quat, b: Quat) -> f64 {
    2.0 * dot(a, b).abs().min(1.0).acos()
}

/// `q` or `−q`, whichever has its first component of magnitude > `1e-12` positive:
/// one representative of the rotation.
pub fn canonical(q: Quat) -> Quat {
    for &c in &q {
        if c > 1e-12 {
            return q;
        }
        if c < -1e-12 {
            return neg(q);
        }
    }
    q
}

/// The rotation matrix of a unit quaternion.
pub fn matrix(q: Quat) -> M3 {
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

/// The unit quaternion of a rotation matrix (Shepperd's method), canonical sign.
pub fn from_matrix(m: &M3) -> Quat {
    let tr = m[0][0] + m[1][1] + m[2][2];
    let q = if tr > m[0][0].max(m[1][1]).max(m[2][2]) {
        let s = 2.0 * (1.0 + tr).sqrt();
        [
            s / 4.0,
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
        ]
    } else if m[0][0] >= m[1][1] && m[0][0] >= m[2][2] {
        let s = 2.0 * (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt();
        [
            (m[2][1] - m[1][2]) / s,
            s / 4.0,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
        ]
    } else if m[1][1] >= m[2][2] {
        let s = 2.0 * (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt();
        [
            (m[0][2] - m[2][0]) / s,
            (m[0][1] + m[1][0]) / s,
            s / 4.0,
            (m[1][2] + m[2][1]) / s,
        ]
    } else {
        let s = 2.0 * (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt();
        [
            (m[1][0] - m[0][1]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            s / 4.0,
        ]
    };
    canonical(normalize(q))
}

/// The rotation by `theta` (radians) about the unit vector `axis`.
pub fn from_axis_angle(axis: [f64; 3], theta: f64) -> Quat {
    let (s, c) = (theta / 2.0).sin_cos();
    [c, s * axis[0], s * axis[1], s * axis[2]]
}

/// `(axis, angle)` with the angle in [0, π]; the axis is arbitrary for the identity.
pub fn axis_angle(q: Quat) -> ([f64; 3], f64) {
    let q = if q[0] < 0.0 { neg(q) } else { q };
    let s = (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if s < 1e-15 {
        return ([0.0, 0.0, 1.0], 0.0);
    }
    ([q[1] / s, q[2] / s, q[3] / s], 2.0 * s.atan2(q[0]))
}

pub fn mat_mul(a: &M3, b: &M3) -> M3 {
    let mut m = [[0.0; 3]; 3];
    for (i, row) in m.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    m
}

pub fn mat_vec(m: &M3, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

pub fn transpose(m: &M3) -> M3 {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

pub fn inverse(m: &M3) -> Option<M3> {
    let c = |i: usize, j: usize| {
        let (i1, i2, j1, j2) = ((i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3);
        m[i1][j1] * m[i2][j2] - m[i1][j2] * m[i2][j1]
    };
    let det: f64 = (0..3).map(|j| m[0][j] * c(0, j)).sum();
    if det.abs() < 1e-300 {
        return None;
    }
    let mut inv = [[0.0; 3]; 3];
    for (i, row) in inv.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = c(j, i) / det;
        }
    }
    Some(inv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn matrix_round_trip_and_product() {
        let mut rng = Rng::new(1);
        for _ in 0..1000 {
            let (a, b) = (rng.quaternion(), rng.quaternion());
            let back = from_matrix(&matrix(a));
            assert!(angle(a, back) < 1e-7);
            let ab = matrix(mul(a, b));
            let prod = mat_mul(&matrix(a), &matrix(b));
            for i in 0..3 {
                for j in 0..3 {
                    assert!((ab[i][j] - prod[i][j]).abs() < 1e-12);
                }
            }
        }
        // A quarter turn about z takes x to y.
        let q = from_axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2);
        let v = mat_vec(&matrix(q), [1.0, 0.0, 0.0]);
        assert!((v[1] - 1.0).abs() < 1e-15 && v[0].abs() < 1e-15);
        let (axis, theta) = axis_angle(q);
        assert!(
            (theta - std::f64::consts::FRAC_PI_2).abs() < 1e-15 && (axis[2] - 1.0).abs() < 1e-15
        );
    }
}
