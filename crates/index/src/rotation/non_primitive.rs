//! Non-primitive basis correction (DIALS `non_primitive_basis.correct`, rstbx
//! `indexing_api.tools`, Sauter et al. 2004 §2.5): when nearly all indexed
//! reflections satisfy `v·h ≡ 0 (mod m)`, the basis is a supercell; reindex with
//! the matching transformation and Niggli-reduce.

use crate::crystal::Crystal;
use crate::linalg::{M3, inverse, mat_mul, transpose};
use std::sync::OnceLock;

type I3 = [i32; 3];

/// One presence test: `vec · h ≡ 0 (mod modulus)`, and its correction `trans`.
#[derive(Debug, Clone, Copy)]
pub struct Test {
    pub modulus: i32,
    pub vec: I3,
    pub trans: [I3; 3],
}

fn collinear(x: I3, y: I3) -> bool {
    x[0] * y[1] - x[1] * y[0] == 0
        && x[1] * y[2] - x[2] * y[1] == 0
        && x[2] * y[0] - x[0] * y[2] == 0
}

fn idet(m: &[I3; 3]) -> i32 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn coplanar(x: I3, y: I3, z: I3) -> bool {
    idet(&[x, y, z]) == 0
}

fn dot(a: I3, b: I3) -> i32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The reindexing transformations in rstbx's order.
pub fn tests() -> &'static [Test] {
    static TESTS: OnceLock<Vec<Test>> = OnceLock::new();
    TESTS.get_or_init(|| {
        let modularities = [2, 3, 5];
        let range: Vec<i32> = (-5..=5).rev().collect();
        let mut spiral = Vec::new();
        for &a in &range {
            for &b in &range {
                for &c in &range {
                    spiral.push([a, b, c]);
                }
            }
        }
        spiral.sort_by_key(|v| (dot(*v, *v), -(v[0] + v[1] + v[2])));
        spiral.retain(|v| *v != [0, 0, 0]);
        let mut reps: Vec<I3> = Vec::new();
        for &v in &spiral {
            if dot(v, v) > 6 {
                break;
            }
            if reps.iter().any(|r| collinear(v, *r)) {
                continue;
            }
            reps.push(v);
        }
        let mut out = Vec::new();
        for &vec in &reps {
            for m in modularities {
                let mut points = spiral
                    .iter()
                    .copied()
                    .filter(|p| dot(vec, *p).rem_euclid(m) == 0);
                let first = points.next().unwrap();
                let second = points.find(|p| !collinear(first, *p)).unwrap();
                let third = points.find(|p| !coplanar(first, second, *p)).unwrap();
                let mut trans = [first, second, third];
                if idet(&trans) < 0 {
                    trans = [second, first, third];
                }
                assert_eq!(idet(&trans), m);
                out.push(Test {
                    modulus: m,
                    vec,
                    trans,
                });
            }
        }
        out
    })
}

/// The first transformation whose presence condition holds for more than
/// `threshold` of `hkls` (rstbx `cpp_absence_test`, remainder 0).
pub fn detect(hkls: &[I3], threshold: f64) -> Option<&'static Test> {
    if hkls.is_empty() {
        return None;
    }
    let len = hkls.len();
    let passes = |n: usize| n as f64 / len as f64 > threshold;
    // The fewest divisible indices that pass, if any count does.
    let need = (0..=len).rev().take_while(|&n| passes(n)).last()?;
    tests().iter().find(|t| {
        // Moduli are small constants; matching them lets each `%` compile
        // to multiplications. Stop once too many indices fail to pass.
        let divisible = |d: i32| match t.modulus {
            2 => d % 2 == 0,
            3 => d % 3 == 0,
            5 => d % 5 == 0,
            m => d % m == 0,
        };
        let mut misses = 0;
        for h in hkls {
            if !divisible(dot(t.vec, *h)) {
                misses += 1;
                if len - misses < need {
                    return false;
                }
            }
        }
        true
    })
}

/// rstbx `unit_cell_too_small` (cutoff 25 Å³).
pub fn too_small(c: &Crystal) -> bool {
    let p = c.unit_cell();
    let v = c.volume();
    p[0] * p[1] * p[2] / 25. > v || v < 25.
}

/// Apply a correction: `direct' = (T⁻¹)ᵀ · direct`, then Niggli reduction.
/// `None` where DIALS gives up on the candidate (too small or no reduction).
pub fn apply(c: &Crystal, t: &Test) -> Option<Crystal> {
    let m: M3 = std::array::from_fn(|i| std::array::from_fn(|j| f64::from(t.trans[i][j])));
    let mt = transpose(&inverse(&m)?);
    let [a, b, cc] = mat_mul(&mt, &c.a_inv());
    let corrected = Crystal::new(a, b, cc);
    if too_small(&corrected) {
        return None;
    }
    corrected.niggli_reduced()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transformations_have_the_rstbx_shape() {
        let t = tests();
        // Representatives with |v|² ≤ 6, each with modularities 2, 3, 5.
        assert_eq!(t.len() % 3, 0);
        assert_eq!(t[0].vec, [1, 0, 0]);
        assert_eq!(t[0].trans, [[0, 1, 0], [0, 0, 1], [2, 0, 0]]);
        for x in t {
            assert_eq!(idet(&x.trans), x.modulus);
        }
    }

    #[test]
    fn doubled_axis_is_halved() {
        // Indices from a cell doubled along a: only even h.
        let hkls: Vec<I3> = (1..40).map(|i| [2 * (i % 7), i % 5, i % 3 + 1]).collect();
        let t = detect(&hkls, 0.9).unwrap();
        let c = Crystal::new([80., 0., 0.], [0., 50., 0.], [0., 0., 60.]);
        let fixed = apply(&c, t).unwrap();
        assert!((fixed.volume() - c.volume() / 2.).abs() < 1e-6);
    }
}
