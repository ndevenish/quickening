//! Rotation symmetry in a primitive minimum cell. Matrices act on column HKLs
//! and on the rows of a real-space basis, so A' = A C^-1.
use crate::crystal::Crystal;
use crate::linalg::*;
use std::sync::OnceLock;

pub type Index = [i32; 3];
pub type Operator = [i32; 9];
pub const ONE: Operator = [1, 0, 0, 0, 1, 0, 0, 0, 1];
pub fn matrix(m: Operator) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| m[i * 3 + j] as f64))
}
pub fn apply(m: Operator, h: Index) -> Index {
    std::array::from_fn(|i| m[3 * i] * h[0] + m[3 * i + 1] * h[1] + m[3 * i + 2] * h[2])
}
pub fn compose(a: Operator, b: Operator) -> Operator {
    std::array::from_fn(|i| (0..3).map(|k| a[i / 3 * 3 + k] * b[k * 3 + i % 3]).sum())
}
pub fn cell([a, b, c]: M3) -> [f64; 6] {
    Crystal::new(a, b, c).unit_cell()
}

/// Gruber minimum reduction, including the body diagonal test.
pub fn minimum(basis: M3) -> Result<Operator, String> {
    if !det(&basis).is_finite() || det(&basis) <= 1e-9 {
        return Err("invalid crystal basis".into());
    }
    let mut cb = IDENTITY;
    for _ in 0..100 {
        let mut v = mat_mul(&cb, &basis);
        if norm_sq(v[1]) < norm_sq(v[0]) {
            cb.swap(0, 1);
            cb = cb.map(|r| scale(r, -1.));
            continue;
        }
        if norm_sq(v[2]) < norm_sq(v[1]) {
            cb.swap(1, 2);
            cb = cb.map(|r| scale(r, -1.));
            continue;
        }
        let dots = [dot(v[1], v[2]), dot(v[0], v[2]), dot(v[0], v[1])];
        let positive = dots.iter().product::<f64>() > 0.;
        let mut signs = dots.map(|d| {
            if (positive && d < 0.) || (!positive && d > 0.) {
                -1.
            } else {
                1.
            }
        });
        if signs.iter().product::<f64>() < 0. {
            signs[dots
                .iter()
                .position(|&d| d == 0.)
                .ok_or("degenerate metric")?] = -1.;
        }
        for i in 0..3 {
            cb[i] = scale(cb[i], signs[i]);
            v[i] = scale(v[i], signs[i]);
        }
        let mut changed = false;
        for (i, j) in [(2, 1), (2, 0), (1, 0)] {
            let x = dot(v[i], v[j]) / norm_sq(v[j]);
            if x.abs() > 0.5 + 1e-12 {
                cb[i] = sub(cb[i], scale(cb[j], x.round()));
                changed = true;
                break;
            }
        }
        if changed {
            continue;
        }
        let ab = add(v[0], v[1]);
        let x = dot(v[2], ab) / norm_sq(ab);
        if x < -0.5 - 1e-12 {
            cb[2] = sub(cb[2], scale(add(cb[0], cb[1]), x.round()));
            continue;
        }
        if cb.iter().flatten().any(|x| x.abs() > 1000.) {
            return Err("ill-conditioned crystal basis".into());
        }
        return Ok(std::array::from_fn(|i| cb[i / 3][i % 3] as i32));
    }
    Err("minimum cell reduction failed".into())
}

#[derive(Clone, Debug)]
pub struct Setting {
    pub ops: Vec<Operator>,
    pub hall: String,
    pub cb: Operator,
    pub delta: f64,
}

type Entry = (Vec<Operator>, String, Operator);
/// Test two-fold axes using the angle between the direct axis and
/// reciprocal plane normal (Le Page). For other rotations bound the strain.
fn delta(op: Operator, basis: &M3, recip: &M3) -> f64 {
    if op == ONE {
        return 0.;
    }
    let r = matrix(op);
    if compose(op, op) == ONE {
        let mut p = r;
        for (i, row) in p.iter_mut().enumerate() {
            row[i] += 1.;
        }
        let axis = |m: M3| m.into_iter().find(|&v| norm_sq(v) > 0.).unwrap();
        let u = mat_vec(&transpose(basis), axis(p));
        let h = mat_vec(recip, axis(transpose(&p)));
        return (dot(u, h).abs() / (norm(u) * norm(h)))
            .min(1.)
            .acos()
            .to_degrees();
    }
    let q = mat_mul(recip, &mat_mul(&r, basis));
    let g = mat_mul(&transpose(&q), &q);
    (0..3)
        .flat_map(|i| (0..3).map(move |j| (g[i][j] - IDENTITY[i][j]).abs()))
        .fold(0., f64::max)
        .to_degrees()
        / 2.
}

fn preference(hall: &str, cb: Operator, basis: &M3) -> f64 {
    let [a, b, c, _, beta, _] = cell(mat_mul(&matrix(cb), basis));
    if hall == "P 1" {
        return if cb == ONE { 0. } else { 1. };
    }
    if hall.contains("2y") {
        return if beta < 89.999999 { 10000. } else { 0. }
            + (beta - 90.).abs()
            + if a > c { 100. } else { 0. };
    }
    if hall.ends_with("2 2") {
        return (a > b) as u8 as f64 + (!hall.starts_with('C') && b > c) as u8 as f64;
    }
    0.
}

pub fn candidates(basis: M3) -> Result<Vec<Setting>, String> {
    static SETTINGS: OnceLock<Vec<Entry>> = OnceLock::new();
    let settings = SETTINGS.get_or_init(|| {
        serde_json::from_str(include_str!("data/symmetry_settings.json"))
            .expect("generated symmetry settings")
    });
    let red = minimum(basis)?;
    let v = mat_mul(&matrix(red), &basis);
    let a = inverse(&v).ok_or("singular minimum cell")?;
    let mut result: Vec<Setting> = vec![];
    for (ops, hall, cb) in settings {
        let delta = ops.iter().map(|&op| delta(op, &v, &a)).fold(0., f64::max);
        if delta > 2. {
            continue;
        }
        let mut full = if hall == "P 1" {
            red
        } else {
            compose(*cb, red)
        };
        if hall == "P 2 2"
            && cell(basis)[..3].is_sorted()
            && full.iter().enumerate().all(|(i, x)| x.abs() == ONE[i])
        {
            full = ONE;
        }
        if let Some(old) = result.last_mut().filter(|s| s.ops == *ops) {
            if preference(hall, full, &basis) >= preference(&old.hall, old.cb, &basis) {
                continue;
            }
            result.pop();
        }
        result.push(Setting {
            ops: ops.clone(),
            hall: hall.clone(),
            cb: full,
            delta,
        });
    }
    result.sort_by(|a, b| {
        b.ops
            .len()
            .cmp(&a.ops.len())
            .then(a.delta.total_cmp(&b.delta))
    });
    let top = result.first().ok_or("no metric subgroup")?.ops.clone();
    result.retain(|s| s.ops.iter().all(|op| top.contains(op)));
    Ok(result)
}

/// Average the direct metric under the selected point group and retain U.
pub fn constrain(basis: M3, setting: &Setting) -> Result<M3, String> {
    let red = minimum(basis)?;
    let v = mat_mul(&matrix(red), &basis);
    let best = mat_mul(
        &matrix(setting.cb),
        &inverse(&matrix(red)).ok_or("invalid reduction")?,
    );
    let mut g = [[0.; 3]; 3];
    for &op in &setting.ops {
        let b = mat_mul(&best, &mat_mul(&matrix(op), &v));
        for i in 0..3 {
            for j in 0..3 {
                g[i][j] += dot(b[i], b[j]) / setting.ops.len() as f64;
            }
        }
    }
    let mut l = [[0.; 3]; 3];
    for i in 0..3 {
        for j in 0..=i {
            let x = g[i][j] - dot(l[i], l[j]);
            l[i][j] = if i == j { x.sqrt() } else { x / l[j][j] };
        }
    }
    let [a, b, c] = mat_mul(&matrix(setting.cb), &basis);
    Ok(mat_mul(&l, &transpose(&Crystal::new(a, b, c).u_matrix())))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reduction_preserves_handedness_and_scattering() {
        let b = [[40., 0., 0.], [23., 30., 0.], [-80., 13., 50.]];
        let m = matrix(minimum(b).unwrap());
        assert_eq!(det(&m), 1.);
        let h = [2., -5., 3.];
        let q = mat_vec(&inverse(&b).unwrap(), h);
        let other = mat_vec(&inverse(&mat_mul(&m, &b)).unwrap(), mat_vec(&m, h));
        assert!(norm(sub(q, other)) < 1e-14);
        assert!(minimum([[0.; 3]; 3]).is_err());
    }
    #[test]
    fn orthorhombic_subgroups() {
        let b = [[40., 0., 0.], [0.01, 50., 0.], [0.02, -0.01, 63.]];
        let list = candidates(b).unwrap();
        assert_eq!(list[0].hall, "P 2 2");
        assert_eq!(list[0].cb, ONE);
        assert_eq!(list.iter().filter(|s| s.hall == "P 2y").count(), 3);
        assert_eq!(list.last().unwrap().hall, "P 1");
        let c = cell(constrain(b, &list[0]).unwrap());
        assert!(c[3..].iter().all(|a| (a - 90.).abs() < 1e-9));
    }
    #[test]
    fn generated_settings_are_right_handed() {
        let settings: Vec<Entry> =
            serde_json::from_str(include_str!("data/symmetry_settings.json")).unwrap();
        for (ops, _, cb) in settings {
            assert!(det(&matrix(cb)) > 0.);
            assert!(ops.contains(&ONE));
            for &op in &ops {
                assert_eq!(det(&matrix(op)), 1.);
            }
        }
    }
}
