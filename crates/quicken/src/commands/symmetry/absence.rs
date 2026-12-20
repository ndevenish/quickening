//! Direct tests of axial reflections in the selected conventional setting.
use super::*;
use std::collections::BTreeMap;

fn direct(present: &[f64], absent: &mut [f64]) -> f64 {
    if present.is_empty() || absent.is_empty() {
        return 0.;
    }
    let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
    let cdf = |x: f64| 0.5 * (1. + libm::erf(x / std::f64::consts::SQRT_2));
    let (p, a) = (mean(present), mean(absent));
    let cutoff = 1.6448536269514722;
    if a > cutoff {
        if p <= 20. * a {
            return (1. - cdf(a)) * cdf(p);
        }
        absent.sort_by(f64::total_cmp);
        if absent.len() > 1 && mean(&absent[..absent.len() - 1]) > cutoff {
            return (1. - cdf(a)) * cdf(p);
        }
    }
    if p > cutoff { cdf(p) } else { 0. }
}

type Rule = (Vec<(Vec<usize>, i32)>, Vec<(String, Vec<Option<bool>>)>);
pub(super) fn choose(
    hall: &str,
    points: &[Vec<Point>],
    cb: Operator,
    d_min: f64,
    report: &mut Value,
) -> Result<String, String> {
    let rules: BTreeMap<String, Rule> =
        serde_json::from_str(include_str!("absences.json")).map_err(|e| e.to_string())?;
    let Some((axes, groups)) = rules.get(hall) else {
        if matches!(hall, "I 2 2" | "I 2 2 3") {
            tracing::warn!(
                "Systematic absences cannot distinguish the screw-axis alternative for {hall}"
            );
        }
        return Ok(hall.into());
    };
    let mut rows = BTreeMap::<(usize, i32), (f64, f64)>::new();
    for p in points.iter().flatten().filter(|p| p.d >= d_min) {
        let h = apply(cb, p.h);
        if h.iter().filter(|&&v| v != 0).count() != 1 {
            continue;
        }
        let axis = h.iter().position(|&x| x != 0).unwrap();
        let e = rows.entry((axis, h[axis].abs())).or_default();
        e.0 += p.i / p.var;
        e.1 += 1. / p.var;
    }
    let mut scores = vec![];
    let mut summary = vec![];
    for (indices, repeat) in axes {
        let (mut yes, mut no) = (vec![], vec![]);
        for (&(axis, n), &(sum, weight)) in &rows {
            if indices.contains(&axis) {
                let target = if n % repeat == 0 { &mut yes } else { &mut no };
                target.push(sum / weight.sqrt());
            }
        }
        let score = direct(&yes, &mut no);
        scores.push(score);
        summary.push(json!({"axes":indices,"repeat":repeat,"present":yes.len(),"absent":no.len(),"score":score}));
    }
    report["screw_axes"] = json!(summary);
    let mut best = (hall, -1.);
    let mut results = vec![];
    for (group, tests) in groups {
        let score = tests
            .iter()
            .zip(&scores)
            .map(|(test, &p)| match test {
                Some(true) => p,
                Some(false) => 1. - p,
                None => 1.,
            })
            .product::<f64>();
        if score > best.1 {
            best = (group, score);
        }
        results.push(json!({"hall":group,"score":score}));
    }
    report["space_groups"] = json!(results);
    Ok(best.0.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn evidence_and_missing_axes() {
        assert!(direct(&[18., 23.], &mut [0.2, -0.1]) > 0.99);
        assert!(direct(&[18., 23.], &mut [13., 17.]) < 0.01);
        assert_eq!(direct(&[18., 23.], &mut []), 0.);
    }
    #[test]
    fn distinguish_hexagonal_screws() {
        for (repeat, expected) in [(1, "P 6"), (2, "P 6c"), (3, "P 62"), (6, "P 61")] {
            let rows = (1..=36)
                .map(|n| Point {
                    h: [0, 0, n],
                    i: if n % repeat == 0 { 30. } else { 0. },
                    var: 1.,
                    d: 2.,
                })
                .collect();
            assert_eq!(
                choose("P 6", &[rows], ONE, 1., &mut json!({})).unwrap(),
                expected
            );
        }
    }
}
