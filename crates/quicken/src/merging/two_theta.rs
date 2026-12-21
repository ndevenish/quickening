//! Final cell from observed scattering angles on a rotation sweep.
use super::cell::Cell;
use quicken_index::{
    linalg::{M3, V3, angle, cross, det, dot, inverse, mat_vec},
    static_fit::metric_basis,
    symmetry::SpaceGroup,
};
use quicken_integrate::refiner::solve_spd;
use quicken_reflection::{
    refl::TableReader,
    table::{Column, flags},
};
use std::path::Path;

#[derive(Debug, serde::Serialize)]
pub struct Fit {
    pub space_group: String,
    pub initial_cell: [f64; 6],
    pub initial_volume: f64,
    pub rmsd_history_rad: Vec<f64>,
    pub cell: [f64; 6],
    pub cell_sd: [f64; 6],
    pub volume: f64,
    pub volume_sd: f64,
    pub reflections: usize,
    pub rmsd_rad: f64,
}

struct Observation {
    h: V3,
    observed: f64,
}

/// Read only the required columns, in blocks to bound peak memory.
pub fn refine(
    expt_path: &Path,
    refl_path: &Path,
    filter_integrated: bool,
    partiality_threshold: f64,
) -> Result<Fit, String> {
    let list = dx2rs::serialize::read(expt_path).map_err(|e| e.to_string())?;
    let [expt] = list.experiments.as_slice() else {
        return Err("two-theta refinement expects one sweep".into());
    };
    let beam = list
        .beams
        .get(expt.beam.ok_or("missing beam")?)
        .ok_or("invalid beam")?;
    let detector = list
        .detectors
        .get(expt.detector.ok_or("missing detector")?)
        .ok_or("invalid detector")?;
    let [panel] = detector.panels.as_slice() else {
        return Err("expected a single detector panel".into());
    };
    let gonio = expt
        .goniometer
        .and_then(|i| list.goniometers.get(i))
        .ok_or("missing goniometer")?;
    let axis = dx2rs::geometry::mat_vec(gonio.setting_rotation, gonio.rotation_axis);
    let scan = expt
        .scan
        .and_then(|i| list.scans.get(i))
        .ok_or("missing scan")?;
    let phi_start = scan
        .oscillation()
        .and_then(|a| a.first())
        .ok_or("missing oscillation")?
        .to_radians();
    let width = (scan.oscillation_width() * scan.num_images() as f64).to_radians();
    let names = [
        "inverse_scale_factor",
        "s1",
        "flags",
        "partiality",
        "miller_index",
        "xyzobs.mm.value",
    ];
    let reader =
        TableReader::open(refl_path, |name| names.contains(&name)).map_err(|e| e.to_string())?;
    let scaled = reader.has("inverse_scale_factor");
    let mut observations = Vec::new();
    let s0 = beam.s0();
    let block = reader.aligned_rows(65536);
    for start in (0..reader.nrows()).step_by(block) {
        let read = |name| {
            reader
                .read(name, start..(start + block).min(reader.nrows()))
                .map_err(|e| e.to_string())
        };
        let (
            Column::Vec3Double(s1),
            Column::SizeT(flags),
            Column::Double(partiality),
            Column::MillerIndex(indices),
            Column::Vec3Double(xyz),
        ) = (
            read("s1")?,
            read("flags")?,
            if scaled {
                read("partiality")?
            } else {
                Column::Double(Vec::new())
            },
            read("miller_index")?,
            read("xyzobs.mm.value")?,
        )
        else {
            return Err("unexpected reflection column types".into());
        };
        // DIALS get_flags(integrated) requires both integration methods.
        let mut required = if filter_integrated {
            flags::INTEGRATED_SUM | flags::INTEGRATED_PRF | flags::STRONG
        } else {
            0
        };
        if scaled {
            required |= flags::SCALED;
        }
        for (i, f) in flags.into_iter().enumerate() {
            if f & required != required
                || f & (quicken_integrate::integrator::more_flags::OVERLOADED
                    | flags::NOT_SUITABLE_FOR_REFINEMENT)
                    != 0
                || (scaled && partiality[i] < partiality_threshold)
                || indices[i] == [0; 3]
            {
                continue;
            }
            let [x, y, phi] = xyz[i];
            // DIALS ReflectionManager excludes spots near the spindle-beam plane.
            if dot(cross(s1[i], s0), axis).abs() <= 0.02
                || (phi - phi_start).rem_euclid(std::f64::consts::TAU) > width
            {
                continue;
            }

            observations.push(Observation {
                h: indices[i].map(f64::from),
                observed: angle(s0, panel.mm_to_lab([x, y])),
            });
        }
    }
    let summary = super::crystals::read(expt_path)?;
    fit(
        summary.cells[0],
        &summary.space_group_hall,
        beam.wavelength,
        &observations,
    )
}

fn shifted(mut g: M3, basis: &[M3], step: &[f64]) -> M3 {
    for (m, s) in basis.iter().zip(step) {
        for (v, d) in g.as_flattened_mut().iter_mut().zip(m.as_flattened()) {
            *v += s * d;
        }
    }
    g
}

// Direct cell and volume from the reciprocal metric.
fn parameters(g: M3) -> Result<[f64; 7], String> {
    let t = inverse(&g).ok_or("singular reciprocal metric")?;
    let [a, b, c] = [0, 1, 2].map(|i| t[i][i].sqrt());
    let p = [
        a,
        b,
        c,
        (t[1][2] / (b * c)).acos().to_degrees(),
        (t[0][2] / (a * c)).acos().to_degrees(),
        (t[0][1] / (a * b)).acos().to_degrees(),
        det(&t).sqrt(),
    ];
    if p.iter().any(|v| !v.is_finite()) {
        return Err("invalid refined metric".into());
    }
    Ok(p)
}

fn fit(initial: [f64; 6], hall: &str, wavelength: f64, obs: &[Observation]) -> Result<Fit, String> {
    let group = SpaceGroup::from_name(&format!("hall:{hall}"))?;
    let [a, b, c, d, e, f] = Cell::new(initial)?.symmetrized(&group)?.reciprocal_metric;
    let mut g = [[a, d, e], [d, b, f], [e, f, c]];
    let start = parameters(g)?;
    let mut history = Vec::new();
    let basis = metric_basis(hall)?;
    let n = basis.len();
    if obs.len() <= n {
        return Err(format!("too few two-theta observations ({})", obs.len()));
    }
    // Gauss-Newton starting at the already refined, symmetry-compatible cell.
    // q = h'G*h, 2theta = 2 asin(lambda sqrt(q)/2). Equal angular weights.
    for _ in 0..20 {
        let mut normal = vec![vec![0.; n]; n];
        let mut rhs = vec![0.; n];
        let mut ss = 0.;
        for &Observation { h, observed } in obs {
            let q = dot(h, mat_vec(&g, h));
            let sin = wavelength * q.sqrt() / 2.;
            let residual = observed - 2. * sin.asin();
            let slope = sin / (q * (1. - sin * sin).sqrt());
            let mut jac = [0.; 6];
            for (j, m) in basis.iter().enumerate() {
                jac[j] = slope * dot(h, mat_vec(m, h));
            }
            ss += residual * residual;
            for i in 0..n {
                rhs[i] += jac[i] * residual;
                for j in 0..=i {
                    normal[i][j] += jac[i] * jac[j];
                }
            }
        }
        if !ss.is_finite() {
            return Err("invalid scattering angle".into());
        }
        history.push((ss / obs.len() as f64).sqrt());
        let solve = |v: &[f64]| solve_spd(&normal, v).ok_or("singular two-theta normal matrix");
        let step = solve(&rhs)?;
        if step.iter().all(|v| v.abs() < 1e-9) {
            let p = parameters(g)?;
            // Propagate residual-scaled inverse normal matrix through G* -> cell.
            let variance = ss / (obs.len() - n) as f64;
            let mut sd = [0.; 7];
            for (k, uncertainty) in sd.iter_mut().enumerate() {
                let mut grad = Vec::new();
                for m in &basis {
                    let b = std::slice::from_ref(m);
                    let plus = parameters(shifted(g, b, &[1e-5]))?;
                    let minus = parameters(shifted(g, b, &[-1e-5]))?;
                    grad.push((plus[k] - minus[k]) / 2e-5);
                }
                let v = solve(&grad)?;
                *uncertainty =
                    (variance * grad.iter().zip(v).map(|(a, b)| a * b).sum::<f64>()).sqrt();
            }
            return Ok(Fit {
                space_group: group
                    .ccp4_symmetry()
                    .map_or_else(|| hall.to_string(), |c| c.hm),
                initial_cell: std::array::from_fn(|i| start[i]),
                initial_volume: start[6],
                rmsd_history_rad: history,
                cell: std::array::from_fn(|i| p[i]),
                cell_sd: std::array::from_fn(|i| sd[i]),
                volume: p[6],
                volume_sd: sd[6],
                reflections: obs.len(),
                rmsd_rad: (ss / obs.len() as f64).sqrt(),
            });
        }
        g = shifted(g, &basis, &step);
    }
    Err("two-theta refinement did not converge".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recover_cells() {
        for (hall, target) in [
            ("P 1", [57., 70., 95., 85., 101., 98.]),
            ("P 2yb", [57., 70., 95., 90., 101., 90.]),
            ("P 6", [57., 57., 95., 90., 90., 120.]),
            ("P 4 2 3", [57., 57., 57., 90., 90., 90.]),
        ] {
            let cell = Cell::new(target).unwrap();
            let mut obs = Vec::new();
            for h in 1..=5 {
                for k in -4..=4 {
                    for l in 1..=6 {
                        let index = [h, k, l];
                        let theta = 2. * (0.5 / cell.d(index)).asin();
                        for noise in [-1e-5, 1e-5] {
                            obs.push(Observation {
                                h: index.map(f64::from),
                                observed: theta + noise,
                            });
                        }
                    }
                }
            }
            let mut initial = target;
            initial[0] += 0.2;
            initial[2] -= 0.1;
            initial[4] += 0.1;
            let result = fit(initial, hall, 1., &obs).unwrap();
            for (a, b) in result.cell.into_iter().zip(target) {
                assert!((a - b).abs() < 1e-7, "{result:?}")
            }
            assert!(result.volume_sd > 0. && result.cell_sd[0] > 0.);
            if hall == "P 4 2 3" {
                // All three lengths share one parameter, V = a^3.
                let expected = 3. * result.cell[0].powi(2) * result.cell_sd[0];
                assert!((result.volume_sd / expected - 1.).abs() < 1e-7);
            }
            assert!((result.rmsd_rad - 1e-5).abs() < 1e-12);
        }
    }

    #[test]
    fn reject_underdetermined_cell() {
        let obs: Vec<_> = (1..10)
            .map(|h| Observation {
                h: [h as f64, 0., 0.],
                observed: 0.1,
            })
            .collect();
        assert!(fit([50., 60., 70., 90., 90., 90.], "P 1", 1., &obs).is_err());
    }

    #[test]
    #[ignore = "requires packet 2 scaled outputs and DIALS reference experiments"]
    fn compare_dials() {
        let root = std::path::PathBuf::from(std::env::var_os("TWO_THETA_DATA").unwrap());
        for (name, count) in [("8BXT", 168638), ("9XYK", 42329), ("9S04", 759674)] {
            let dir = root.join(name);
            let result = refine(
                &dir.join("scaled.expt"),
                &dir.join("scaled.refl"),
                true,
                0.4,
            )
            .unwrap();
            assert_eq!(result.reflections, count, "{name}");
            let reference = crate::merging::crystals::read(&dir.join("refined_cell.expt")).unwrap();
            for (a, b) in result.cell.into_iter().zip(reference.cells[0]) {
                assert!((a - b).abs() < 2e-6, "{a} vs {b}");
            }
        }
    }
}
