use super::*;
use crate::crystal::Crystal;

fn fixture(scan: bool) -> Model {
    let crystal = Crystal::new([40., 0., 0.], [0., 50., 0.], [0., 0., 60.]);
    let metric = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
        .map(|(i, j)| {
            let mut m = [[0.; 3]; 3];
            m[i][j] = 1e-5;
            m[j][i] = 1e-5;
            m
        })
        .to_vec();
    Model {
        crystal,
        metric,
        panel: crate::refine::tests::geometry().panels.remove(0),
        beam: [0., 0., -1.],
        polarization_normal: IDENTITY[1],
        axis: scan.then_some(IDENTITY[0]),
        fixed: IDENTITY,
        setting: IDENTITY,
        columns: std::array::from_fn(Some),
        varying: Vec::new(),
    }
}

#[test]
fn analytical_derivatives_match_perturbations() {
    for scan in [false, true] {
        let model = fixture(scan);
        let o = Observation {
            model: 0,
            mm: [0., 0., 0.],
            hkl: [3, 5, 1],
            entering: true,
            weights: [1.; 3],
        };
        let mut p = [0.023; SLOTS];
        let mut j = [0.; 3 * SLOTS];
        model.compose(&p).unwrap().predict(&o, &mut j).unwrap();
        for i in 0..SLOTS {
            let h = 1e-5;
            let mut point = |x| {
                p[i] = x;
                model
                    .compose(&p)
                    .unwrap()
                    .predict(&o, &mut [])
                    .unwrap()
                    .value
            };
            let d = scale(sub(point(0.023 + h), point(0.023 - h)), 0.5 / h);
            p[i] = 0.023;
            for k in 0..3 {
                assert!(
                    (j[k * SLOTS + i] - d[k]).abs() < 1e-7 * (1. + d[k].abs()),
                    "scan={scan} {} {k}: {} vs {}",
                    NAMES[i],
                    j[k * SLOTS + i],
                    d[k]
                );
            }
        }
    }
}

#[test]
fn rotation_keeps_branch_and_turn() {
    let m = fixture(true).compose(&[0.; SLOTS]).unwrap();
    for entering in [false, true] {
        let o = Observation {
            model: 0,
            mm: [0., 0., 12.5],
            hkl: [2, 4, 1],
            entering,
            weights: [1.; 3],
        };
        let p = m.predict(&o, &mut []).unwrap();
        assert!((norm(p.s1) - 1.).abs() < 1e-12);
        assert!((p.value[2] - 12.5).abs() <= std::f64::consts::PI);
        assert_eq!(
            dot(p.s1, cross(IDENTITY[0], sub(p.s1, m.beam))) < 0.,
            entering
        );
    }
}

#[test]
fn recover_a_shared_distance_across_blocks() {
    let mut model = fixture(true);
    model.columns.fill(None);
    model.columns[3] = Some(0);
    let truth = model.compose(&[0.4]).unwrap();
    let obs = (0..9000)
        .map(|i| {
            let mut row = Observation {
                model: i % 2,
                mm: [0.; 3],
                hkl: [(i % 7) as i32, 5, 1],
                entering: true,
                weights: [1.; 3],
            };
            row.mm = truth.predict(&row, &mut []).unwrap().value;
            row
        })
        .collect::<Vec<_>>();
    let models = [model.clone(), model];
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| fit(&models, &obs, 1, 30, [0.; 3]).unwrap())
    };
    let fit = run(1);
    assert!((fit.parameters[0] - 0.4).abs() < 1e-8);
    assert_eq!(fit.history, run(4).history);
}

#[test]
fn smoothed_slots_chain_to_samples() {
    // Phi1 and the first metric coordinate are weighted sums of samples 0–2
    // and 3–5. The Jacobian must match perturbing each sample.
    let mut model = fixture(true);
    model.columns.fill(None);
    model.varying = vec![
        (11, vec![(0, 0.2), (1, 0.5), (2, 0.3)]),
        (14, vec![(3, 0.6), (4, 0.4)]),
    ];
    let o = Observation {
        model: 0,
        mm: [0.; 3],
        hkl: [3, 5, 1],
        entering: true,
        weights: [1.; 3],
    };
    let n = 6;
    let mut p = [0.7, -0.4, 0.9, 1.3, -2.1, 0.];
    let mut j = vec![0.; 3 * n];
    model.compose(&p).unwrap().predict(&o, &mut j).unwrap();
    for i in 0..5 {
        let h = 1e-5;
        let x = p[i];
        let mut point = |v| {
            p[i] = v;
            model
                .compose(&p)
                .unwrap()
                .predict(&o, &mut [])
                .unwrap()
                .value
        };
        let d = scale(sub(point(x + h), point(x - h)), 0.5 / h);
        p[i] = x;
        for k in 0..3 {
            assert!(
                (j[k * n + i] - d[k]).abs() < 1e-7 * (1. + d[k].abs()),
                "sample {i} axis {k}: {} vs {}",
                j[k * n + i],
                d[k]
            );
        }
    }
    assert!(j.iter().skip(5).step_by(n).all(|&v| v == 0.));
}
