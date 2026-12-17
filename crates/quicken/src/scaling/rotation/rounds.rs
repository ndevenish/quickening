//! Population passes between rotation refinements.
use super::input::Sweep;
use crate::scaling::{
    Observation, Prepared, error_model, groups::Groups, outlier, pipeline::Layout,
};
use quicken_reflection::flags;
use rayon::prelude::*;

fn reject_group(members: &[u32], obs: impl Fn(usize) -> (f64, f64, f64)) -> Vec<usize> {
    let mut accepted: Vec<_> = members
        .iter()
        .map(|&m| {
            let (i, g, w) = obs(m as usize);
            (m as usize, i, g, w)
        })
        .collect();
    let mut weights: Vec<_> = accepted.iter().map(|r| r.3).collect();
    weights.sort_unstable_by(f64::total_cmp);
    let n = weights.len();
    let cap = 5. * (weights[n / 2] + weights[(n - 1) / 2]);
    for r in &mut accepted {
        r.3 = r.3.min(cap);
    }
    let mut rejected = vec![];
    while accepted.len() > 2 {
        let mut num = 0.;
        let mut den = 0.;
        for &(_, i, g, w) in &accepted {
            num += w * g * i;
            den += w * g * g;
        }
        let mut largest = 6.;
        let mut worst = None;
        for (k, &(_, i, g, w)) in accepted.iter().enumerate() {
            let d = den - w * g * g;
            let z = if d <= 0. {
                1000.
            } else {
                (i - g * (num - w * g * i) / d).abs() / (1. / w + g * g / d).sqrt()
            };
            if z > largest {
                largest = z;
                worst = Some(k);
            }
        }
        let Some(k) = worst else {
            break;
        };
        rejected.push(accepted.remove(k).0);
    }
    rejected
}

pub fn reject(
    data: &mut Prepared,
    groups: &Groups,
    l: &Layout,
    error: [f64; 2],
    separate: bool,
) -> Result<(), String> {
    let bad: Vec<_> = (0..groups.group_asu.len())
        .into_par_iter()
        .flat_map_iter(|g| {
            let obs = |f| {
                let o = l.obs(data, f);
                (
                    o.intensity,
                    o.inverse_scale,
                    1. / (error[0].powi(2) * (o.variance + (error[1] * o.intensity).powi(2))),
                )
            };
            let members = groups.members(g);
            if separate {
                members
                    .chunk_by(|&a, &b| l.dataset_of[a as usize] == l.dataset_of[b as usize])
                    .flat_map(|m| reject_group(m, obs))
                    .collect()
            } else {
                reject_group(members, obs)
            }
        })
        .collect();
    tracing::debug!("Standard rejection found {} outliers", bad.len());
    let asu = quicken_index::scale_asu::entry(&data.space_group_hall_symbol)
        .ok_or("unknown space group")?;
    for d in &mut data.datasets {
        for o in &mut d.observations {
            o.outlier = false;
        }
    }
    let sets = if separate { data.datasets.len() } else { 1 };
    for d in 0..sets {
        let members = if separate {
            groups.dataset_sorted(d)
        } else {
            &groups.group_members
        };
        let intensities: Vec<_> = members
            .par_iter()
            .map(|&r| {
                let o = l.obs(data, r as usize);
                o.intensity / o.inverse_scale
            })
            .collect();
        let (keys, offsets);
        let (indices, starts) = if separate {
            offsets = members
                .iter()
                .enumerate()
                .filter_map(|(i, &r)| {
                    (i == 0
                        || groups.obs_group[r as usize]
                            != groups.obs_group[members[i - 1] as usize])
                        .then_some(i as u32)
                })
                .chain(std::iter::once(members.len() as u32))
                .collect::<Vec<_>>();
            keys = offsets[..offsets.len() - 1]
                .iter()
                .map(|&i| groups.obs_asu[members[i as usize] as usize])
                .collect::<Vec<_>>();
            (&keys, &offsets)
        } else {
            (&groups.group_asu, &groups.group_offsets)
        };
        let rows = |i: usize| starts[i] as usize..starts[i + 1] as usize;
        let Ok(factors) =
            outlier::normalisations(indices, &intensities, data.datasets[d].unit_cell, asu, rows)
        else {
            // As determine_Esq_outlier_index_arrays on a degenerate shell.
            continue;
        };
        for (g, n) in factors.into_iter().enumerate() {
            for i in rows(g) {
                if intensities[i] / n > 100. {
                    let f = members[i] as usize;
                    data.datasets[l.dataset_of[f]].observations[l.pos_in_dataset[f]].outlier = true;
                }
            }
        }
    }
    for f in bad {
        data.datasets[l.dataset_of[f]].observations[l.pos_in_dataset[f]].outlier = true;
    }
    Ok(())
}

fn both(o: &Observation) -> bool {
    let mask = flags::INTEGRATED_SUM | flags::INTEGRATED_PRF;
    o.suitable() && !o.outlier && o.inverse_scale > 0. && o.flags & mask == mask
}

pub fn combine(data: &mut Prepared, sweeps: &[Sweep], groups: &Groups, l: &Layout) -> f64 {
    let (mut count, mut sum, mut max) = (0usize, 0., 0_f64);
    for (s, d) in sweeps.iter().zip(&data.datasets) {
        if s.profile.is_empty() {
            continue;
        }
        for (i, _) in d.observations.iter().enumerate().filter(|(_, o)| both(o)) {
            count += 1;
            sum += s.sum[i];
            max = max.max(s.sum[i]);
        }
    }
    if count == 0 {
        return if sweeps.iter().all(|s| s.profile.is_empty()) {
            1.
        } else {
            0.
        };
    }
    let mean = (sum / count as f64).max(10.);
    let mut mid = max / 10.;
    let mut candidates = vec![0., 1., mean, mid];
    while mid > mean {
        mid /= 10.;
        candidates.push(mid);
    }
    let scores = candidate_scores(&candidates, data, sweeps, groups, l);
    let chosen = candidates
        .into_iter()
        .zip(scores)
        .filter(|(_, v)| v.is_finite() && *v >= 0.)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(-1., |x| x.0);
    if chosen >= 0. {
        for (s, d) in sweeps.iter().zip(&mut data.datasets) {
            for (i, o) in d
                .observations
                .iter_mut()
                .enumerate()
                .filter(|(_, o)| o.suitable())
            {
                (o.intensity, o.variance) = s.combined(i, o.flags, chosen);
            }
        }
    }
    chosen
}

/// The Rmeas-like score of each Imid candidate. Each group's eligible rows are
/// gathered once and scored for every candidate; the per-group terms are summed
/// in group order, so the result does not depend on the thread count.
fn candidate_scores(
    candidates: &[f64],
    data: &Prepared,
    sweeps: &[Sweep],
    groups: &Groups,
    l: &Layout,
) -> Vec<f64> {
    use super::input::{mix, profile_weight};
    const BATCH: usize = 1 << 14;
    let k = candidates.len();
    let (mut num, mut den) = (vec![0.; k], vec![0.; k]);
    let n_groups = groups.group_asu.len();
    let mut terms = vec![0.; BATCH.min(n_groups) * 2 * k];
    for start in (0..n_groups).step_by(BATCH) {
        let end = (start + BATCH).min(n_groups);
        let terms = &mut terms[..(end - start) * 2 * k];
        terms.par_chunks_mut(2 * k).enumerate().for_each_init(
            || (Vec::new(), Vec::new()),
            |(rows, values): &mut (Vec<[f64; 6]>, Vec<f64>), (j, out)| {
                rows.clear();
                for &f in groups.members(start + j) {
                    let f = f as usize;
                    let o = l.obs(data, f);
                    let s = &sweeps[l.dataset_of[f]];
                    if !both(o) || s.profile.is_empty() {
                        continue;
                    }
                    let i = l.pos_in_dataset[f];
                    rows.push([
                        s.sum[i],
                        s.sum_var[i],
                        s.profile[i],
                        s.profile_var[i],
                        s.correction[i],
                        o.inverse_scale,
                    ]);
                }
                for (c, &mid) in candidates.iter().enumerate() {
                    values.clear();
                    let (mut wi, mut w) = (0., 0.);
                    for &[sum, sum_var, prf, prf_var, corr, scale] in rows.iter() {
                        let (i, v) =
                            mix(profile_weight(sum, mid), sum, sum_var, prf, prf_var, corr);
                        if i <= v.sqrt() || v <= 0. {
                            continue;
                        }
                        let u = i / scale;
                        let weight = scale.powi(2) / v;
                        values.push(u);
                        wi += weight * u;
                        w += weight;
                    }
                    let n = values.len() as f64;
                    let (a, b) = if n > 1. {
                        let mu = wi / w;
                        (
                            (n / (n - 1.)).sqrt()
                                * values.iter().map(|v| (v - mu).abs()).sum::<f64>(),
                            values.iter().sum::<f64>(),
                        )
                    } else {
                        (0., 0.)
                    };
                    out[2 * c] = a;
                    out[2 * c + 1] = b;
                }
            },
        );
        for out in terms.chunks(2 * k) {
            for c in 0..k {
                num[c] += out[2 * c];
                den[c] += out[2 * c + 1];
            }
        }
    }
    num.iter().zip(&den).map(|(n, d)| n / d).collect()
}

pub fn error_fit(data: &Prepared, groups: &Groups, l: &Layout, initial: [f64; 2]) -> [f64; 2] {
    let mut t = error_model::InputData {
        n_rows: 0,
        n_groups: groups.anomalous_groups,
        min_partiality: 0.25,
        use_stills_filtering: false,
        n_bins: 10,
        min_isigma: 0.,
        min_multiplicity: 2,
        min_ih: 25.,
        initial_a: initial[0],
        initial_b: initial[1],
        key_pair: vec![],
        key_source: vec![],
        group: vec![],
        intensity: vec![],
        variance: vec![],
        g: vec![],
        ih: vec![],
        // MultiScaler requests the additional partiality column for binning.
        partiality: (data.datasets.len() > 1).then(Vec::new),
    };
    for g in 0..groups.anomalous_groups {
        let members = groups.anomalous_members(g);
        let start = t.g.len();
        let (mut num, mut den) = (0., 0.);
        for &f in members {
            let o = l.obs(data, f as usize);
            if o.outlier {
                continue;
            }
            let scale = o.inverse_scale;
            num += scale * o.intensity / o.variance;
            den += scale * scale / o.variance;
            t.g.push(scale);
            if let Some(p) = &mut t.partiality {
                p.push(o.partiality);
            }
            t.intensity.push(o.intensity);
            t.variance.push(o.variance);
            t.group.push(g as i64);
        }
        if t.g.len() > start {
            t.ih.resize(t.g.len(), num / den);
        }
    }
    t.n_rows = t.g.len();
    let fit = error_model::fit_error_model(&t);
    if fit.error.is_some() {
        initial
    } else {
        [fit.final_a, fit.final_b]
    }
}

#[test]
fn reject_only_largest_then_recompute() {
    assert_eq!(
        reject_group(&[0, 1, 2, 3], |i| ([2., 3., 4., 100.][i], 1., 1.)),
        [3]
    );
    assert!(reject_group(&[0, 1], |i| (100. * i as f64, 1., 1.)).is_empty());
}
