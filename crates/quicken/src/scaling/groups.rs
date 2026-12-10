//! Symmetry groups for joint scaling (packet 3).
//!
//! Observations are grouped by their asymmetric-unit Miller index, matching
//! DIALS' `IhTable`. The groups are built once, over the suitable
//! observations, which never change after preparation. Every pass derives its
//! view from them: the fit table ([`super::objective::KbObjective`]), the
//! outlier rounds and the error-model input. Their member sets (fit rows, one
//! dataset's rows, the non-outlier population) change between passes; the
//! group ids don't.
//!
//! Group ids are in sorted ASU order, so any subset of the groups, renumbered
//! in id order ([`compact`]), is in the sorted ASU order DIALS uses for that
//! subset's own table.

use std::sync::atomic::{AtomicU32, Ordering};

use quicken_index::scale_asu;
use rayon::prelude::*;

use super::Prepared;

/// The group id for observations that are not in the global (suitable) table.
pub const NO_GROUP: u32 = u32::MAX;

/// Compact observation-to-group and group-to-observation indices.
#[derive(Debug)]
pub struct Groups {
    /// The ASU Miller index of each group, in sorted order.
    pub group_asu: Vec<[i32; 3]>,
    /// The group id of each observation (in flat observation order);
    /// [`NO_GROUP`] for observations not in the global table.
    pub obs_group: Vec<u32>,
    /// The ASU Miller index of each observation (in flat observation order).
    pub obs_asu: Vec<[i32; 3]>,
    /// Whether each observation (flat order) is suitable.
    pub obs_suitable: Vec<bool>,
    /// CSR offsets: group `g`'s members are `group_members[start..end]` with
    /// `start = group_offsets[g]` and `end = group_offsets[g + 1]`.
    pub group_offsets: Vec<u32>,
    /// The flat observation indices of the global (suitable) members, grouped.
    pub group_members: Vec<u32>,
    /// The anomalous group id of each observation, for the error model, which
    /// DIALS always groups with `anomalous=True`. The same as `obs_group` when
    /// the groups are anomalous.
    pub anomalous_group: Vec<u32>,
    /// The number of anomalous groups.
    pub anomalous_groups: usize,
    /// CSR of the anomalous groups' members (flat indices, ascending), as
    /// `group_offsets`/`group_members`.
    anomalous_offsets: Vec<u32>,
    anomalous_members: Vec<u32>,
    /// CSR over datasets: dataset `j`'s suitable observations are
    /// `sorted_rows[sorted_offsets[j]..sorted_offsets[j + 1]]`, as flat
    /// indices ordered by group id, then flat index (a stable ASU sort).
    sorted_offsets: Vec<u32>,
    sorted_rows: Vec<u32>,
    /// Construction counts; `fit` and `fit_groups` are as of construction.
    pub counts: Counts,
}

/// Construction counts reported during grouping.
#[derive(Debug, Clone, Copy, Default)]
pub struct Counts {
    /// Input file pairs.
    pub files: usize,
    /// Crystals (experiments) with retained observations.
    pub crystals: usize,
    /// All prepared observations.
    pub observations: usize,
    /// Suitable (global table) observations.
    pub suitable: usize,
    /// Fit (scaling-selection) observations.
    pub fit: usize,
    /// Distinct ASU groups in the global table.
    pub groups: usize,
    /// Groups with at least one fit member.
    pub fit_groups: usize,
}

impl Groups {
    /// The flat observation indices in the global table for group `g`.
    pub fn members(&self, g: usize) -> &[u32] {
        &self.group_members[self.group_offsets[g] as usize..self.group_offsets[g + 1] as usize]
    }

    /// The flat observation indices in anomalous group `g`, ascending.
    pub fn anomalous_members(&self, g: usize) -> &[u32] {
        &self.anomalous_members
            [self.anomalous_offsets[g] as usize..self.anomalous_offsets[g + 1] as usize]
    }

    /// Dataset `j`'s suitable observations (flat indices) in stable group
    /// order: by group id, ties in observation order.
    pub fn dataset_sorted(&self, j: usize) -> &[u32] {
        &self.sorted_rows[self.sorted_offsets[j] as usize..self.sorted_offsets[j + 1] as usize]
    }
}

/// Renumber a subset of groups from 0 in id (so sorted ASU) order. `sorted`
/// holds group ids in ascending order, repeats allowed; returns the distinct
/// ids, whose positions are the new ids (find one with `binary_search`).
pub fn compact(sorted: impl IntoIterator<Item = u32>) -> Vec<u32> {
    let mut ids: Vec<u32> = Vec::new();
    for g in sorted {
        debug_assert!(
            ids.last().is_none_or(|&last| last <= g),
            "ids must be sorted"
        );
        if ids.last() != Some(&g) {
            ids.push(g);
        }
    }
    ids
}

/// Group ids over the flats with `suitable` set, in sorted `key` order.
/// Returns the group keys and each flat's id ([`NO_GROUP`] if not suitable),
/// the suitable flats sorted by (key, flat), and the CSR offsets of the groups
/// in that order. The sort keys are distinct, so the parallel sort gives one
/// order whatever the thread count.
fn index(keys: &[[i32; 3]], suitable: &[bool]) -> (Vec<[i32; 3]>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut order: Vec<u32> = (0..keys.len() as u32)
        .into_par_iter()
        .filter(|&i| suitable[i as usize])
        .collect();
    order.par_sort_unstable_by_key(|&i| (keys[i as usize], i));
    // The positions in `order` where a group starts.
    let mut offsets: Vec<u32> = (0..order.len())
        .into_par_iter()
        .filter(|&p| p == 0 || keys[order[p] as usize] != keys[order[p - 1] as usize])
        .map(|p| p as u32)
        .collect();
    let group_keys: Vec<[i32; 3]> = offsets
        .par_iter()
        .map(|&p| keys[order[p as usize] as usize])
        .collect();
    offsets.push(order.len() as u32);
    let obs_group: Vec<AtomicU32> = (0..keys.len())
        .into_par_iter()
        .map(|_| AtomicU32::new(NO_GROUP))
        .collect();
    offsets.par_windows(2).enumerate().for_each(|(g, w)| {
        for &i in &order[w[0] as usize..w[1] as usize] {
            obs_group[i as usize].store(g as u32, Ordering::Relaxed);
        }
    });
    let obs_group = obs_group
        .into_par_iter()
        .map(AtomicU32::into_inner)
        .collect();
    (group_keys, obs_group, order, offsets)
}

/// Build the symmetry groups for the prepared observations.
pub fn build(prepared: &Prepared, anomalous: bool) -> Result<Groups, String> {
    let asu = scale_asu::entry(&prepared.space_group_hall_symbol).ok_or_else(|| {
        format!(
            "no asymmetric unit for {}",
            prepared.space_group_hall_symbol
        )
    })?;
    let datasets = &prepared.datasets;
    let observations = || datasets.par_iter().flat_map_iter(|d| d.observations.iter());
    let obs_asu: Vec<[i32; 3]> = observations().map(|o| asu.map(o.hkl, anomalous)).collect();
    let obs_suitable: Vec<bool> = observations().map(|o| o.suitable()).collect();
    let fit: Vec<bool> = observations().map(|o| o.fit()).collect();
    let total = obs_asu.len();
    let (group_asu, obs_group, order, group_offsets) = index(&obs_asu, &obs_suitable);
    let (anomalous_group, anomalous_groups, anomalous_members, anomalous_offsets) = if anomalous {
        (
            obs_group.clone(),
            group_asu.len(),
            order.clone(),
            group_offsets.clone(),
        )
    } else {
        let anomalous_asu: Vec<[i32; 3]> = observations().map(|o| asu.map(o.hkl, true)).collect();
        let (keys, ids, members, offsets) = index(&anomalous_asu, &obs_suitable);
        (ids, keys.len(), members, offsets)
    };
    let n_groups = group_asu.len();
    // Dataset CSR: each dataset's suitable flats sorted by (group, flat). A
    // dataset's flats are one range, so this is `order` bucketed by dataset.
    let n_datasets = datasets.len();
    let mut starts = Vec::with_capacity(n_datasets + 1);
    starts.push(0usize);
    for d in datasets {
        starts.push(starts.last().unwrap() + d.observations.len());
    }
    let per_dataset: Vec<Vec<u32>> = (0..n_datasets)
        .into_par_iter()
        .map(|j| {
            let mut rows: Vec<u32> = (starts[j] as u32..starts[j + 1] as u32)
                .filter(|&i| obs_suitable[i as usize])
                .collect();
            rows.sort_unstable_by_key(|&i| (obs_group[i as usize], i));
            rows
        })
        .collect();
    let mut sorted_offsets = Vec::with_capacity(n_datasets + 1);
    sorted_offsets.push(0u32);
    for rows in &per_dataset {
        sorted_offsets.push(sorted_offsets.last().unwrap() + rows.len() as u32);
    }
    let sorted_rows: Vec<u32> = per_dataset.into_par_iter().flatten_iter().collect();
    let fit_groups = (0..n_groups)
        .into_par_iter()
        .filter(|&g| {
            order[group_offsets[g] as usize..group_offsets[g + 1] as usize]
                .iter()
                .any(|&i| fit[i as usize])
        })
        .count();
    Ok(Groups {
        counts: Counts {
            files: prepared.files,
            crystals: n_datasets,
            observations: total,
            suitable: order.len(),
            fit: fit.par_iter().filter(|&&f| f).count(),
            groups: n_groups,
            fit_groups,
        },
        group_asu,
        obs_group,
        obs_asu,
        obs_suitable,
        group_offsets,
        group_members: order,
        anomalous_group,
        anomalous_groups,
        anomalous_offsets,
        anomalous_members,
        sorted_offsets,
        sorted_rows,
    })
}

#[cfg(test)]
mod tests {
    use super::super::{Dataset, Observation, SourceRow};
    use super::*;
    use quicken_reflection::flags;

    fn obs(
        pair: usize,
        row: usize,
        hkl: [i32; 3],
        flags: u64,
        selected: bool,
        outlier: bool,
    ) -> Observation {
        Observation {
            source: SourceRow { pair, row },
            hkl,
            flags,
            intensity: 10.0,
            variance: 1.0,
            d: 1.0,
            inverse_scale: 1.0,
            partiality: 1.0,
            outlier,
            selected,
        }
    }

    fn prepared(hall: &str, obs: Vec<Observation>) -> Prepared {
        Prepared {
            space_group_hall_symbol: hall.into(),
            files: 1,
            datasets: vec![Dataset {
                identifier: "c".into(),
                k: 1.0,
                b: 0.0,
                warm: true,
                space_group_hall_symbol: hall.into(),
                unit_cell: [40.0, 50.0, 60.0, 90.0, 90.0, 90.0],
                observations: obs,
                combined_partials: Default::default(),
            }],
            dropped: vec![],
            sum_intensity_means: vec![],
            min_d: None,
        }
    }

    const EXCLUDED: u64 = flags::USER_EXCLUDED_IN_SCALING | flags::EXCLUDED_FOR_SCALING;

    #[test]
    fn membership_and_counts() {
        let p = prepared(
            "P 2ac 2ab",
            vec![
                obs(0, 0, [1, 1, 1], 0, true, false),         // fit
                obs(0, 1, [1, 1, 1], 0, true, false),         // repeated, fit
                obs(0, 2, [-1, -1, -1], 0, true, false),      // Friedel mate, fit
                obs(0, 3, [2, 2, 2], 0, false, false),        // suitable, not fit
                obs(0, 4, [3, 3, 3], EXCLUDED, false, false), // not suitable
            ],
        );
        let g = build(&p, false).unwrap();
        assert_eq!(g.counts.observations, 5);
        assert_eq!(g.counts.suitable, 4);
        assert_eq!(g.counts.fit, 3);
        // (1,1,1), (2,2,2): two groups. (3,3,3) is excluded.
        assert_eq!(g.counts.groups, 2);
        // Only the (1,1,1) group has fit members; (2,2,2) is emptied by filtering.
        assert_eq!(g.counts.fit_groups, 1);
        // Non-anomalous: the repeated pair and the Friedel mate share a group.
        assert_eq!(g.obs_group[0], g.obs_group[1]);
        assert_eq!(g.obs_group[0], g.obs_group[2]);
        assert_ne!(g.obs_group[3], g.obs_group[0]);
        assert_eq!(g.obs_group[4], NO_GROUP);
        assert_eq!(g.members(g.obs_group[0] as usize).len(), 3);
        // The error-model grouping splits the Friedel mate off.
        assert_eq!(g.anomalous_groups, 3);
        assert_eq!(g.anomalous_group[0], g.anomalous_group[1]);
        assert_ne!(g.anomalous_group[0], g.anomalous_group[2]);
        assert_eq!(g.anomalous_group[4], NO_GROUP);
        // Sorted by group, ties in observation order; not-suitable rows left out.
        let by_group: Vec<u32> = g
            .dataset_sorted(0)
            .iter()
            .map(|&i| g.obs_group[i as usize])
            .collect();
        assert!(by_group.is_sorted());
        assert_eq!(g.dataset_sorted(0).len(), 4);
    }

    #[test]
    fn anomalous_friedel_mates_are_separate() {
        let p = prepared(
            "P 2ac 2ab",
            vec![
                obs(0, 0, [1, 1, 1], 0, true, false),
                obs(0, 1, [-1, -1, -1], 0, true, false),
            ],
        );
        let non = build(&p, false).unwrap();
        assert_eq!(non.obs_group[0], non.obs_group[1]);
        assert_eq!(non.counts.groups, 1);
        let anom = build(&p, true).unwrap();
        assert_ne!(anom.obs_group[0], anom.obs_group[1]);
        assert_eq!(anom.counts.groups, 2);
        assert_eq!(anom.obs_asu[0], [1, 1, 1]);
        assert_eq!(anom.obs_asu[1], [-1, -1, -1]);
    }

    #[test]
    fn mapping_is_stable_under_fit_changes() {
        // The same observations with a different fit set keep the same groups.
        let base = vec![
            obs(0, 0, [1, 1, 1], 0, true, false),
            obs(0, 1, [2, 2, 2], 0, true, false),
            obs(0, 2, [3, 3, 3], 0, true, false),
        ];
        let g0 = build(&prepared("P 2ac 2ab", base.clone()), false).unwrap();
        let rejected: Vec<_> = base
            .iter()
            .enumerate()
            .map(|(i, o)| {
                let mut o = o.clone();
                if i == 1 {
                    o.outlier = true; // drop the (2,2,2) observation from fit
                }
                o
            })
            .collect();
        let g1 = build(&prepared("P 2ac 2ab", rejected), false).unwrap();
        assert_eq!(g0.group_asu, g1.group_asu);
        assert_eq!(g0.obs_group, g1.obs_group);
        assert_eq!(g0.counts.groups, g1.counts.groups);
        assert_eq!(g0.counts.fit, 3);
        assert_eq!(g1.counts.fit, 2);
    }

    #[test]
    fn compact_renumbers_in_id_order() {
        assert_eq!(compact([2, 2, 5, 7, 7, 7]), [2, 5, 7]);
        assert!(compact([]).is_empty());
    }
}
