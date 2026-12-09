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

use quicken_index::scale_asu;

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
/// plus the suitable flats sorted by (key, flat).
fn index(keys: &[[i32; 3]], suitable: &[bool]) -> (Vec<[i32; 3]>, Vec<u32>, Vec<u32>) {
    let mut order: Vec<u32> = (0..keys.len() as u32)
        .filter(|&i| suitable[i as usize])
        .collect();
    order.sort_by_key(|&i| (keys[i as usize], i));
    let mut group_keys: Vec<[i32; 3]> = Vec::new();
    let mut obs_group = vec![NO_GROUP; keys.len()];
    for &i in &order {
        let key = keys[i as usize];
        if group_keys.last() != Some(&key) {
            group_keys.push(key);
        }
        obs_group[i as usize] = (group_keys.len() - 1) as u32;
    }
    (group_keys, obs_group, order)
}

/// Build the symmetry groups for the prepared observations.
pub fn build(prepared: &Prepared, anomalous: bool) -> Result<Groups, String> {
    let asu = scale_asu::entry(&prepared.space_group_hall_symbol).ok_or_else(|| {
        format!(
            "no asymmetric unit for {}",
            prepared.space_group_hall_symbol
        )
    })?;
    let total: usize = prepared.datasets.iter().map(|d| d.observations.len()).sum();
    let mut obs_asu = Vec::with_capacity(total);
    let mut obs_suitable = Vec::with_capacity(total);
    let mut obs_dataset = Vec::with_capacity(total);
    let mut fit = Vec::with_capacity(total);
    for (j, dataset) in prepared.datasets.iter().enumerate() {
        for obs in &dataset.observations {
            obs_asu.push(asu.map(obs.hkl, anomalous));
            obs_suitable.push(obs.suitable());
            obs_dataset.push(j as u32);
            fit.push(obs.fit());
        }
    }
    let (group_asu, obs_group, order) = index(&obs_asu, &obs_suitable);
    let (anomalous_group, anomalous_groups) = if anomalous {
        (obs_group.clone(), group_asu.len())
    } else {
        let anomalous_asu: Vec<[i32; 3]> = prepared
            .datasets
            .iter()
            .flat_map(|d| d.observations.iter().map(|o| asu.map(o.hkl, true)))
            .collect();
        let (keys, ids, _) = index(&anomalous_asu, &obs_suitable);
        (ids, keys.len())
    };
    // Group CSR: `order` is sorted by (group, flat), so it is the member list.
    let n_groups = group_asu.len();
    let mut group_offsets = vec![0u32; n_groups + 1];
    for &i in &order {
        group_offsets[obs_group[i as usize] as usize + 1] += 1;
    }
    for g in 0..n_groups {
        group_offsets[g + 1] += group_offsets[g];
    }
    // Dataset CSR: bucket `order` by dataset, keeping its (group, flat) order.
    let n_datasets = prepared.datasets.len();
    let mut sorted_offsets = vec![0u32; n_datasets + 1];
    for &i in &order {
        sorted_offsets[obs_dataset[i as usize] as usize + 1] += 1;
    }
    for j in 0..n_datasets {
        sorted_offsets[j + 1] += sorted_offsets[j];
    }
    let mut next = sorted_offsets[..n_datasets].to_vec();
    let mut sorted_rows = vec![0u32; order.len()];
    for &i in &order {
        let j = obs_dataset[i as usize] as usize;
        sorted_rows[next[j] as usize] = i;
        next[j] += 1;
    }
    let fit_groups = (0..n_groups)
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
            fit: fit.iter().filter(|&&f| f).count(),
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
