//! Symmetry groups for joint scaling (packet 3).
//!
//! Observations are grouped by their asymmetric-unit Miller index, matching
//! DIALS' `IhTable`. The group id for a given ASU index is stable for a fixed
//! set of suitable observations, so the mapping survives changes to the active
//! (fit) set: the group structure is built once over the suitable observations,
//! and the fit set is a mask within it.

use std::collections::{BTreeSet, HashMap};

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
    /// Whether each observation (flat order) is fit.
    pub obs_fit: Vec<bool>,
    /// CSR offsets: group `g`'s members are `group_members[start..end]` with
    /// `start = group_offsets[g]` and `end = group_offsets[g + 1]`.
    pub group_offsets: Vec<u32>,
    /// The flat observation indices of the global (suitable) members, grouped.
    pub group_members: Vec<u32>,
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

    /// Whether group `g` has at least one fit member.
    pub fn has_fit(&self, g: usize) -> bool {
        self.members(g).iter().any(|&i| self.obs_fit[i as usize])
    }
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
    let mut obs_fit = Vec::with_capacity(total);
    for dataset in &prepared.datasets {
        for obs in &dataset.observations {
            obs_asu.push(asu.map(obs.hkl, anomalous));
            obs_suitable.push(obs.suitable());
            obs_fit.push(obs.fit());
        }
    }
    // Group ids: the sorted unique ASU indices of the suitable observations.
    let mut unique = BTreeSet::new();
    for (i, &suitable) in obs_suitable.iter().enumerate() {
        if suitable {
            unique.insert(obs_asu[i]);
        }
    }
    let group_asu: Vec<[i32; 3]> = unique.into_iter().collect();
    let asu_to_group: HashMap<[i32; 3], u32> = group_asu
        .iter()
        .enumerate()
        .map(|(i, a)| (*a, i as u32))
        .collect();
    let mut obs_group = vec![NO_GROUP; total];
    let mut nper = vec![0u32; group_asu.len()];
    for i in 0..total {
        if obs_suitable[i] {
            let g = asu_to_group[&obs_asu[i]];
            obs_group[i] = g;
            nper[g as usize] += 1;
        }
    }
    let mut group_offsets = vec![0u32; group_asu.len() + 1];
    for (i, &n) in nper.iter().enumerate() {
        group_offsets[i + 1] = group_offsets[i] + n;
    }
    let suitable = group_offsets.last().copied().unwrap_or(0) as usize;
    let mut group_members = vec![0u32; suitable];
    let mut next = group_offsets[..group_asu.len()].to_vec();
    for i in 0..total {
        if obs_suitable[i] {
            let g = obs_group[i] as usize;
            group_members[next[g] as usize] = i as u32;
            next[g] += 1;
        }
    }
    let fit = obs_fit.iter().filter(|&&f| f).count();
    let mut fit_groups = 0;
    for g in 0..group_asu.len() {
        let s = group_offsets[g] as usize;
        let e = group_offsets[g + 1] as usize;
        if group_members[s..e].iter().any(|&i| obs_fit[i as usize]) {
            fit_groups += 1;
        }
    }
    Ok(Groups {
        counts: Counts {
            files: prepared.files,
            crystals: prepared.datasets.len(),
            observations: total,
            suitable,
            fit,
            groups: group_asu.len(),
            fit_groups,
        },
        group_asu,
        obs_group,
        obs_asu,
        obs_suitable,
        obs_fit,
        group_offsets,
        group_members,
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
        initial_outlier: bool,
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
            initial_outlier,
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
        assert!(!g.has_fit(g.obs_group[3] as usize));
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
                    o.initial_outlier = true; // drop the (2,2,2) observation from fit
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
}
