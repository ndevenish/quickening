//! scitbx uses a full permutation with swaps across the entire population.
use crate::scaling::{Prepared, groups::Groups};

fn permutation_rng(seed: u32) -> impl FnMut(usize, usize) -> Vec<usize> {
    let mut mt = [0_u32; 624];
    mt[0] = seed.wrapping_add(1);
    for i in 1..624 {
        let t = mt[i - 1];
        mt[i] = 1812433253_u32
            .wrapping_mul(t ^ (t >> 30))
            .wrapping_add(i as u32);
    }
    let mut position = 0;
    move |n, count| {
        let mut order: Vec<_> = (0..n).collect();
        if count >= n {
            return order;
        }
        for i in 0..n {
            let j = position;
            position = (position + 1) % 624;
            let y = (mt[j] & 0x80000000) | (mt[(j + 1) % 624] & 0x7fffffff);
            mt[j] = mt[(j + 397) % 624] ^ (y >> 1) ^ if y & 1 == 1 { 0x9908b0df } else { 0 };
            let mut x = mt[j];
            x ^= x >> 11;
            x ^= (x << 7) & 0x9d2c5680;
            x ^= (x << 15) & 0xefc60000;
            x ^= x >> 18;
            order.swap(i, x as usize % n);
        }
        order.truncate(count);
        order.sort_unstable();
        order
    }
}

pub fn select(data: &mut Prepared, groups: &Groups, seed: u32) -> Result<Vec<usize>, String> {
    let mut counts = vec![0usize; groups.group_asu.len()];
    for (o, &g) in data
        .datasets
        .iter()
        .flat_map(|d| &d.observations)
        .zip(&groups.obs_group)
    {
        if o.selected {
            counts[g as usize] += 1;
        }
    }
    let eligible: Vec<_> = (0..counts.len()).filter(|&g| counts[g] > 1).collect();
    let total: usize = eligible.iter().map(|&g| counts[g]).sum();
    if total == 0 {
        return Err("no repeated preselected reflections for scaling".into());
    }
    let count = (50000 * eligible.len()).div_ceil(total).max(2000);
    let selected: Vec<_> = permutation_rng(seed)(eligible.len(), count)
        .iter()
        .map(|&i| eligible[i])
        .collect();
    let mut mask = vec![false; counts.len()];
    for &g in &selected {
        mask[g] = true;
    }
    for (o, &g) in data
        .datasets
        .iter_mut()
        .flat_map(|d| &mut d.observations)
        .zip(&groups.obs_group)
    {
        if o.selected {
            o.selected = mask[g as usize];
        }
    }
    Ok(selected)
}

#[test]
fn flex_seed() {
    assert_eq!(permutation_rng(42)(20, 8), [0, 1, 5, 6, 10, 13, 15, 18]);
    assert_ne!(permutation_rng(42)(20, 8), permutation_rng(43)(20, 8));
}

use crate::{merging::cell::Cell, scaling::pipeline::Layout};

/// Columns are sorted by decreasing number of contributing sweeps. In
/// each shell, repeatedly cover the least represented sweep first.
fn connected(columns: &[(usize, Vec<usize>)], n: usize, target: f64, selected: &mut [bool]) {
    if columns.is_empty() {
        return;
    }
    let minimum = (target / (4. * n as f64)) as usize;
    let mut counts = vec![0; n];
    let mut exhausted = vec![false; n];
    let mut cursors = vec![0; n];
    let mut limit = minimum;
    let add = |idx: usize, totals: &mut [usize], mask: &mut [bool]| {
        let (g, values) = &columns[idx];
        mask[*g] = true;
        for (v, &w) in totals.iter_mut().zip(values) {
            *v += w;
        }
    };
    add(0, &mut counts, selected);
    for pass in 0..2 {
        while let Some(d) = (0..n).filter(|&d| !exhausted[d]).min_by_key(|&d| counts[d]) {
            if counts[d] >= limit
                || (pass == 0 && counts.iter().sum::<usize>() >= (1.2 * target) as usize)
            {
                break;
            }
            let k = &mut cursors[d];
            while *k < columns.len() && (selected[columns[*k].0] || columns[*k].1[d] == 0) {
                *k += 1;
            }
            if *k == columns.len() {
                exhausted[d] = true;
            } else {
                add(*k, &mut counts, selected);
            }
        }
        let total = counts.iter().sum::<usize>();
        if total >= target as usize {
            break;
        }
        let active = exhausted.iter().filter(|&&v| !v).count();
        limit = minimum * (1 + target as usize * active / (total * n));
    }
}

/// Quasi-random cross-dataset selection followed by within-sweep and global
/// draws. All draws share the flex generator state.
pub fn multi(data: &mut Prepared, groups: &Groups, l: &Layout, seed: u32) -> Result<(), String> {
    let n = data.datasets.len();
    let mut random = permutation_rng(seed);
    let cell = Cell::new(data.datasets[0].unit_cell)?;
    let mut pool = vec![];
    let mut total = 0;
    for g in 0..groups.group_asu.len() {
        let members = groups.members(g);
        if members.len() < 2 {
            continue;
        }
        total += members.len();
        let signal = members
            .iter()
            .map(|&r| {
                let o = l.obs(data, r as usize);
                o.intensity / o.variance.sqrt()
            })
            .sum::<f64>()
            / members.len() as f64;
        pool.push((g, signal));
    }
    if total == 0 {
        return Err("no repeated reflections across sweeps".into());
    }
    let avg = total as f64 / pool.len() as f64;
    let target = (avg * 2000.).max(50000.);
    let threshold = if pool.iter().any(|&(_, v)| v > 1.) {
        1.
    } else {
        0.
    };
    let eligible: Vec<_> = pool
        .into_iter()
        .filter(|&(_, v)| v > threshold)
        .map(|(g, _)| g)
        .collect();
    if eligible.is_empty() {
        return Err("no positive connected groups for scaling".into());
    }
    let q = |g: usize| cell.d_star_sq(groups.group_asu[g]);
    let (lo, hi) = eligible
        .iter()
        .fold((f64::INFINITY, 0_f64), |(lo, hi), &g| {
            (lo.min(q(g)), hi.max(q(g)))
        });
    let step = ((hi - lo) * 1.000002 / 20.).max(0.004);
    let mut shells = vec![vec![]; 21];
    let mut individual = vec![Vec::new(); n];
    let mut mask = vec![false; l.total];
    let mut chosen = vec![false; groups.group_asu.len()];
    for &g in &eligible {
        let mut counts = vec![0; n];
        let mut strong = vec![0; n];
        for &r in groups.members(g) {
            let f = r as usize;
            let d = l.dataset_of[f];
            counts[d] += 1;
            strong[d] += usize::from(l.obs(data, f).selected);
        }
        for (d, m) in strong.into_iter().enumerate() {
            if m > 1 {
                individual[d].push((g, m));
            }
        }
        let bin = ((q(g) - lo + (hi - lo) * 1e-6) / step) as usize;
        shells[bin.min(20)].push((g, counts));
    }
    for shell in &mut shells {
        shell.sort_by_key(|(_, v)| std::cmp::Reverse(v.iter().filter(|&&k| k != 0).count()));
        connected(shell, n, avg * 50., &mut chosen);
    }
    for &g in &eligible {
        if chosen[g] {
            for &r in groups.members(g) {
                mask[r as usize] = true;
            }
        }
    }
    let remaining = target - mask.iter().filter(|&&v| v).count() as f64;
    for (d, pool) in individual.iter().enumerate() {
        if pool.is_empty() || remaining <= 0. {
            continue;
        }
        let count = (remaining / (2. * n as f64) * pool.len() as f64
            / pool.iter().map(|x| x.1).sum::<usize>() as f64)
            .ceil() as usize;
        for j in random(pool.len(), count) {
            for &r in groups.members(pool[j].0) {
                let f = r as usize;
                if l.dataset_of[f] == d && l.obs(data, f).selected {
                    mask[f] = true;
                }
            }
        }
    }
    let used = mask.iter().filter(|&&v| v).count();
    if used < total && (used as f64) < target {
        let count =
            ((target - used as f64) * 1.05 / (1. - used as f64 / total as f64) / avg) as usize;
        for j in random(eligible.len(), count) {
            for &r in groups.members(eligible[j]) {
                mask[r as usize] = true;
            }
        }
    }
    for (o, v) in data
        .datasets
        .iter_mut()
        .flat_map(|d| &mut d.observations)
        .zip(mask)
    {
        o.selected = v;
    }
    Ok(())
}

#[test]
fn connected_coverage() {
    let mut selected = [false; 4];
    connected(
        &[
            (0, vec![3, 1]),
            (1, vec![2, 1]),
            (2, vec![0, 6]),
            (3, vec![8, 0]),
        ],
        2,
        8.,
        &mut selected,
    );
    assert!(selected[0] && selected[1] && selected[2]);
}
