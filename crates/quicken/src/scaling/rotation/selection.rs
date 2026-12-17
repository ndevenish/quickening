//! scitbx uses a full permutation with swaps across the entire population.
use crate::scaling::{Prepared, groups::Groups};

fn sample(n: usize, count: usize, seed: u32) -> Vec<usize> {
    let mut order: Vec<_> = (0..n).collect();
    if count >= n {
        return order;
    }
    let mut mt = [0_u32; 624];
    mt[0] = seed.wrapping_add(1);
    for i in 1..624 {
        let t = mt[i - 1];
        mt[i] = 1812433253_u32
            .wrapping_mul(t ^ (t >> 30))
            .wrapping_add(i as u32);
    }
    for i in 0..n {
        let j = i % 624;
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
    let selected: Vec<_> = sample(eligible.len(), count, seed)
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
    assert_eq!(sample(20, 8, 42), [0, 1, 5, 6, 10, 13, 15, 18]);
    assert_ne!(sample(20, 8, 42), sample(20, 8, 43));
}
