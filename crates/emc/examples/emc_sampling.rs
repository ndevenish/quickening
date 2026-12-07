//! The rotation sampling checks (docs/quicken-emc-plan.md, packet 2).
//!
//!   emc_sampling [--space-group SG --cell a,b,c,al,be,ga] [--n 4,8,20] [--randoms 1000000]
//!                [--parents NC,NF] [--mc-weights N,R]
//!
//! For each n: the sample count against 10(5n³ + n) (over SO(3), and over the Laue
//! group's fundamental zone against M_rot/|G|), Σw, and the covering radius measured
//! from random rotations against δθ = 0.944/n, for all of SO(3) and for the zone
//! expanded by G. For an exact zone, also that the zone expanded by G reproduces the
//! (aligned) full set. With `--parents`, the coarse → fine parent map: every fine
//! sample's parent, the children per parent and the largest fine-to-parent angle.
//! With `--mc-weights N,R`, each zone sample's Voronoi volume at order N is estimated
//! from R random rotations (each reduced into the zone, then assigned to its nearest
//! sample modulo G) and compared with its weight, separately for boundary samples
//! (nearest to some rotation in the zone only through a g ≠ 1) and interior ones.

use std::time::Instant;

use quicken_emc::quaternion::{IDENTITY, Quat, angle, mul};
use quicken_emc::sampling::{NearestIndex, Sampling, covering, delta_theta, m_rot, parents};
use quicken_emc::symmetry::{b_matrix, laue_rotations};
use quicken_index::symmetry::SpaceGroup;
use rayon::prelude::*;

fn usage() -> ! {
    eprintln!(
        "usage: emc_sampling [--space-group SG --cell a,b,c,al,be,ga] [--n N,...] [--randoms R] [--parents NC,NF]"
    );
    std::process::exit(2)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("emc_sampling: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut sg_name = None;
    let mut cell: Option<[f64; 6]> = None;
    let mut ns = vec![4u32, 8, 20];
    let mut randoms = 1_000_000;
    let mut parent_orders: Option<(u32, u32)> = None;
    let mut mc: Option<(u32, usize)> = None;
    let mut args = std::env::args().skip(1);
    let floats = |s: Option<String>| -> Vec<f64> {
        s.unwrap_or_else(|| usage())
            .split(',')
            .map(|v| v.trim().parse().unwrap_or_else(|_| usage()))
            .collect()
    };
    while let Some(a) = args.next() {
        match a.as_str() {
            "--space-group" => sg_name = args.next(),
            "--cell" => cell = floats(args.next()).try_into().ok(),
            "--n" => ns = floats(args.next()).iter().map(|&v| v as u32).collect(),
            "--randoms" => randoms = floats(args.next())[0] as usize,
            "--mc-weights" => {
                let v = floats(args.next());
                mc = Some((v[0] as u32, v[1] as usize));
            }
            "--parents" => {
                let v = floats(args.next());
                parent_orders = Some((v[0] as u32, v[1] as u32));
            }
            _ => usage(),
        }
    }
    let group: Vec<Quat> = match (&sg_name, cell) {
        (Some(s), Some(c)) => laue_rotations(&SpaceGroup::from_name(s)?, &b_matrix(c)?)?,
        (None, None) => vec![IDENTITY],
        _ => usage(),
    };
    let order = group.len();
    println!(
        "{}, |G| = {order}; {randoms} random rotations per covering measurement",
        sg_name.as_deref().unwrap_or("SO(3)")
    );
    println!(
        "| n | M_rot | full: count | Σw − 1 | covering / δθ (mean / δθ) | zone: count × |G| / M_rot | exact for order | zone Σw fraction × |G| | zone covering / δθ (mean / δθ; fraction beyond δθ) | expansion reproduces full set | time (s) |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    for &n in &ns {
        let t0 = Instant::now();
        let dt = delta_theta(n);
        let full = Sampling::full(n);
        let cf = covering(&full, randoms, 11);
        let zone = Sampling::zone(n, &group);
        let cz = covering(&zone, randoms, 12);
        let expansion = if zone.exact_order == order && order > 1 {
            let aligned = Sampling::generate(n, &[IDENTITY], zone.align, 1);
            let index = NearestIndex::new(&aligned);
            let hits: Vec<Option<u32>> = zone
                .quats
                .par_iter()
                .flat_map_iter(|&z| group.iter().map(move |&g| (g, z)))
                .map(|(g, z)| {
                    index
                        .nearest_plain(mul(g, z))
                        .filter(|r| r.1 < 1e-7)
                        .map(|r| r.0)
                })
                .collect();
            let mut seen = vec![false; aligned.len()];
            let mut all = true;
            for h in hits {
                match h {
                    Some(i) => seen[i as usize] = true,
                    None => all = false,
                }
            }
            if all && seen.iter().all(|&s| s) {
                "yes"
            } else {
                "NO"
            }
        } else {
            if order == 1 {
                "n/a (no group)"
            } else {
                "n/a (inexact zone)"
            }
        };
        println!(
            "| {n} | {} | {} | {:.1e} | {:.3} ({:.3}){} | {:.4} | {} | {:.4} | {:.3} ({:.3}; {:.1e}){} | {expansion} | {:.1} |",
            m_rot(n),
            full.len(),
            full.weights.iter().sum::<f64>() - 1.0,
            cf.max / dt,
            cf.mean / dt,
            if cf.misses > 0 {
                format!(", {} misses", cf.misses)
            } else {
                String::new()
            },
            zone.len() as f64 * order as f64 / m_rot(n) as f64,
            zone.exact_order,
            zone.zone_fraction * order as f64,
            cz.max / dt,
            cz.mean / dt,
            cz.beyond,
            if cz.misses > 0 {
                format!(", {} misses", cz.misses)
            } else {
                String::new()
            },
            t0.elapsed().as_secs_f64()
        );
    }
    if let Some((n, r)) = mc {
        mc_weights(&group, n, r);
    }
    if let Some((nc, nf)) = parent_orders {
        let t0 = Instant::now();
        let coarse = Sampling::zone(nc, &group);
        let fine = Sampling::zone(nf, &group);
        let p = parents(&fine, &coarse).ok_or("a fine sample has no parent in range")?;
        let mut children = vec![0u32; coarse.len()];
        for &j in &p {
            children[j as usize] += 1;
        }
        let worst = fine
            .quats
            .par_iter()
            .zip(&p)
            .map(|(&f, &j)| {
                group
                    .iter()
                    .map(|&g| angle(mul(g, coarse.quats[j as usize]), f))
                    .fold(f64::MAX, f64::min)
            })
            .reduce(|| 0.0, f64::max);
        let mut c: Vec<u32> = children.clone();
        c.sort_unstable();
        println!(
            "parents (n_c, n_f) = ({nc}, {nf}): {} fine samples, each with one of {} coarse parents; children per parent min {} / median {} / max {} (expected M_f/M_c = {:.1}); largest fine-to-parent angle {:.3} δθ(n_c); {:.1} s",
            fine.len(),
            coarse.len(),
            c[0],
            c[c.len() / 2],
            c[c.len() - 1],
            fine.len() as f64 / coarse.len() as f64,
            worst / delta_theta(nc),
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

/// Monte Carlo Voronoi volumes of the zone samples against their weights.
fn mc_weights(group: &[Quat], n: u32, randoms: usize) {
    use quicken_emc::quaternion::conj;
    use quicken_emc::rng::Rng;
    let t0 = Instant::now();
    let zone = Sampling::zone(n, group);
    let index = NearestIndex::new(&zone);
    let chunk = 1 << 16;
    let (counts, boundary) = (0..randoms.div_ceil(chunk))
        .into_par_iter()
        .map(|c| {
            let mut rng = Rng::new(0xabc ^ (c as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let mut counts = vec![0u32; zone.len()];
            let mut boundary = vec![false; zone.len()];
            for _ in 0..chunk.min(randoms - c * chunk) {
                // Into the zone first, so g ≠ 1 means "across the zone's boundary".
                let r = zone.reduce(rng.quaternion());
                let best = group
                    .iter()
                    .enumerate()
                    .filter_map(|(gi, &g)| index.nearest_plain(mul(conj(g), r)).map(|x| (gi, x)))
                    .min_by(|a, b| a.1.1.total_cmp(&b.1.1));
                if let Some((gi, (j, _))) = best {
                    counts[j as usize] += 1;
                    boundary[j as usize] |= gi != 0;
                }
            }
            (counts, boundary)
        })
        .reduce(
            || (vec![0u32; zone.len()], vec![false; zone.len()]),
            |mut a, b| {
                for i in 0..a.0.len() {
                    a.0[i] += b.0[i];
                    a.1[i] |= b.1[i];
                }
                a
            },
        );
    let total: f64 = counts.iter().map(|&c| f64::from(c)).sum();
    let mut stats = [(0usize, 0.0f64, 0.0f64, 0.0f64); 2];
    for j in 0..zone.len() {
        let expect = zone.weights[j] * total;
        let rel = f64::from(counts[j]) / expect - 1.0;
        let z = (f64::from(counts[j]) - expect) / expect.sqrt();
        let s = &mut stats[usize::from(boundary[j])];
        s.0 += 1;
        s.1 += rel * rel;
        s.2 += z * z;
        s.3 = s.3.max(rel.abs());
    }
    println!(
        "MC weights at n = {n}, {randoms} random rotations ({:.0} per sample), {:.1} s:",
        total / zone.len() as f64,
        t0.elapsed().as_secs_f64()
    );
    for (name, s) in ["interior", "boundary"].iter().zip(stats) {
        if s.0 > 0 {
            println!(
                "  {name}: {} samples, rms relative error {:.3}, max {:.3}, mean z² {:.2} (1 = counting noise only)",
                s.0,
                (s.1 / s.0 as f64).sqrt(),
                s.3,
                s.2 / s.0 as f64
            );
        }
    }
}
