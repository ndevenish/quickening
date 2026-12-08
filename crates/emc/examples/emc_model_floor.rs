//! Does a learned EMC map hold non-Bragg signal? W at each lattice point within d_min
//! against W at offsets from it and at the cell centres between lattice points.
//!
//!   emc_model_floor --d-min D [--frames list.txt] <emc.h5> <frames.h5>
//!
//! `--frames` keeps the store frames whose 1-based images it lists, as `quicken emc frames=`.

use quicken_emc::{
    quaternion::mat_vec, schedule::Reconstruction, store::FrameStore, symmetry::b_matrix,
};
use std::path::PathBuf;

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let (mut d_min, mut paths, mut list) = (6., Vec::new(), None);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--d-min" => d_min = args.next().and_then(|v| v.parse().ok()).ok_or("--d-min")?,
            "--frames" => list = args.next(),
            _ => paths.push(PathBuf::from(arg)),
        }
    }
    let [state, store] = paths.as_slice() else {
        return Err("usage: emc_model_floor --d-min D <emc.h5> <frames.h5>".into());
    };
    let mut store = FrameStore::read(store)?;
    if let Some(list) = list {
        let keep: std::collections::BTreeSet<u32> = std::fs::read_to_string(&list)
            .map_err(|e| e.to_string())?
            .split_whitespace()
            .filter_map(|n| n.parse::<u32>().ok())
            .map(|n| n - 1)
            .collect();
        store.frames.retain(|f| keep.contains(&f.image));
    }
    let run = Reconstruction::load(state, &store)?;
    let model = &run.model;
    let b = b_matrix(model.cell())?;
    let limit = 1. / d_min;
    let (mut centre, mut near, mut mid) = (Vec::new(), Vec::new(), Vec::new());
    let r = 30i32;
    for h in -r..=r {
        for k in -r..=r {
            for l in -r..=r {
                let hkl = [f64::from(h), f64::from(k), f64::from(l)];
                let q = mat_vec(&b, hkl);
                let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
                if len > limit || len < 0.02 {
                    continue;
                }
                centre.push(model.sample(q));
                for o in [[0.003, 0., 0.], [0., 0.003, 0.], [0., 0., 0.003]] {
                    near.push(model.sample([q[0] + o[0], q[1] + o[1], q[2] + o[2]]));
                }
                let m = mat_vec(&b, [hkl[0] + 0.5, hkl[1] + 0.5, hkl[2] + 0.5]);
                mid.push(model.sample(m));
            }
        }
    }
    let show = |label: &str, v: &mut Vec<f32>| {
        v.sort_by(f32::total_cmp);
        let q = |f: f64| v[((v.len() - 1) as f64 * f) as usize];
        let mean = v.iter().map(|&x| f64::from(x)).sum::<f64>() / v.len() as f64;
        println!(
            "{label}: n {} mean {mean:.4} p10 {:.4} p50 {:.4} p90 {:.4}",
            v.len(),
            q(0.1),
            q(0.5),
            q(0.9)
        );
    };
    println!("model voxel {}, d_min {d_min}", model.step());
    show("lattice points", &mut centre);
    show("0.003 Å⁻¹ off", &mut near);
    show("cell centres (h+½)", &mut mid);
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("emc_model_floor: {error}");
        std::process::exit(1);
    }
}
