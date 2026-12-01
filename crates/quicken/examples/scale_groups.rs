//! Emit the symmetry-group checkpoint for tools/parity/compare_scale_groups.py.
//!
//! For every suitable (global) and fit observation, write
//! `[table, pair, row, h_asu, k_asu, l_asu]` where `table` is 0 (global) or 1
//! (fit). Row offsets are relative to the paired reflection file; the checker
//! translates them through `parity_source_row`.

use std::io::{BufWriter, Write};
use std::path::PathBuf;

use quicken::scaling::groups;
use quicken::scaling::prepare_pairs;
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let paths: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    if !paths.len().is_multiple_of(2) {
        return Err("expected alternating .expt and .refl paths".into());
    }
    let pairs: Vec<_> = paths
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| (&p[0], &p[1]))
        .collect();
    let prepared = prepare_pairs(&pairs)?;
    let started = std::time::Instant::now();
    let g = groups::build(&prepared, false)?;
    let grouping_ms = started.elapsed().as_secs_f64() * 1e3;
    let c = &g.counts;
    let mut out = BufWriter::new(std::io::stdout().lock());
    writeln!(
        out,
        "{}",
        json!({
            "files": c.files, "crystals": c.crystals,
            "observations": c.observations, "suitable": c.suitable,
            "fit": c.fit, "groups": c.groups, "fit_groups": c.fit_groups,
            "grouping_ms": grouping_ms,
        })
    )?;
    let mut flat = 0usize;
    for dataset in &prepared.datasets {
        for obs in &dataset.observations {
            let [h, k, l] = g.obs_asu[flat];
            if g.obs_suitable[flat] {
                writeln!(
                    out,
                    "{}",
                    json!([0, obs.source.pair, obs.source.row, h, k, l])
                )?;
            }
            if g.obs_fit[flat] {
                writeln!(
                    out,
                    "{}",
                    json!([1, obs.source.pair, obs.source.row, h, k, l])
                )?;
            }
            flat += 1;
        }
    }
    out.flush()?;
    Ok(())
}
