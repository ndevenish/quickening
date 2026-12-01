//! Emit the preparation checkpoint for tools/parity/compare_scale_prepared.py.

use std::io::{BufWriter, Write};
use std::path::PathBuf;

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
    let mut out = BufWriter::new(std::io::stdout().lock());
    for dataset in prepared.datasets {
        writeln!(
            out,
            "{}",
            json!({
                "identifier": dataset.identifier, "k": dataset.k, "b": dataset.b,
                "warm": dataset.warm,
            })
        )?;
        for row in dataset.observations {
            writeln!(
                out,
                "{}",
                json!([
                    row.source.pair,
                    row.source.row,
                    row.hkl,
                    row.flags,
                    row.intensity,
                    row.variance,
                    row.d,
                    row.inverse_scale,
                    row.suitable(),
                    row.initial_outlier,
                    row.fit(),
                    dataset.combined_partials.get(&row.source.row),
                ])
            )?;
        }
    }
    writeln!(out, "{}", json!({"dropped": prepared.dropped}))?;
    out.flush()?;
    Ok(())
}
