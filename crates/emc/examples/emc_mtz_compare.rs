//! Compare two EMC map MTZ files column by column.
//!
//!   emc_mtz_compare <a.mtz> <b.mtz>
//!
//! For IMEAN: the reflections in both, the correlation, and the largest
//! |a − b| / max(|a|, |b|).

use quicken_emc::{output::correlation, seed::mtz_heights};
use std::path::Path;

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [a, b] = args.as_slice() else {
        return Err("usage: emc_mtz_compare <a.mtz> <b.mtz>".into());
    };
    {
        let a = mtz_heights(Path::new(a), "IMEAN")?;
        let b = mtz_heights(Path::new(b), "IMEAN")?;
        let pairs: Vec<[f64; 2]> = a
            .iter()
            .filter_map(|(hkl, &x)| b.get(hkl).map(|&y| [f64::from(x), f64::from(y)]))
            .collect();
        let worst = pairs
            .iter()
            .map(|&[x, y]| (x - y).abs() / x.abs().max(y.abs()).max(f64::MIN_POSITIVE))
            .fold(0., f64::max);
        println!(
            "IMEAN: {} and {} reflections, {} shared, CC {:.9}, max relative difference {worst:.2e}",
            a.len(),
            b.len(),
            pairs.len(),
            correlation(&pairs).unwrap_or(f64::NAN),
        );
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("emc_mtz_compare: {error}");
        std::process::exit(1);
    }
}
