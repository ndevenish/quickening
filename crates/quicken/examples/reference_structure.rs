//! Read a PDB model as `quicken scale` does for a model reference and print the
//! structure as JSON, for `tools/parity/compare_reference_structure.py`.
//!
//!     reference_structure <model.pdb> [wavelength]

use quicken::reference::pdb;
use serde_json::json;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args
        .first()
        .ok_or("usage: reference_structure <model.pdb> [wavelength]")?;
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut s = pdb::read(&text)?;
    if let Some(w) = args.get(1) {
        let w: f64 = w.parse().map_err(|e| format!("wavelength: {e}"))?;
        pdb::set_inelastic_form_factors(&mut s, w)?;
    }
    let scatterers: Vec<_> = s
        .scatterers
        .iter()
        .map(|a| {
            json!({
                "label": a.label,
                "scattering_type": a.scattering_type,
                "site": a.site,
                "occupancy": a.occupancy,
                "u_iso": a.u_iso,
                "u_star": a.u_star,
                "fp": a.fp,
                "fdp": a.fdp,
                "multiplicity": a.multiplicity,
            })
        })
        .collect();
    let out = json!({
        "cell": s.cell.params,
        "hall": s.hall,
        "scatterers": scatterers,
    });
    println!("{out}");
    Ok(())
}
