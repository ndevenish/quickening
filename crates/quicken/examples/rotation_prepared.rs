//! Compare one sweep against rotation_capture.py's first fit.
use quicken::scaling::{
    groups,
    rotation::{input, selection},
};
use quicken_reflection::{Column, refl};
use std::path::PathBuf;
fn main() -> Result<(), String> {
    let root = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("capture directory required")?,
    );
    let list = dx2rs::serialize::read(&root.join("symmetrized.expt")).map_err(|e| e.to_string())?;
    let (mut p, s) = input::prepare(&[list], &[root.join("symmetrized.refl")])?;
    let g = groups::build(&p, false)?;
    let n = selection::select(&mut p, &g, 42)?.len();
    let rows = &p.datasets[0].observations;
    println!(
        "{} rows {} suitable {} groups {:?} parameters",
        rows.len(),
        rows.iter().filter(|o| o.suitable()).count(),
        n,
        s[0].model.counts()
    );
    let t = refl::read_table(&root.join("fit-0-0.refl"), |k| {
        matches!(
            k,
            "capture.outlier"
                | "capture.selected"
                | "capture.row"
                | "intensity"
                | "variance"
                | "xyzobs.px.value"
                | "d"
        )
    })
    .map_err(|e| e.to_string())?;
    let Some(Column::SizeT(indices)) = t.get("capture.row") else {
        return Err("missing row mapping".into());
    };
    let Some(Column::Bool(sel)) = t.get("capture.selected") else {
        return Err("missing selection".into());
    };
    let Some(Column::Bool(outlier)) = t.get("capture.outlier") else {
        return Err("missing outliers".into());
    };
    let mut diff = [0usize; 4];
    let mut count = 0;
    for (i, (r, o)) in rows
        .iter()
        .enumerate()
        .filter(|(_, o)| o.suitable())
        .enumerate()
    {
        assert_eq!(r as u64, indices[i]);
        for (j, (name, x)) in [
            ("intensity", o.intensity),
            ("variance", o.variance),
            ("d", o.d),
        ]
        .into_iter()
        .enumerate()
        {
            let Some(Column::Double(v)) = t.get(name) else {
                return Err(name.into());
            };
            if (x - v[i]).abs() > 1e-10 * (1. + v[i].abs()) {
                diff[j] += 1;
            }
        }
        if (o.selected && !outlier[i]) != sel[i] {
            diff[3] += 1;
        }
        count += 1;
    }
    assert_eq!(count, indices.len());
    assert_eq!(diff, [0; 4]);
    Ok(())
}
