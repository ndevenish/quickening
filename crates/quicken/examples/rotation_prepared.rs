//! Compare the sweeps against rotation_capture.py's first fit.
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
    let layout = quicken::scaling::pipeline::Layout::new(&p);
    if s.len() == 1 {
        selection::select(&mut p, &g, 42)?;
    } else {
        selection::multi(&mut p, &g, &layout, 42)?;
    }
    quicken::scaling::rotation::rounds::reject(&mut p, &g, &layout, [1., 0.02], s.len() > 1)?;
    let mut matches = true;
    for (dataset, sweep) in s.iter().enumerate() {
        let rows = &p.datasets[dataset].observations;
        println!(
            "{} rows {} suitable {} selected {:?} parameters",
            rows.len(),
            rows.iter().filter(|o| o.suitable()).count(),
            rows.iter().filter(|o| o.selected).count(),
            sweep.model.counts()
        );
        let t = refl::read_table(&root.join(format!("fit-0-{dataset}.refl")), |k| {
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
        let mut diff = [0usize; 5];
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
            diff[4] += usize::from(o.outlier != outlier[i]);
            count += 1;
        }
        assert_eq!(count, indices.len());
        println!("dataset {dataset} mismatches (I, V, d, selected, outlier) {diff:?}");
        matches &= diff == [0; 5];
    }
    if !matches {
        return Err("preparation or selection mismatch".into());
    }
    Ok(())
}
