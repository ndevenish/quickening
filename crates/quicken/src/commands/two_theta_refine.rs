//! Refine a rotation cell while preserving the original experimental models.
use super::CommandResult;
use crate::params::two_theta_refine::Params;
use serde_json::{Value, json};
use std::{fs, path::PathBuf};

pub fn run(p: &Params, inputs: &[PathBuf]) -> CommandResult {
    let usage = "expected one .expt and one .refl file";
    let [a, b] = inputs else {
        return Err(usage.into());
    };
    let (expt, refl) = if a.extension().is_some_and(|e| e == "expt") {
        (a, b)
    } else {
        (b, a)
    };
    if !expt.extension().is_some_and(|e| e == "expt")
        || !refl.extension().is_some_and(|e| e == "refl")
    {
        return Err(usage.into());
    }
    if p.output.json.as_ref() == Some(&p.output.experiments) {
        return Err("output paths must differ".into());
    }
    let fit = quicken::merging::two_theta::refine(
        expt,
        refl,
        p.refinement.filter_integrated_centroids,
        p.refinement.partiality_threshold,
    )?;
    let mut models: Value = serde_json::from_slice(&fs::read(expt).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let id = models["experiment"][0]["crystal"]
        .as_u64()
        .ok_or("missing crystal")? as usize;
    let crystal = models["crystal"]
        .get_mut(id)
        .ok_or("invalid crystal index")?;
    crystal["recalculated_unit_cell"] = json!(fit.cell);
    crystal["recalculated_cell_parameter_sd"] = json!(fit.cell_sd);
    crystal["recalculated_cell_volume_sd"] = json!(fit.volume_sd);
    fs::write(
        &p.output.experiments,
        serde_json::to_vec_pretty(&models).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("{}: {e}", p.output.experiments))?;
    if let Some(path) = &p.output.json {
        fs::write(
            path,
            serde_json::to_vec_pretty(&fit).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("{path}: {e}"))?;
    }
    println!(
        "{} reflections, RMSD {:.6} rad",
        fit.reflections, fit.rmsd_rad
    );
    println!(
        "Unit cell: {}",
        fit.cell.map(|x| format!("{x:.6}")).join(" ")
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::two_theta_refine::MASTER;

    #[test]
    fn defaults_and_invalid_inputs() {
        let p = Params::from_value(&MASTER.resolve(&[], &[]).unwrap().value).unwrap();
        assert_eq!(p.output.experiments, "refined_cell.expt");
        assert!(p.output.json.is_none());
        assert!(p.refinement.filter_integrated_centroids);
        assert_eq!(p.refinement.partiality_threshold, 0.4);
        for inputs in [
            vec![],
            vec!["a.expt".into()],
            vec!["a.refl".into(), "b.refl".into()],
        ] {
            assert!(run(&p, &inputs).unwrap_err().contains("expected one .expt"));
        }
    }

    #[test]
    #[ignore = "requires packet 2 scaled outputs and DIALS reference experiments"]
    fn preserve_models_and_write_recalculated_cell() {
        let root = PathBuf::from(std::env::var_os("TWO_THETA_DATA").unwrap()).join("8BXT");
        let dir = std::env::temp_dir().join(format!("quicken-two-theta-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let out = dir.join("test.expt");
        let report = dir.join("test.json");
        let mut p = Params::from_value(&MASTER.resolve(&[], &[]).unwrap().value).unwrap();
        p.output.experiments = out.display().to_string();
        p.output.json = Some(report.display().to_string());
        let input = root.join("scaled.expt");
        run(&p, &[root.join("scaled.refl"), input.clone()]).unwrap();
        let read =
            |path: &PathBuf| serde_json::from_slice::<Value>(&fs::read(path).unwrap()).unwrap();
        let mut result = read(&out);
        let fit = read(&report);
        let crystal = result["crystal"][0].as_object_mut().unwrap();
        for (key, field) in [
            ("recalculated_unit_cell", "cell"),
            ("recalculated_cell_parameter_sd", "cell_sd"),
            ("recalculated_cell_volume_sd", "volume_sd"),
        ] {
            assert_eq!(crystal.remove(key).unwrap(), fit[field]);
        }
        assert_eq!(result, read(&input));
        fs::remove_file(out).unwrap();
        fs::remove_file(report).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}
