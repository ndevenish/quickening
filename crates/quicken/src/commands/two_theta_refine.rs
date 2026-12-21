//! Refine a rotation cell while preserving the original experimental models.
use super::CommandResult;
use crate::params::two_theta_refine::Params;
use serde_json::{Value, json};
use std::{fs, path::PathBuf};

pub fn run(p: &Params, inputs: &[PathBuf], color: clap::ColorChoice) -> CommandResult {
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
    super::terminal::print(&render(&fit, p, crate::help_width()), color)
}

/// Compare rounded display strings so hidden precision never affects emphasis.
fn changed_digits(before: f64, after: f64, digits: usize) -> String {
    use super::terminal::{BOLD, RESET};
    let initial = format!("{before:.digits$}");
    let refined = format!("{after:.digits$}");
    let padding = " ".repeat(15usize.saturating_sub(refined.len()));
    let Some(first) = initial
        .bytes()
        .zip(refined.bytes())
        .position(|(a, b)| a != b)
    else {
        return format!("{padding}{refined}");
    };
    let start = if initial.split('.').next() == refined.split('.').next() {
        first
    } else {
        0
    };
    let (prefix, suffix) = refined.split_at(start);
    format!("{padding}{prefix}{BOLD}{suffix}{RESET}")
}

fn render(fit: &quicken::merging::two_theta::Fit, p: &Params, width: usize) -> String {
    use super::terminal::*;
    use std::fmt::Write;
    let mut out = String::new();
    let width = width.clamp(48, 96);
    let compact = width < 68;
    heading(&mut out, "Two-theta refinement", width);
    writeln!(
        out,
        "  {BOLD}{}{RESET}   ·   {} reflections",
        fit.space_group, fit.reflections
    )
    .unwrap();
    writeln!(
        out,
        "  2θ RMSD   {:.7}° → {GREEN}{:.7}°{RESET}",
        fit.rmsd_history_rad[0].to_degrees(),
        fit.rmsd_rad.to_degrees()
    )
    .unwrap();
    if !compact {
        let steps = fit.rmsd_history_rad.len() - 1;
        writeln!(
            out,
            "  Converged after {steps} {}",
            if steps == 1 { "step" } else { "steps" }
        )
        .unwrap();
    }
    heading(&mut out, "Unit cell", width);
    let mut header = format!("  {:<8}", "Metric");
    if !compact {
        header.push_str(&format!("{:>15}", "Initial"));
    }
    header.push_str(&format!("{:>15}{:>12}", "Refined", "σ"));
    if !compact {
        header.push_str(&format!("{:>14}", "Δ"));
    }
    writeln!(out, "{BOLD}{header}{RESET}").unwrap();
    for (i, name) in [
        "a (Å)", "b (Å)", "c (Å)", "α (°)", "β (°)", "γ (°)", "V (Å³)",
    ]
    .iter()
    .enumerate()
    {
        let (before, after, sd, digits) = if i == 6 {
            (fit.initial_volume, fit.volume, fit.volume_sd, 2)
        } else {
            (fit.initial_cell[i], fit.cell[i], fit.cell_sd[i], 5)
        };
        write!(out, "  {name:<8}").unwrap();
        if !compact {
            write!(out, "{before:>15.digits$}").unwrap();
        }
        out.push_str(&changed_digits(before, after, digits));
        let precision = if i == 6 { 2 } else { 6 };
        let sigma = if sd < 1e-10 {
            "—".to_string()
        } else {
            format!("{sd:.precision$}")
        };
        write!(out, "{sigma:>12}").unwrap();
        if !compact {
            let delta = after - before;
            let change = if delta.abs() < 1e-9 {
                "—".to_string()
            } else {
                format!("{delta:+.digits$}")
            };
            write!(out, "{change:>14}").unwrap();
        }
        out.push('\n');
    }
    writeln!(out, "\n  {CYAN}Saved{RESET}  {}", p.output.experiments).unwrap();
    if let Some(path) = &p.output.json {
        writeln!(out, "         {path}").unwrap();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::two_theta_refine::MASTER;

    #[test]
    fn highlight_displayed_changes() {
        use super::super::terminal::{BOLD, RESET};
        assert_eq!(
            changed_digits(12.3456, 12.3496, 4).trim_start(),
            format!("12.34{BOLD}96{RESET}")
        );
        assert_eq!(
            changed_digits(12.3456, 12.7458, 4).trim_start(),
            format!("12.{BOLD}7458{RESET}")
        );
        assert_eq!(
            changed_digits(12.3456, 12.34561, 4),
            format!("{:>15}", "12.3456")
        );
        assert_eq!(
            changed_digits(99.994, 99.996, 2).trim_start(),
            format!("{BOLD}100.00{RESET}")
        );
        assert_eq!(
            changed_digits(103.41866, 103.63032, 5).trim_start(),
            format!("103.{BOLD}63032{RESET}")
        );
    }

    #[test]
    fn report_shows_degrees_and_preserves_uncertainties_at_narrow_widths() {
        let p = Params::from_value(&MASTER.resolve(&[], &[]).unwrap().value).unwrap();
        let fit = quicken::merging::two_theta::Fit {
            space_group: "P 2 2 2".into(),
            initial_cell: [60., 80., 100., 90., 90., 90.],
            cell: [60.1, 80., 100., 90., 90., 90.],
            cell_sd: [0.001, 0.002, 0.003, 0., 0., 0.],
            initial_volume: 480000.,
            volume: 480800.,
            volume_sd: 12.0,
            reflections: 300,
            rmsd_history_rad: vec![0.1_f64.to_radians(), 0.01_f64.to_radians()],
            rmsd_rad: 0.01_f64.to_radians(),
        };
        for width in [48, 80] {
            let out = render(&fit, &p, width);
            assert!(out.contains("\x1b[1m") && !out.contains("\x1b[1;37m"));
            assert!(out.contains("0.1000000° →") && out.contains("0.0100000°"));
            assert!(out.contains("0.001000") && out.contains("480800.00"));
            assert_eq!(out.contains("+0.10000"), width == 80);
            assert!(out.contains("refined_cell.expt"));
        }
    }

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
            assert!(
                run(&p, &inputs, clap::ColorChoice::Never)
                    .unwrap_err()
                    .contains("expected one .expt")
            );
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
        run(
            &p,
            &[root.join("scaled.refl"), input.clone()],
            clap::ColorChoice::Never,
        )
        .unwrap();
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
