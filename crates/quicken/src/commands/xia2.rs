//! `quicken xia2`: rotation sweeps from images to merged intensities in one command,
//! every stage run in process (docs/quicken-xia2-plan.md).
//!
//! Each stage runs in its own directory under the current one, with its parameters
//! resolved against its own PHIL master exactly as on its command line, so any stage
//! can be inspected or re-run with quicken or DIALS from the files it left. The stage
//! parameters are those xia2 passes (docs/dials-xia2.md, from the like-for-like
//! baseline's logs, docs/quicken-xia2-parity.md).

use std::path::{Path, PathBuf};
use std::time::Instant;

use phil_rs::Auto;
use serde_json::{Value, json};
use tracing::info;

use super::CommandResult;
use crate::params::{self, Master, xia2::Params};

/// The stages run so far, with their wall time and peak RSS.
struct Run {
    root: PathBuf,
    stages: Vec<Value>,
}

impl Run {
    /// Run `f` in the stage's directory `root/name`, recording its time and peak RSS.
    fn stage(&mut self, name: &str, f: impl FnOnce() -> CommandResult) -> Result<PathBuf, String> {
        let dir = self.root.join(name);
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        info!("Stage {name}, in {}", dir.display());
        reset_peak_rss();
        let started = Instant::now();
        std::env::set_current_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let result = f();
        std::env::set_current_dir(&self.root).map_err(|e| e.to_string())?;
        let seconds = started.elapsed().as_secs_f64();
        let peak = peak_rss_bytes();
        info!(
            "Stage {name}: {seconds:.1} s{}",
            peak.map_or(String::new(), |b| format!(
                ", peak RSS {:.2} GB",
                b as f64 / 1e9
            ))
        );
        self.stages.push(json!({
            "stage": name,
            "seconds": seconds,
            "peak_rss_bytes": peak,
            "ok": result.is_ok(),
        }));
        result.map_err(|e| format!("stage {name}: {e}"))?;
        Ok(dir)
    }
}

/// Resolve `assignments` against `master`, as the stage's command line would.
fn resolve(master: Master, assignments: &[String]) -> Result<phil_rs::Value, String> {
    master
        .resolve(&[], assignments)
        .map(|r| r.value)
        .map_err(|e| e.0)
}

/// Linux: reset the process's peak RSS (`VmHWM`), so each stage reports its own.
fn reset_peak_rss() {
    #[cfg(target_os = "linux")]
    let _ = std::fs::write("/proc/self/clear_refs", "5");
}

/// Linux: the peak RSS since the last [`reset_peak_rss`].
fn peak_rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

/// xia2's refinement schedule (docs/dials-xia2.md, Refine): static, then
/// scan-varying above 5° of rotation, both with 100 reflections per degree, the
/// smoother interval 36° or half the range below that.
fn refine_assignments(scan_varying: bool, range_deg: f64) -> Vec<String> {
    let mut a = vec![
        format!(
            "refinement.parameterisation.scan_varying={}",
            if scan_varying { "True" } else { "False" }
        ),
        "refinement.reflections.reflections_per_degree=100".to_string(),
    ];
    if scan_varying {
        let width = if range_deg < 36.0 {
            range_deg / 2.0
        } else {
            36.0
        };
        a.push(format!(
            "refinement.parameterisation.interval_width_degrees={width}"
        ));
    }
    a
}

/// Overall and outer-shell table 1 from a merge `output.json`.
fn table_1(merge_json: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(merge_json)
        .map_err(|e| format!("{}: {e}", merge_json.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let (_, d) = v
        .as_object()
        .and_then(|o| o.iter().find(|(_, d)| d.get("merging_stats").is_some()))
        .ok_or("no merging statistics in the merge output")?;
    // `overall` is a record; the shells are column arrays, low resolution first.
    let stats = &d["merging_stats"];
    let keys = [
        "cc_one_half",
        "completeness",
        "multiplicity",
        "i_over_sigma_mean",
        "r_pim",
        "n_obs",
        "n_uniq",
    ];
    let pick = |get: &dyn Fn(&str) -> Value| {
        let mut out = serde_json::Map::new();
        let a = get("d_star_sq_min").as_f64();
        let b = get("d_star_sq_max").as_f64();
        if let (Some(a), Some(b)) = (a, b) {
            out.insert("d_min".into(), json!(1.0 / a.max(b).sqrt()));
            out.insert("d_max".into(), json!(1.0 / a.min(b).sqrt()));
        }
        for k in keys {
            out.insert(k.into(), get(k));
        }
        Value::Object(out)
    };
    let n = stats["cc_one_half"]
        .as_array()
        .map_or(0, Vec::len)
        .checked_sub(1)
        .ok_or("no resolution shells in the merge output")?;
    let overall = pick(&|k: &str| stats["overall"][k].clone());
    let outer = pick(&|k: &str| stats[k][n].clone());
    Ok(json!({"overall": overall, "outer": outer}))
}

/// The CC½ = 0.3 limit a merge `output.json` reports.
fn resolution_of(merge_json: &Path) -> Result<f64, String> {
    let text = std::fs::read_to_string(merge_json)
        .map_err(|e| format!("{}: {e}", merge_json.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    v.as_object()
        .and_then(|o| {
            o.values()
                .find_map(|d| d["quicken"]["resolution"]["d_min"].as_f64())
        })
        .or_else(|| {
            v.as_object()
                .and_then(|o| o.values().find_map(|d| d["resolution"]["d_min"].as_f64()))
        })
        .ok_or_else(|| {
            format!(
                "{}: no CC½ resolution estimate (the fit failed); give d_min",
                merge_json.display()
            )
        })
}

pub fn run(p: &Params, inputs: &[PathBuf], nproc: Option<usize>) -> CommandResult {
    let started = Instant::now();
    for (set, what) in [
        (p.space_group.is_some(), "space_group"),
        (p.unit_cell.is_some(), "unit_cell"),
        (p.remove_blanks, "remove_blanks=True"),
    ] {
        if set {
            return Err(format!(
                "Not implemented: quicken xia2 does not support {what} yet"
            ));
        }
    }
    let images: Vec<PathBuf> = p
        .image
        .iter()
        .map(PathBuf::from)
        .chain(inputs.iter().cloned())
        .map(|f| std::path::absolute(&f).map_err(|e| format!("{}: {e}", f.display())))
        .collect::<Result<_, _>>()?;
    if images.is_empty() {
        return Err("give the images: image=<master file or first image>".into());
    }
    let nproc = nproc.or(match p.nproc {
        Auto::Value(n) => Some(n),
        Auto::Auto => None,
    });
    let root = std::env::current_dir().map_err(|e| e.to_string())?;
    let mut run = Run {
        root: root.clone(),
        stages: Vec::new(),
    };
    let none: &[String] = &[];

    let import = run.stage("import", || {
        let ip = params::import::Params::from_value(&resolve(params::import::MASTER, none)?)
            .map_err(|e| e.0)?;
        super::import::run(&ip, &images)
    })?;
    let imported = import.join("imported.expt");
    let list = dx2rs::serialize::read(&imported).map_err(|e| e.to_string())?;
    let [experiment] = &list.experiments[..] else {
        return Err(format!(
            "Not implemented: quicken xia2 processes one sweep so far, the images make {}",
            list.experiments.len()
        ));
    };
    let scan = list
        .scan(experiment)
        .filter(|s| s.oscillation_width() > 0.0)
        .ok_or("Not implemented: quicken xia2 processes rotation sweeps only")?;
    let range_deg = scan.oscillation_width() * scan.num_images() as f64;

    let spots = run.stage("find_spots", || {
        let fp = params::find_spots::Params::from_value(&resolve(
            params::find_spots::MASTER,
            // Rotation integration takes the strong spots' shoeboxes, which DIALS
            // writes by default and quicken on request.
            &[
                "spotfinder.threshold.dispersion.min_local=0".into(),
                "output.shoeboxes=True".into(),
            ],
        )?)
        .map_err(|e| e.0)?;
        super::find_spots::run(&fp, std::slice::from_ref(&imported), nproc)
    })?;
    let strong = spots.join("strong.refl");

    let mut beam_report = None;
    let index = run.stage("index", || {
        let v = resolve(super::refinement::ROTATION_INDEX, none)?;
        let inputs = [imported.clone(), strong.clone()];
        if let Some(why) = super::rotation_index::unsupported(&v, &inputs) {
            return Err(format!(
                "Not implemented: native rotation indexing does not support {why}"
            ));
        }
        if p.trust_beam_centre {
            return super::rotation_index::run(&v, &inputs, nproc);
        }
        let params = params::search_beam_position::Params::from_value(&resolve(
            params::search_beam_position::MASTER,
            none,
        )?)
        .map_err(|e| e.0)?;
        let result = super::rotation_index::run_checked(
            &v,
            &inputs,
            nproc,
            Some((&params, &mut beam_report)),
        );
        if let Some(report) = &beam_report {
            std::fs::write(
                "beam.json",
                serde_json::to_string_pretty(report).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
        }
        result
    })?;

    let refine = |run: &mut Run, name: &str, from: &Path, varying: bool| {
        run.stage(name, || {
            let v = resolve(
                super::refinement::MASTER,
                &refine_assignments(varying, range_deg),
            )?;
            let stem = if from.ends_with("index") {
                "indexed"
            } else {
                "refined"
            };
            let inputs = [
                from.join(format!("{stem}.expt")),
                from.join(format!("{stem}.refl")),
            ];
            if let Some(why) = super::static_refine::unsupported(&v, &inputs) {
                return Err(format!(
                    "Not implemented: native refinement does not support {why}"
                ));
            }
            super::static_refine::run(&inputs, &v, nproc)
        })
    };
    let mut refined = refine(&mut run, "refine_static", &index, false)?;
    if range_deg > 5.0 {
        refined = refine(&mut run, "refine", &refined, true)?;
    }

    let integrated = run.stage("integrate", || {
        let ip = params::integrate::Params::from_value(&resolve(params::integrate::MASTER, none)?)
            .map_err(|e| e.0)?;
        super::integrate::run(
            &ip,
            &[refined.join("refined.expt"), refined.join("refined.refl")],
            nproc,
        )
    })?;

    let symmetry = run.stage("symmetry", || {
        let sp = params::symmetry::Params::from_value(&resolve(params::symmetry::MASTER, none)?)
            .map_err(|e| e.0)?;
        super::symmetry::run(
            &sp,
            &[
                integrated.join("integrated.expt"),
                integrated.join("integrated.refl"),
            ],
            nproc,
            clap::ColorChoice::Never,
        )
    })?;
    let symmetrized = [
        symmetry.join("symmetrized.expt"),
        symmetry.join("symmetrized.refl"),
    ];

    let scale = |run: &mut Run, name: &str, d_min: Option<f64>| {
        run.stage(name, || {
            let a: Vec<String> = d_min.map(|d| format!("d_min={d}")).into_iter().collect();
            let sp = params::scale::Params::from_value(&resolve(params::scale::MASTER, &a)?)
                .map_err(|e| e.0)?;
            super::scale::run(&sp, &symmetrized, nproc)
        })
    };
    let merge = |run: &mut Run, name: &str, from: &Path, assignments: &[String]| {
        run.stage(name, || {
            let mp =
                params::merge::Params::from_value(&resolve(params::merge::MASTER, assignments)?)
                    .map_err(|e| e.0)?;
            super::merge::run(
                &mp,
                &[from.join("scaled.expt"), from.join("scaled.refl")],
                nproc,
            )
        })
    };

    // xia2's resolution step (plan §2.3): scale, estimate the CC½ = 0.3 limit on 100
    // shells, then scale again with that d_min. A user d_min skips the estimate.
    let (d_min, estimate) = match p.d_min {
        Some(d) => (d, None),
        None => {
            let first = scale(&mut run, "scale_first", None)?;
            let est = merge(
                &mut run,
                "resolution",
                &first,
                &[
                    "merging.n_bins=100".into(),
                    "output.mtz=None".into(),
                    "output.json=resolution.json".into(),
                    "r_free_flags.generate=False".into(),
                    "truncate=False".into(),
                ],
            )?;
            let d = resolution_of(&est.join("resolution.json"))?;
            info!("Resolution limit from CC½ = 0.3: {d:.2} Å");
            (d, Some(d))
        }
    };
    // xia2 passes the limit as dials.estimate_resolution prints it, to 2 decimals.
    let d_min = (d_min * 100.0).round() / 100.0;
    let scaled = scale(&mut run, "scale", Some(d_min))?;
    let summary = crystal_summary(&scaled.join("scaled.expt"))?;
    let mut refinement = None;
    run.stage("two_theta_refine", || {
        let fit = quicken::merging::two_theta::refine(&scaled, summary.2, &summary.1)?;
        std::fs::write(
            "cell.json",
            serde_json::to_vec_pretty(&fit).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        refinement = Some(fit);
        Ok(())
    })?;
    let fit = refinement.ok_or("missing two-theta fit")?;
    let cell = fit.cell.map(|v| v.to_string()).join(",");
    let merged = merge(
        &mut run,
        "merge",
        &scaled,
        &[
            "output.json=merge.json".into(),
            format!("d_min={d_min}"),
            format!("best_unit_cell={cell}"),
        ],
    )?;
    let data_files = root.join("DataFiles");
    std::fs::create_dir_all(&data_files).map_err(|e| e.to_string())?;
    std::fs::copy(merged.join("merged.mtz"), data_files.join("merged.mtz"))
        .map_err(|e| format!("copying merged.mtz: {e}"))?;

    let table = table_1(&merged.join("merge.json"))?;
    let report = json!({
        "version": crate::VERSION,
        "images": images,
        "sweep": {"images": scan.num_images(), "oscillation_range_deg": range_deg},
        "beam_centre": beam_report,
        "trust_beam_centre": p.trust_beam_centre,
        "space_group": summary.0,
        "space_group_hall": summary.1,
        "unit_cell": fit.cell,
        "two_theta_refine": fit,
        "resolution": {"estimate": estimate, "d_min": d_min, "user": p.d_min},
        "table_1": table,
        // The stages' maximum: resetting the high-water mark per stage also resets
        // what getrusage (and /usr/bin/time) reports at exit.
        "peak_rss_bytes": run.stages.iter().filter_map(|s| s["peak_rss_bytes"].as_u64()).max(),
        "stages": run.stages,
        "seconds": started.elapsed().as_secs_f64(),
    });
    if let Some(path) = &p.output.json {
        std::fs::write(
            root.join(path),
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("{path}: {e}"))?;
    }
    print_summary(&report);
    Ok(())
}

/// The space group (Hermann–Mauguin and Hall) and the median cell of an `.expt`.
fn crystal_summary(path: &Path) -> Result<(String, String, [f64; 6]), String> {
    let s = quicken::merging::crystals::read(path)?;
    let hm =
        quicken_index::symmetry::SpaceGroup::from_name(&format!("hall:{}", s.space_group_hall))?
            .ccp4_symmetry()
            .map_or_else(|| s.space_group_hall.clone(), |c| c.hm);
    Ok((
        hm,
        s.space_group_hall,
        quicken::merging::cell::median_cell(&s.cells),
    ))
}

fn print_summary(r: &Value) {
    let f = |v: &Value, digits: usize| {
        v.as_f64()
            .map_or("-".to_string(), |x| format!("{x:.digits$}"))
    };
    println!("Space group: {}", r["space_group"].as_str().unwrap_or("?"));
    if let Some(c) = r["unit_cell"].as_array() {
        let c: Vec<String> = c.iter().map(|x| f(x, 2)).collect();
        println!("Unit cell: {}", c.join(" "));
    }
    let t = &r["table_1"];
    println!("{:<28}{:>10}{:>10}", "", "Overall", "Outer");
    for (label, key, digits) in [
        ("High resolution limit (Å)", "d_min", 2),
        ("Low resolution limit (Å)", "d_max", 2),
        ("Completeness (%)", "completeness", 1),
        ("Multiplicity", "multiplicity", 1),
        ("I/σ", "i_over_sigma_mean", 1),
        ("CC½", "cc_one_half", 3),
        ("Rpim(I)", "r_pim", 3),
    ] {
        println!(
            "{label:<28}{:>10}{:>10}",
            f(&t["overall"][key], digits),
            f(&t["outer"][key], digits)
        );
    }
    println!(
        "Total time: {} s, peak RSS {} GB",
        f(&r["seconds"], 1),
        r["peak_rss_bytes"]
            .as_f64()
            .map_or("-".into(), |b| format!("{:.1}", b / 1e9))
    );
}

/// Exercise the driver's recovery path on a one-sweep corpus perturbation.
/// Set QUICKEN_BEAM_CASE to the case directory and QUICKEN_BEAM_STRONG to
/// its dataset's strong.refl. The output must be a fresh full indexing.
#[test]
#[ignore = "needs a perturbed real sweep and strong spots"]
fn reindex_after_beam_search() {
    use super::beam_search_file::Confidence;
    use quicken_reflection::{refl, table::Column};
    let case = PathBuf::from(std::env::var_os("QUICKEN_BEAM_CASE").unwrap());
    let strong = PathBuf::from(std::env::var_os("QUICKEN_BEAM_STRONG").unwrap());
    let dir = std::env::temp_dir().join(format!("quicken-beam-test-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let expt = dir.join("indexed.expt");
    let reflections = dir.join("indexed.refl");
    let v = resolve(
        super::refinement::ROTATION_INDEX,
        &[
            format!("output.experiments={}", expt.display()),
            format!("output.reflections={}", reflections.display()),
        ],
    )
    .unwrap();
    let params = params::search_beam_position::Params::from_value(
        &resolve(params::search_beam_position::MASTER, &[]).unwrap(),
    )
    .unwrap();
    let mut report = None;
    super::rotation_index::run_checked(
        &v,
        &[case.join("imported.expt"), strong],
        Some(8),
        Some((&params, &mut report)),
    )
    .unwrap();
    let r = report.unwrap();
    assert!(matches!(
        r.confidence,
        Confidence::Agreed | Confidence::Single
    ));
    assert!(
        dx2rs::serialize::read(&expt).unwrap().experiments[0]
            .crystal
            .is_some()
    );
    let table = refl::read_deferring(&reflections, |name| name == "shoebox")
        .unwrap()
        .0;
    let Some(Column::Int(ids)) = table.get("id") else {
        panic!("missing experiment ids")
    };
    assert_eq!(ids.len(), r.spots);
    assert!(ids.iter().filter(|&&id| id == 0).count() > r.spots_indexed_per_candidate);
    std::fs::remove_dir_all(dir).unwrap();
}
