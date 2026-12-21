//! Determine rotation symmetry and rewrite the full integrated pair.
mod absence;
mod report;
mod score;
mod terminal;
use crate::params::symmetry::Params;
use dx2rs::ExperimentList;
use phil_rs::Auto;
use quicken_index::{lattice::*, linalg::*};
use quicken_reflection::{Column, ReflectionTable, flags, refl};
use rayon::prelude::*;
use score::Point;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};
use tracing::info;

fn basis(c: &Value) -> Result<M3, String> {
    let mut m = [[0.; 3]; 3];
    for (r, name) in m
        .iter_mut()
        .zip(["real_space_a", "real_space_b", "real_space_c"])
    {
        *r = serde_json::from_value(c[name].clone()).map_err(|e| e.to_string())?;
    }
    Ok(m)
}

fn update(c: &mut Value, s: &Setting, hall: &str) -> Result<(), String> {
    let b = constrain(basis(c)?, s)?;
    for (r, name) in b
        .iter()
        .zip(["real_space_a", "real_space_b", "real_space_c"])
    {
        c[name] = json!(r);
    }
    let inv = inverse(&matrix(s.cb)).ok_or("singular reindex operator")?;
    if let Some(points) = c["A_at_scan_points"].as_array_mut() {
        for p in points {
            let a: [f64; 9] = serde_json::from_value(p.clone()).map_err(|e| e.to_string())?;
            let m = std::array::from_fn(|i| std::array::from_fn(|j| a[3 * i + j]));
            *p = json!(mat_mul(&m, &inv).as_flattened());
        }
    }
    c["space_group_hall_symbol"] = json!(format!(" {hall}"));
    if let Some(obj) = c.as_object_mut() {
        obj.remove("B_covariance");
        obj.remove("B_covariance_at_scan_points");
    }
    Ok(())
}

fn append(out: &mut ExperimentList, mut list: ExperimentList) {
    for e in &mut list.experiments {
        e.imageset = e.imageset.map(|i| i + out.imagesets.len());
        e.beam = e.beam.map(|i| i + out.beams.len());
        e.crystal = e.crystal.map(|i| i + out.crystals.len());
        e.detector = e.detector.map(|i| i + out.detectors.len());
        e.scan = e.scan.map(|i| i + out.scans.len());
        e.profile = e.profile.map(|i| i + out.profiles.len());
        e.goniometer = e.goniometer.map(|i| i + out.goniometers.len());
    }
    out.history.extend(list.history);
    out.experiments.extend(list.experiments);
    out.imagesets.extend(list.imagesets);
    out.beams.extend(list.beams);
    out.crystals.extend(list.crystals);
    out.detectors.extend(list.detectors);
    out.scans.extend(list.scans);
    out.profiles.extend(list.profiles);
    out.goniometers.extend(list.goniometers);
}

fn reflections(
    paths: &[PathBuf],
    out: &ExperimentList,
    settings: &[Setting],
    dest: &Path,
) -> Result<(), String> {
    let ids: BTreeMap<_, _> = out
        .experiments
        .iter()
        .enumerate()
        .map(|(i, e)| (i as u64, e.identifier.clone()))
        .collect();
    let readers = paths
        .iter()
        .map(|p| refl::TableReader::open(p, |_| true).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let total = readers.iter().map(|r| r.nrows()).sum();
    let mut writer = refl::TableWriter::create(dest, total, &ids).map_err(|e| e.to_string())?;
    for reader in readers {
        let mut mapping = BTreeMap::new();
        for (&id, name) in &reader.identifiers {
            let (&i, _) = ids
                .iter()
                .find(|(_, s)| *s == name)
                .ok_or("unknown identifier")?;
            mapping.insert(id as i32, i as i32);
        }
        let names: Vec<_> = reader.names().collect();
        let block = reader.aligned_rows(262144).max(1);
        for start in (0..reader.nrows()).step_by(block) {
            let end = (start + block).min(reader.nrows());
            let cols = names
                .par_iter()
                .map(|&name| {
                    reader
                        .read(name, start..end)
                        .map(|c| (name, c))
                        .map_err(|e| e.to_string())
                })
                .collect::<Result<Vec<_>, _>>()?;
            let mut table = ReflectionTable::new();
            for (name, col) in cols {
                table.insert(name, col)?;
            }
            let Some(Column::Int(mut numbers)) = table.remove("id") else {
                return Err("missing id".into());
            };
            for n in &mut numbers {
                *n = *mapping.get(n).ok_or("unknown reflection id")?;
            }
            let Some(Column::MillerIndex(mut hkl)) = table.remove("miller_index") else {
                return Err("missing miller_index".into());
            };
            hkl.par_iter_mut()
                .zip(&numbers)
                .for_each(|(h, &i)| *h = apply(settings[i as usize].cb, *h));
            table.insert("miller_index", Column::MillerIndex(hkl))?;
            if paths.len() > 1 && table.get("imageset_id").is_some() {
                table.insert(
                    "imageset_id",
                    Column::Int(
                        numbers
                            .iter()
                            .map(|&i| {
                                out.experiments[i as usize].imageset.unwrap_or(i as usize) as i32
                            })
                            .collect(),
                    ),
                )?;
            }
            table.insert("id", Column::Int(numbers))?;
            writer.append(&table).map_err(|e| e.to_string())?;
        }
    }
    writer.finish().map_err(|e| e.to_string())
}

pub fn run(
    p: &Params,
    files: &[PathBuf],
    threads: Option<usize>,
    color: clap::ColorChoice,
) -> Result<(), String> {
    let count = threads.or(match p.nproc {
        Auto::Value(n) => Some(n),
        Auto::Auto => None,
    });
    let mut pool = rayon::ThreadPoolBuilder::new();
    if let Some(n) = count {
        pool = pool.num_threads(n);
    }
    pool.build()
        .map_err(|e| e.to_string())?
        .install(|| process(p, files, color))
}
fn process(p: &Params, files: &[PathBuf], color: clap::ColorChoice) -> Result<(), String> {
    if files.is_empty() || !files.len().is_multiple_of(2) {
        return Err("symmetry requires integrated .expt/.refl pairs".into());
    }
    let o = &p.output;
    let mut outputs = vec![&o.experiments, &o.reflections];
    outputs.extend([&o.log, &o.html, &o.json].into_iter().flatten());
    let mut taken = std::collections::HashSet::new();
    for path in files
        .iter()
        .map(PathBuf::as_path)
        .chain(outputs.iter().map(Path::new))
    {
        let resolved = match path.canonicalize() {
            Ok(real) => real,
            Err(_) => {
                let parent = path
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(Path::new("."));
                parent
                    .canonicalize()
                    .map_err(|e| format!("{}: {e}", parent.display()))?
                    .join(path.file_name().ok_or("empty output filename")?)
            }
        };
        if !taken.insert(resolved) {
            return Err(format!(
                "duplicate symmetry input or output path {}",
                path.display()
            ));
        }
    }
    let mut lists = vec![];
    let mut paths = vec![];
    let mut groups = vec![];
    for pair in files.as_chunks::<2>().0 {
        let list = dx2rs::serialize::read(&pair[0]).map_err(|e| e.to_string())?;
        for e in &list.experiments {
            let scan = e
                .scan
                .and_then(|i| list.scans.get(i))
                .ok_or("expected rotation data")?;
            if scan.oscillation_width() == 0. || e.scaling_model.is_some() {
                return Err("expected unscaled rotation data".into());
            }
            let crystal = e
                .crystal
                .and_then(|i| list.crystals.get(i))
                .ok_or("missing crystal")?;
            if crystal["space_group_hall_symbol"].as_str().map(str::trim) != Some("P 1") {
                return Err("symmetry currently requires primitive P1 integrated inputs".into());
            }
            groups.push(candidates(basis(crystal)?)?);
        }
        lists.push(list);
        paths.push(pair[1].clone());
    }
    let first = groups.first().ok_or("no experiments")?;
    let (data, sweeps) = quicken::scaling::rotation::input::prepare_symmetry(&lists, &paths)?;
    let mut out = ExperimentList::default();
    for list in lists {
        append(&mut out, list);
    }
    let bases = out
        .experiments
        .iter()
        .map(|e| basis(&out.crystals[e.crystal.unwrap()]))
        .collect::<Result<Vec<_>, _>>()?;
    let reduced = bases
        .iter()
        .copied()
        .map(minimum)
        .collect::<Result<Vec<_>, _>>()?;
    let reference = cell(mat_mul(&matrix(first[0].cb), &bases[0]));
    let mut align = vec![];
    for (i, g) in groups.iter().enumerate() {
        let c = cell(mat_mul(&matrix(g[0].cb), &bases[i]));
        if g[0].hall != first[0].hall
            || (0..6)
                .any(|k| (c[k] - reference[k]).abs() > if k < 3 { 0.05 * reference[k] } else { 2. })
        {
            return Err(format!("incompatible unit cell in sweep {}", i + 1));
        }
        align.push(compose(reduced[0], integer_product(first[0].cb, g[0].cb)?));
    }
    let mut points = vec![];
    for (j, (dataset, sweep)) in data.datasets.iter().zip(&sweeps).enumerate() {
        let exp = &out.experiments[j];
        let scan = &out.scans[exp.scan.unwrap()];
        let ranges: Option<Vec<[i64; 2]>> = scan
            .valid_image_ranges
            .get(&exp.identifier)
            .map(|r| serde_json::from_value(r.clone()))
            .transpose()
            .map_err(|e| format!("invalid image ranges: {e}"))?;
        let max_z = (360.0 / sweep.osc[1].abs()).ceil();
        let in_range = |z: f64| match &ranges {
            Some(ranges) if ranges.as_slice() != [scan.image_range] => ranges
                .iter()
                .any(|&[a, b]| z >= (a - 1) as f64 && z < b as f64),
            _ => max_z >= scan.num_images() as f64 || z <= max_z,
        };
        let flag = if sweep.profile.is_empty() {
            flags::INTEGRATED_SUM
        } else {
            flags::INTEGRATED_PRF
        };
        let rows: Vec<_> = dataset
            .observations
            .par_iter()
            .enumerate()
            .filter(|(i, x)| {
                x.flags & flag != 0
                    && x.partiality >= p.partiality_threshold
                    && x.variance > 0.
                    && x.intensity.is_finite()
                    && in_range(sweep.z[*i])
            })
            .map(|(_, x)| Point {
                h: apply(align[j], x.hkl),
                i: x.intensity,
                var: x.variance,
                d: x.d,
            })
            .collect();
        if rows.is_empty() {
            return Err(format!("no reflections after filtering sweep {}", j + 1));
        }
        points.push(rows);
    }
    drop(data);
    drop(sweeps);
    let (winner, limit, mut report) = score::rank(
        &points,
        first,
        p,
        cell(mat_mul(&matrix(reduced[0]), &bases[0])),
    )?;
    let selected = &first[winner];
    let cb = compose(selected.cb, integer_product(reduced[0], ONE)?);
    let hall = if p.systematic_absences.check {
        absence::choose(&selected.hall, &points, cb, limit, &mut report)?
    } else {
        selected.hall.clone()
    };
    drop(points);
    let mut settings = vec![];
    let mut done = BTreeMap::new();
    for (i, e) in out.experiments.iter().enumerate() {
        let mut s = selected.clone();
        s.cb = compose(cb, align[i]);
        let change = compose(align[i], integer_product(reduced[i], ONE)?);
        let back = integer_product(change, ONE)?;
        for r in &mut s.ops {
            *r = compose(back, compose(*r, change));
        }
        let ci = e.crystal.unwrap();
        if done.insert(ci, s.cb).is_none() {
            update(&mut out.crystals[ci], &s, &hall)?;
        }
        settings.push(s);
    }
    report["cb_op_inp_min"] = json!(
        align
            .iter()
            .map(|&op| report::triplet(op, false))
            .collect::<Vec<_>>()
    );
    report["input_to_best"] = json!(settings.iter().map(|s| s.cb).collect::<Vec<_>>());
    report["space_group_hall_symbol"] = json!(hall);
    let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    let cells = out
        .experiments
        .iter()
        .map(|e| basis(&out.crystals[e.crystal.unwrap()]).map(cell))
        .collect::<Result<Vec<_>, _>>()?;
    let summary = terminal::render(
        &report,
        &settings,
        &cells,
        p.systematic_absences.check,
        crate::help_width(),
    );
    reflections(&paths, &out, &settings, Path::new(&o.reflections))?;
    dx2rs::serialize::history::append(&mut out.history, "quicken.symmetry", crate::VERSION);
    dx2rs::serialize::to_writer(
        &out,
        std::fs::File::create(&o.experiments).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let write = |name: &Option<String>, contents: &str| -> Result<(), String> {
        if let Some(path) = name {
            std::fs::write(path, contents).map_err(|e| e.to_string())?;
        }
        Ok(())
    };
    info!("Wrote {} and {}", o.experiments, o.reflections);
    write(&o.json, &text)?;
    write(&o.log, &format!("Selected Hall symbol {hall}\n{text}\n"))?;
    write(&o.html, &report::html(&report))?;
    super::terminal::print(&summary, color)
}

/// C^-1 D must map integral indices to integral indices.
fn integer_product(c: Operator, d: Operator) -> Result<Operator, String> {
    let x = mat_mul(&inverse(&matrix(c)).ok_or("singular operator")?, &matrix(d));
    if x.iter().flatten().any(|v| (v - v.round()).abs() > 1e-9) {
        return Err("nonintegral basis transformation".into());
    }
    Ok(std::array::from_fn(|i| x[i / 3][i % 3].round() as i32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primitive_conversion_rejects_fractional_indices() {
        let centred = [1, 1, 0, -1, 1, 0, 0, 0, 1];
        assert!(integer_product(centred, ONE).is_err());
        assert_eq!(integer_product(centred, centred).unwrap(), ONE);
    }

    #[test]
    fn preserve_scan_point_scattering() {
        let b = [[40., 0., 0.], [0., 55., 0.], [0., 0., 65.]];
        let mut c = json!({"real_space_a":b[0],"real_space_b":b[1],"real_space_c":b[2],
                         "B_covariance":[0.],"A_at_scan_points":[inverse(&b).unwrap().as_flattened()]});
        let mut s = candidates(b).unwrap().remove(0);
        s.cb = [0, 1, 0, 0, 0, 1, 1, 0, 0];
        update(&mut c, &s, "P 2 2").unwrap();
        assert!(c.get("B_covariance").is_none());
        let a: [f64; 9] = serde_json::from_value(c["A_at_scan_points"][0].clone()).unwrap();
        let h = [3, 4, 5];
        let new = mat_vec(
            &[
                a[0..3].try_into().unwrap(),
                a[3..6].try_into().unwrap(),
                a[6..9].try_into().unwrap(),
            ],
            apply(s.cb, h).map(f64::from),
        );
        let old = mat_vec(&inverse(&b).unwrap(), h.map(f64::from));
        assert!(norm(sub(old, new)) < 1e-14);
    }
}
