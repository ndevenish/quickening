//! Synthetic merge inputs at full size, for the merge plan's packet 8: a scaled
//! fixture's crystals copied under new identifiers, with noise on the intensities.
//!
//!   merge_synthetic <scaled.expt> <scaled.refl> <out-dir> <copies> [--files K] [--seed S]
//!
//! Writes `<out-dir>/synthetic-{0..K-1}.{expt,refl}`, the copies split as evenly as
//! possible between the K files (default 1: quicken scale writes one `scaled.refl`),
//! and `<out-dir>/synthetic.json` with the recipe. Copy k of crystal c is experiment
//! `k·n + c` of its file's share of copies, identifier `<identifier>-c<k>`. Its rows
//! are the fixture's rows of c, in order, with every merge column copied
//! (`quicken::merging::source::SCALED_COLUMNS`; nothing else is written) and
//! `intensity.scale.value` plus N(0, `intensity.scale.variance`), from a hash of (seed,
//! copy, row). So each crystal's rows stay together and in `id` order, and a
//! reflection merged over all copies is the fixture's mean plus noise of variance
//! 1/Σw: (IMEAN − the fixture's IMEAN) / SIGIMEAN is a standard normal
//! (`tools/parity/compare_merge_synthetic.py`).
//!
//! In the `.expt`, the model lists with one entry per experiment (crystal, profile,
//! scaling model) are copied with the experiments; the others (beams, detectors,
//! scans, imagesets) are shared, as the fixture shares them. Entries are indented,
//! so the file is about as many bytes per experiment as dxtbx writes.
//!
//! Build with `pixi run build --release --example merge_synthetic`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use quicken::merging::source::SCALED_COLUMNS;
use quicken_reflection::refl::{self, TableWriter};
use quicken_reflection::{Column, ReflectionTable};
use serde_json::{Value, json};

/// Copies generated and appended at a time.
const BATCH_COPIES: usize = 8;

fn usage() -> ! {
    eprintln!(
        "usage: merge_synthetic <scaled.expt> <scaled.refl> <out-dir> <copies> [--files K] \
         [--seed S]"
    );
    std::process::exit(2)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut positional = Vec::new();
    let mut files = 1usize;
    let mut seed = 1u64;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--files" => {
                files = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| usage())
            }
            "--seed" => {
                seed = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| usage())
            }
            _ => positional.push(a.clone()),
        }
    }
    let [expt, refl_path, out, copies] = positional.as_slice() else {
        usage()
    };
    let copies: usize = copies.parse().unwrap_or_else(|_| usage());
    if copies == 0 || files == 0 || files > copies {
        eprintln!("need 1 ≤ files ≤ copies");
        std::process::exit(2);
    }
    let out = PathBuf::from(out);
    std::fs::create_dir_all(&out).expect("creating the output directory");
    let start = Instant::now();

    let experiments: Value = serde_json::from_reader(std::io::BufReader::new(
        File::open(expt).expect("the .expt"),
    ))
    .expect("the .expt's JSON");
    let mut tables = refl::read_columns(Path::new(refl_path), |c| SCALED_COLUMNS.contains(&c))
        .expect("the .refl");
    assert_eq!(tables.len(), 1, "one reflection table");
    let table = tables.pop().expect("one table");
    let n_experiments = experiments["experiment"]
        .as_array()
        .expect("an experiment list")
        .len();
    let source = Fixture::new(table, n_experiments);
    eprintln!(
        "{} experiments, {} rows; {copies} copies in {files} file(s)",
        n_experiments,
        source.table.nrows()
    );

    // The copies of each file: as even as possible, the earlier files one more.
    let shares: Vec<std::ops::Range<usize>> = (0..files)
        .map(|f| {
            let at = |f: usize| f * (copies / files) + f.min(copies % files);
            at(f)..at(f + 1)
        })
        .collect();
    std::thread::scope(|scope| {
        for (f, share) in shares.iter().enumerate() {
            let (source, experiments, out) = (&source, &experiments, &out);
            scope.spawn(move || {
                let name = format!("synthetic-{f}");
                write_expt(
                    &out.join(format!("{name}.expt")),
                    experiments,
                    share.clone(),
                );
                source.write(&out.join(format!("{name}.refl")), share.clone(), seed);
                eprintln!(
                    "{name}: copies {share:?} written, {:.0} s",
                    start.elapsed().as_secs_f64()
                );
            });
        }
    });
    let recipe = json!({
        "expt": expt,
        "refl": refl_path,
        "copies": copies,
        "files": files,
        "seed": seed,
        "experiments_per_copy": n_experiments,
        "rows_per_copy": source.table.nrows(),
        "experiments": copies * n_experiments,
        "rows": copies * source.table.nrows(),
        "columns": source.table.columns().map(|(n, _)| n).collect::<Vec<_>>(),
        "wall_s": start.elapsed().as_secs_f64(),
    });
    std::fs::write(
        out.join("synthetic.json"),
        serde_json::to_string_pretty(&recipe).expect("JSON"),
    )
    .expect("writing synthetic.json");
    eprintln!("done in {:.0} s", start.elapsed().as_secs_f64());
}

/// The fixture's merge columns.
struct Fixture {
    table: ReflectionTable,
    n_experiments: usize,
}

impl Fixture {
    fn new(table: ReflectionTable, n_experiments: usize) -> Self {
        for &id in table.identifiers.keys() {
            assert!(
                (id as usize) < n_experiments,
                "experiment id {id} beyond the .expt's {n_experiments}"
            );
        }
        Self {
            table,
            n_experiments,
        }
    }

    /// Write copies `share` to `path`, `BATCH_COPIES` at a time.
    fn write(&self, path: &Path, share: std::ops::Range<usize>, seed: u64) {
        let rows = self.table.nrows();
        let first = share.start;
        let identifiers: BTreeMap<u64, String> = share
            .clone()
            .flat_map(|k| {
                self.table.identifiers.iter().map(move |(&id, name)| {
                    (
                        ((k - first) * self.n_experiments) as u64 + id,
                        format!("{name}-c{k}"),
                    )
                })
            })
            .collect();
        let mut writer = TableWriter::create(path, share.len() * rows, &identifiers)
            .expect("creating the .refl");
        let mut k = share.start;
        while k < share.end {
            let batch = k..(k + BATCH_COPIES).min(share.end);
            writer
                .append(&self.copies(batch.clone(), first, seed))
                .expect("writing the .refl");
            k = batch.end;
        }
        writer.finish().expect("closing the .refl");
    }

    /// Copies `batch` as one table; `first` is the file's first copy.
    fn copies(&self, batch: std::ops::Range<usize>, first: usize, seed: u64) -> ReflectionTable {
        let mut out = ReflectionTable::new();
        let variance = match self.table.get("intensity.scale.variance") {
            Some(Column::Double(v)) => v,
            _ => panic!("no intensity.scale.variance"),
        };
        for (name, column) in self.table.columns() {
            let column =
                match (name, column) {
                    ("id", Column::Int(ids)) => Column::Int(
                        batch
                            .clone()
                            .flat_map(|k| {
                                let offset = ((k - first) * self.n_experiments) as i32;
                                ids.iter().map(move |&id| id + offset)
                            })
                            .collect(),
                    ),
                    ("intensity.scale.value", Column::Double(values)) => Column::Double(
                        batch
                            .clone()
                            .flat_map(|k| {
                                values.iter().zip(variance).enumerate().map(
                                    move |(row, (&i, &v))| {
                                        i + v.max(0.0).sqrt() * normal(seed, k as u64, row as u64)
                                    },
                                )
                            })
                            .collect(),
                    ),
                    (_, column) => {
                        let n = column.len();
                        let rows: Vec<usize> = batch.clone().flat_map(|_| 0..n).collect();
                        column.select(&rows)
                    }
                };
            out.insert(name, column).expect("equal lengths");
        }
        out
    }
}

/// A standard normal deviate from a hash of (seed, copy, row): Box–Muller.
fn normal(seed: u64, copy: u64, row: u64) -> f64 {
    let a = splitmix(seed ^ splitmix(copy ^ splitmix(row)));
    let b = splitmix(a);
    // Uniforms in (0, 1] and [0, 1).
    let u1 = ((a >> 11) + 1) as f64 / (1u64 << 53) as f64;
    let u2 = (b >> 11) as f64 / (1u64 << 53) as f64;
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn splitmix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Write the experiment list of copies `share`, streaming: one copy of each
/// per-experiment model list per copy, the rest as in the fixture.
fn write_expt(path: &Path, experiments: &Value, share: std::ops::Range<usize>) {
    let list = experiments.as_object().expect("an experiment list object");
    let entries = list["experiment"].as_array().expect("experiments");
    let n = entries.len();
    // Model lists referenced from each experiment, one entry per experiment.
    let per_experiment: Vec<&str> = list
        .iter()
        .filter(|(key, value)| {
            *key != "experiment"
                && value.as_array().is_some_and(|a| a.len() == n)
                && entries
                    .iter()
                    .all(|e| e.get(key.as_str()).is_some_and(Value::is_u64))
        })
        .map(|(key, _)| key.as_str())
        .collect();
    let mut w = BufWriter::with_capacity(1 << 22, File::create(path).expect("creating the .expt"));
    let first = share.start;
    write!(w, "{{\"__id__\":\"ExperimentList\",\"experiment\":[").expect("write");
    let mut comma = false;
    for k in share.clone() {
        for e in entries {
            let mut e = e.clone();
            let object = e.as_object_mut().expect("an experiment object");
            if let Some(Value::String(id)) = object.get_mut("identifier") {
                *id = format!("{id}-c{k}");
            }
            for key in &per_experiment {
                let i = object[*key].as_u64().expect("an index");
                object.insert((*key).into(), json!(i as usize + (k - first) * n));
            }
            if comma {
                w.write_all(b",").expect("write");
            }
            comma = true;
            serde_json::to_writer_pretty(&mut w, &e).expect("write");
        }
    }
    w.write_all(b"]").expect("write");
    for (key, value) in list {
        if key == "experiment" || key == "__id__" {
            continue;
        }
        write!(w, ",{}:", serde_json::to_string(key).expect("JSON")).expect("write");
        if per_experiment.contains(&key.as_str()) {
            w.write_all(b"[").expect("write");
            let models = value.as_array().expect("a model list");
            let mut comma = false;
            for _ in share.clone() {
                for m in models {
                    if comma {
                        w.write_all(b",").expect("write");
                    }
                    comma = true;
                    serde_json::to_writer_pretty(&mut w, m).expect("write");
                }
            }
            w.write_all(b"]").expect("write");
        } else {
            serde_json::to_writer(&mut w, value).expect("write");
        }
    }
    w.write_all(b"}").expect("write");
    w.flush().expect("flushing the .expt");
}
