//! The read floor of the merge plan's budgets (packet 8): a bare read and decompress
//! of the merge columns of scaled `.refl` files, by the same row blocks, on the same
//! number of threads, and nothing else.
//!
//!   merge_read_floor [--nproc N] [--block-rows R] <scaled.refl>...
//!
//! Reads every column `quicken merge` reads (`quicken::merging::source::SCALED_COLUMNS`
//! that the file has) for rows `[k·R, (k+1)·R)` of each file, through the reader it
//! uses (`quicken_reflection::refl::TableReader`), on N threads taking blocks in
//! turn, and prints one JSON object: rows, decoded bytes, wall seconds, rows per
//! second and peak RSS. R defaults to `merging.block_rows`' default; N to the
//! available cores.
//!
//! Build with `pixi run build --release --example merge_read_floor`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use quicken::merging::source::SCALED_COLUMNS;
use quicken_reflection::Column;
use quicken_reflection::refl::TableReader;
use serde_json::json;

fn usage() -> ! {
    eprintln!("usage: merge_read_floor [--nproc N] [--block-rows R] <scaled.refl>...");
    std::process::exit(2)
}

fn main() {
    let mut threads = std::thread::available_parallelism().map_or(1, usize::from);
    let mut block_rows = 131_072usize;
    let mut paths = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--nproc" => {
                threads = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| usage())
            }
            "--block-rows" => {
                block_rows = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| usage())
            }
            _ => paths.push(PathBuf::from(a)),
        }
    }
    if paths.is_empty() || threads == 0 || block_rows == 0 {
        usage()
    }
    let start = Instant::now();
    let mut rows = 0u64;
    let bytes = AtomicU64::new(0);
    for path in &paths {
        let reader = TableReader::open(path, |c| SCALED_COLUMNS.contains(&c)).expect("the .refl");
        let columns: Vec<&str> = SCALED_COLUMNS
            .iter()
            .copied()
            .filter(|c| reader.has(c))
            .collect();
        let n = reader.nrows();
        rows += n as u64;
        let blocks = n.div_ceil(block_rows);
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..threads.min(blocks.max(1)) {
                scope.spawn(|| {
                    loop {
                        let b = next.fetch_add(1, Ordering::Relaxed);
                        if b >= blocks {
                            break;
                        }
                        let range = b * block_rows..((b + 1) * block_rows).min(n);
                        let mut got = 0u64;
                        for c in &columns {
                            let column = reader.read(c, range.clone()).expect("reading a block");
                            got += decoded_bytes(&column);
                        }
                        bytes.fetch_add(got, Ordering::Relaxed);
                    }
                });
            }
        });
    }
    let wall = start.elapsed().as_secs_f64();
    let out = json!({
        "files": paths.len(),
        "rows": rows,
        "decoded_bytes": bytes.load(Ordering::Relaxed),
        "threads": threads,
        "block_rows": block_rows,
        "wall_s": wall,
        "rows_per_s": rows as f64 / wall,
        "peak_rss_mb": peak_rss_mb(),
    });
    println!("{out}");
}

/// The bytes of a decoded column.
fn decoded_bytes(column: &Column) -> u64 {
    let width = match column {
        Column::Int(_) => 4,
        Column::SizeT(_) | Column::Double(_) => 8,
        Column::Vec3Double(_) => 24,
        Column::Int6(_) => 24,
        Column::MillerIndex(_) => 12,
        Column::Bool(_) => 1,
        Column::Shoebox(_) => 0,
    };
    (width * column.len()) as u64
}

/// The process's peak RSS (Linux `VmHWM`), MB.
fn peak_rss_mb() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / 1024.0)
}
