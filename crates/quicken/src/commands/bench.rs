//! `quicken bench` (PLAN M4c): time each kernel and whole pipeline runs, and write the
//! results with machine and build details as JSON, so runs on different targets,
//! drivers and backends can be compared (`quicken bench a.json b.json ...`).
//!
//! Kernel timings run on one thread over single frames. Each frame is also checked:
//! the fused kernel must give exactly the staged reference's result.

use std::path::{Path, PathBuf};
use std::time::Instant;

use dx2rs::image::{
    DeclaredType, ImageBuf, ImageError, ImageSource, PixelType, RawChunk, ValueMap,
};
use quicken_codecs::{bitshuffle, bslz4};
use quicken_spotfinder::filter::SpotFilter;
use quicken_spotfinder::measure::DialsFilter;
use quicken_spotfinder::{Dispersion, PixelMask, PoissonLocal, cpu, label, reference};
use serde_json::{Value, json};
use tracing::info;

use super::CommandResult;
use super::screen::{Job, PipelineStats, Progress, run_pipeline};
use crate::params::bench::{self as bp, Params};

/// Bump when the JSON layout changes incompatibly.
const SCHEMA: u32 = 1;

pub fn run(params: &Params, inputs: &[PathBuf], nproc: Option<usize>) -> CommandResult {
    let json_inputs: Vec<&PathBuf> = inputs
        .iter()
        .filter(|p| {
            p.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        })
        .collect();
    if !json_inputs.is_empty() {
        if json_inputs.len() != inputs.len() {
            return Err("compare takes only .json results files".into());
        }
        return compare(&json_inputs);
    }
    let job = match inputs {
        [] => synthetic_job(&params.synthetic)?,
        _ => {
            let list = super::load_experiments(inputs)?;
            let screen = crate::params::screen::MASTER
                .resolve(&[], &[])
                .and_then(|r| crate::params::screen::Params::from_value(&r.value))
                .map_err(|e| e.to_string())?;
            Job::new(&list, &screen)?
        }
    };
    let (h, w) = job.source.shape();
    info!(
        "Benchmarking {}: {} frames of {w}×{h} {:?}",
        job.name,
        job.frames.len(),
        job.source.pixel_type()
    );
    let mut out = json!({
        "schema": SCHEMA,
        "timestamp": dx2rs::serialize::history::iso8601(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs() as i64)
        ),
        "machine": machine(),
        "build": build(),
        "backend": "cpu",
        "simd": "scalar (no SIMD kernels yet)",
        "data": {
            "source": job.name,
            "shape": [h, w],
            "pixel_type": format!("{:?}", job.source.pixel_type()),
            "n_images": job.frames.len(),
        },
    });
    if params.kernels {
        let (kernels, check, bytes) = bench_kernels(&job, params)?;
        out["kernels"] = kernels;
        out["kernel_check"] = check;
        out["data"]["compressed_mb_per_frame"] = json!(bytes / 1e6);
    }
    if params.pipeline {
        out["pipeline"] = bench_pipeline(&job, params, nproc)?;
    }
    let path = params.output.json.clone().unwrap_or_else(|| {
        let host = out["machine"]["hostname"]
            .as_str()
            .unwrap_or("host")
            .to_string();
        let t = out["timestamp"].as_str().unwrap_or("").replace(':', "");
        format!("quicken-bench-{host}-{t}.json")
    });
    std::fs::write(&path, serde_json::to_string_pretty(&out).unwrap() + "\n")
        .map_err(|e| format!("{path}: {e}"))?;
    info!("Wrote {path}");
    Ok(())
}

/// Per-stage timings over frames.
#[derive(Debug, Default)]
struct Timings(Vec<(&'static str, Vec<f64>)>);

impl Timings {
    fn add(&mut self, name: &'static str, secs: f64) {
        match self.0.iter_mut().find(|(n, _)| *n == name) {
            Some((_, v)) => v.push(secs),
            None => self.0.push((name, vec![secs])),
        }
    }

    fn time<T>(&mut self, name: &'static str, f: impl FnOnce() -> T) -> T {
        let t = Instant::now();
        let r = std::hint::black_box(f());
        self.add(name, t.elapsed().as_secs_f64());
        r
    }

    fn to_json(&self, pixels: usize) -> Value {
        Value::Array(
            self.0
                .iter()
                .map(|(name, v)| {
                    let mut s = v.clone();
                    s.sort_by(f64::total_cmp);
                    let median = s[s.len() / 2];
                    let mean = s.iter().sum::<f64>() / s.len() as f64;
                    info!("  {name:<28} {:9.2} ms median", median * 1e3);
                    json!({
                        "name": name,
                        "frames": s.len(),
                        "median_ms": median * 1e3,
                        "min_ms": s[0] * 1e3,
                        "mean_ms": mean * 1e3,
                        "mpix_per_s": pixels as f64 / median / 1e6,
                    })
                })
                .collect(),
        )
    }
}

fn values(buf: &ImageBuf, map: &ValueMap) -> Vec<i32> {
    map.values(buf)
}

fn bench_kernels(job: &Job, params: &Params) -> Result<(Value, Value, f64), String> {
    let (h, w) = job.source.shape();
    let n = job.frames.len();
    let picks: Vec<usize> = (0..params.frames.min(n))
        .map(|i| job.frames[i * n / params.frames.min(n)])
        .collect();
    info!("Kernels: {} frames, one thread", picks.len());
    let mask = PixelMask {
        static_mask: job.static_mask.as_deref(),
        trusted_range: job.trusted_range,
    };
    let es = job.source.pixel_type().size();
    let mut t = Timings::default();
    let mut raw = RawChunk::default();
    let mut buf = ImageBuf::U16(Vec::new());
    let mut scratch = cpu::Scratch::default();
    let mut dscratch = cpu::dispersion::Scratch::default();
    let dials_filter = DialsFilter {
        min_spot_size: 3,
        max_spot_size: 1000,
        max_separation: Some(2.0),
    };
    let mut identical = 0;
    let mut bytes = 0.0;
    for (k, &frame) in picks.iter().enumerate() {
        t.time("read_raw", || job.source.read_raw(frame, &mut raw))
            .map_err(|e| e.to_string())?;
        bytes += raw.bytes.len() as f64;
        t.time("decode", || job.source.decode_into(&raw, &mut buf))
            .map_err(|e| e.to_string())?;
        if raw.compressed {
            t.time("decode.block_index", || {
                bslz4::BlockIndex::build(&raw.bytes, es)
            })
            .map_err(|e| e.to_string())?;
            // The bit transpose alone, over the frame's blocks (LZ4 ≈ decode − this).
            let block = bslz4::default_block_size(es);
            let pixels = buf.len();
            let mut src = vec![0u8; pixels * es];
            let mut dst = vec![0u8; pixels * es];
            let full = pixels / block * block;
            for (i, o) in src[..full * es]
                .chunks_mut(block * es)
                .zip(bytes_of(&buf)[..full * es].chunks(block * es))
            {
                bitshuffle::shuffle(o, i, block, es);
            }
            t.time("decode.unshuffle_only", || {
                for (i, o) in src[..full * es]
                    .chunks(block * es)
                    .zip(dst[..full * es].chunks_mut(block * es))
                {
                    bitshuffle::unshuffle(i, o, block, es);
                }
            });
        }
        let got = t.time("fused.poisson_local", || {
            job.kernel(&buf, &mask, &mut scratch)
        });
        if params.reference {
            let v = t.time("reference.value_map", || values(&buf, &job.map));
            let valid = t.time("reference.valid_mask", || reference::valid_mask(&v, &mask));
            let (wn, ws) = t.time("reference.window_sums", || {
                reference::window_sums(&v, &valid, w, job.algorithm.kernel_size)
            });
            let strong = t.time("reference.strong", || {
                reference::poisson_strong(&v, &valid, &wn, &ws, &job.algorithm)
            });
            let spots = t.time("reference.label", || label::label_image(&strong, &v, w));
            let want_strong = strong.iter().filter(|&&b| b).count();
            if got.spots == spots && got.n_strong == want_strong {
                identical += 1;
            } else {
                return Err(format!(
                    "frame {frame}: the fused kernel differs from the staged reference \
                     ({} vs {} spots, {} vs {want_strong} strong pixels)",
                    got.spots.len(),
                    spots.len(),
                    got.n_strong
                ));
            }
        }
        // The DIALS algorithms (find_spots), default parameters.
        let dp = Dispersion::default();
        let z = frame as u32;
        for (name, extended) in [
            ("fused.dispersion", false),
            ("fused.dispersion_extended", true),
        ] {
            let mut pixels = Vec::new();
            t.time(name, || {
                super::find_spots::strong_pixels(
                    &buf,
                    &job.map,
                    job.classifier.as_ref(),
                    w,
                    z,
                    &mask,
                    &dp,
                    extended,
                    &mut dscratch,
                    &mut pixels,
                )
            });
            if !extended {
                continue;
            }
            let spots = t.time("dials.label", || reference::label_3d(&pixels));
            t.time("dials.measure", || {
                reference::dials_measure(&spots, &dials_filter)
            });
            if params.reference {
                let v = values(&buf, &job.map);
                let want = t.time("reference.dispersion_extended", || {
                    reference::dispersion_extended_mask(&v, w, &mask, &dp)
                });
                let want: Vec<usize> = (0..want.len()).filter(|&i| want[i]).collect();
                let got: Vec<usize> = pixels
                    .iter()
                    .map(|p| p.1 as usize * w + p.0 as usize)
                    .collect();
                if got != want {
                    return Err(format!(
                        "frame {frame}: fused dispersion_extended differs from the staged \
                         reference ({} vs {} strong pixels)",
                        got.len(),
                        want.len()
                    ));
                }
            }
        }
        let filter = job.filter;
        t.time("filter", || {
            got.spots.iter().filter(|s| filter.accepts(s)).count()
        });
        info!("  frame {} done ({}/{})", frame, k + 1, picks.len());
    }
    let check = json!({
        "frames": if params.reference { picks.len() } else { 0 },
        "identical": identical,
    });
    Ok((t.to_json(h * w), check, bytes / picks.len() as f64))
}

fn bytes_of(buf: &ImageBuf) -> &[u8] {
    match buf {
        ImageBuf::U16(v) => bytemuck_cast(v),
        ImageBuf::U32(v) => bytemuck_cast(v),
    }
}

fn bytemuck_cast<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: u16/u32 have no padding and any byte pattern is valid u8.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

fn bench_pipeline(job: &Job, params: &Params, nproc: Option<usize>) -> Result<Value, String> {
    let all = nproc.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    let mut threads = params
        .threads
        .clone()
        .unwrap_or_else(|| vec![1, (all / 4).max(1), (all / 2).max(1), all]);
    threads.sort_unstable();
    threads.dedup();
    let n = params.pipeline_frames.min(job.frames.len());
    let frames = &job.frames[..n];
    let mut runs = Vec::new();
    for &t in &threads {
        let s: PipelineStats = run_pipeline(job, frames, t, Progress::Off, |_| Ok(false))?;
        let rate = s.frames as f64 / s.wall;
        info!(
            "Pipeline, {t:>3} threads: {rate:7.1} frames/s (per frame: read {:.2} ms, decode {:.2}, kernel {:.2}, post {:.2} ms CPU)",
            s.read / s.frames as f64 * 1e3,
            s.decode / s.frames as f64 * 1e3,
            s.kernel / s.frames as f64 * 1e3,
            s.post / s.frames as f64 * 1e3
        );
        runs.push(json!({
            "threads": t,
            "frames": s.frames,
            "wall_s": s.wall,
            "frames_per_s": rate,
            "cpu_ms_per_frame": {
                "read": s.read / s.frames as f64 * 1e3,
                "decode": s.decode / s.frames as f64 * 1e3,
                "kernel": s.kernel / s.frames as f64 * 1e3,
                "post": s.post / s.frames as f64 * 1e3,
            },
        }));
    }
    Ok(Value::Array(runs))
}

// ---------------------------------------------------------------------------------------
// Synthetic data

/// Eiger-like frames held as compressed chunks in memory: low background, spots,
/// module gaps at the type's maximum. `n` distinct frames are cycled.
#[derive(Debug, Clone)]
pub struct SyntheticSource {
    shape: (usize, usize),
    pixel_type: PixelType,
    chunks: std::sync::Arc<Vec<Vec<u8>>>,
    n_images: usize,
}

impl SyntheticSource {
    pub fn new(fast: usize, slow: usize, pixel_type: PixelType, spots: usize) -> SyntheticSource {
        const DISTINCT: usize = 4;
        let es = pixel_type.size();
        let gap = if es == 2 {
            u32::from(u16::MAX)
        } else {
            u32::MAX
        };
        let chunks = (0..DISTINCT)
            .map(|f| {
                let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ f as u64;
                let mut rnd = || {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (s >> 33) as u32
                };
                let mut px: Vec<u32> = (0..fast * slow)
                    .map(|_| match rnd() % 16 {
                        0..=10 => 0,
                        11..=14 => 1,
                        _ => 2,
                    })
                    .collect();
                for _ in 0..spots {
                    let (x, y) = (rnd() as usize % fast, rnd() as usize % slow);
                    let peak = 20 + rnd() % 2000;
                    for dy in 0..3usize {
                        for dx in 0..3usize {
                            if x + dx < fast && y + dy < slow {
                                let d = 1 + (dx as u32).abs_diff(1) + (dy as u32).abs_diff(1);
                                px[(y + dy) * fast + x + dx] += peak / (d * d);
                            }
                        }
                    }
                }
                // Eiger 16M-like module gaps: 38 rows every 551, 12 columns every 1040.
                for y in 0..slow {
                    let row_gap = y % 551 >= 513;
                    for x in 0..fast {
                        if row_gap || x % 1040 >= 1028 {
                            px[y * fast + x] = gap;
                        }
                    }
                }
                let bytes: Vec<u8> = if es == 2 {
                    px.iter()
                        .flat_map(|&v| (v.min(gap) as u16).to_le_bytes())
                        .collect()
                } else {
                    px.iter().flat_map(|&v| v.to_le_bytes()).collect()
                };
                bslz4::encode(&bytes, es, 0)
            })
            .collect();
        SyntheticSource {
            shape: (slow, fast),
            pixel_type,
            chunks: std::sync::Arc::new(chunks),
            n_images: 1_000_000,
        }
    }
}

impl ImageSource for SyntheticSource {
    fn n_images(&self) -> usize {
        self.n_images
    }
    fn shape(&self) -> (usize, usize) {
        self.shape
    }
    fn pixel_type(&self) -> PixelType {
        self.pixel_type
    }
    fn value_map(&self) -> ValueMap {
        ValueMap {
            declared: DeclaredType::Unsigned(self.pixel_type.size()),
            bit_depth: Some(if self.pixel_type == PixelType::U16 {
                16
            } else {
                32
            }),
        }
    }
    fn read_raw(&self, index: usize, out: &mut RawChunk) -> Result<(), ImageError> {
        out.bytes
            .clone_from(&self.chunks[index % self.chunks.len()]);
        out.index = index;
        out.compressed = true;
        Ok(())
    }
    fn decode_into(&self, chunk: &RawChunk, out: &mut ImageBuf) -> Result<(), ImageError> {
        out.reset(self.pixel_type, self.shape.0 * self.shape.1);
        bslz4::decode(&chunk.bytes, self.pixel_type.size(), out.as_bytes_mut())
            .map_err(|e| ImageError(e.to_string()))
    }
}

fn synthetic_job(p: &bp::Synthetic) -> Result<Job, String> {
    let pixel_type = match p.pixel_type {
        bp::PixelType::U16 => PixelType::U16,
        bp::PixelType::U32 => PixelType::U32,
    };
    let [fast, slow] = p.size;
    info!("Generating synthetic {fast}×{slow} {pixel_type:?} frames");
    let source = SyntheticSource::new(fast, slow, pixel_type, p.spots);
    let trusted_range = (
        0.0,
        if pixel_type == PixelType::U16 {
            65000.0
        } else {
            1e9
        },
    );
    Ok(Job {
        name: format!("synthetic {fast}x{slow}"),
        map: source.value_map(),
        classifier: super::screen::classifier(&source, trusted_range),
        frames: (0..100_000).collect(),
        static_mask: None,
        trusted_range,
        algorithm: PoissonLocal::default(),
        filter: SpotFilter::default(),
        geometry: None,
        beam_centre: Some((fast as f64 / 2.0, slow as f64 / 2.0)),
        rings: None,
        rotation: false,
        strong_counts: None,
        source: Box::new(source),
    })
}

// ---------------------------------------------------------------------------------------
// Machine and build details

fn cmd(c: &str, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new(c).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
}

fn proc_field(file: &str, key: &str) -> Option<String> {
    let text = std::fs::read_to_string(file).ok()?;
    text.lines()
        .find(|l| l.starts_with(key))
        .and_then(|l| l.split_once(':'))
        .map(|(_, v)| v.trim().to_string())
}

fn cpu_features() -> Vec<&'static str> {
    let mut f = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! check {
            ($($name:tt),*) => {$(
                if std::arch::is_x86_feature_detected!($name) { f.push($name); }
            )*};
        }
        check!(
            "sse4.2",
            "popcnt",
            "avx",
            "avx2",
            "fma",
            "bmi2",
            "avx512f",
            "avx512bw",
            "avx512vl",
            "avx512dq",
            "avx512cd",
            "avx512vbmi",
            "avx512vbmi2",
            "avx512vnni",
            "avx512bitalg",
            "avx512vpopcntdq"
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        macro_rules! check {
            ($($name:tt),*) => {$(
                if std::arch::is_aarch64_feature_detected!($name) { f.push($name); }
            )*};
        }
        check!(
            "neon", "asimd", "fp16", "dotprod", "i8mm", "bf16", "sve", "sve2", "lse", "crc"
        );
    }
    f
}

fn machine() -> Value {
    let (cpu, memory, os_version) = if cfg!(target_os = "macos") {
        (
            cmd("sysctl", &["-n", "machdep.cpu.brand_string"]),
            cmd("sysctl", &["-n", "hw.memsize"]).and_then(|s| s.parse::<f64>().ok()),
            cmd("sw_vers", &["-productVersion"]),
        )
    } else {
        (
            proc_field("/proc/cpuinfo", "model name"),
            proc_field("/proc/meminfo", "MemTotal")
                .and_then(|s| s.split_whitespace().next()?.parse::<f64>().ok())
                .map(|kb| kb * 1024.0),
            std::fs::read_to_string("/proc/sys/kernel/osrelease")
                .ok()
                .map(|s| s.trim().to_string()),
        )
    };
    let physical = if cfg!(target_os = "macos") {
        cmd("sysctl", &["-n", "hw.physicalcpu"])
    } else {
        proc_field("/proc/cpuinfo", "cpu cores")
    };
    json!({
        "hostname": cmd("hostname", &["-s"]).or_else(|| cmd("hostname", &[])),
        "cpu": cpu,
        "arch": std::env::consts::ARCH,
        "features": cpu_features(),
        "logical_cores": std::thread::available_parallelism().map_or(1, |n| n.get()),
        "physical_cores": physical.and_then(|s| s.parse::<u64>().ok()),
        "memory_gb": memory.map(|b| b / 1e9),
        "os": std::env::consts::OS,
        "os_version": os_version,
    })
}

fn build() -> Value {
    let (a, b, c) = quicken_h5io::hdf5::library_version();
    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "git": env!("QUICKEN_GIT"),
        "rustc": env!("QUICKEN_RUSTC"),
        "target": env!("QUICKEN_TARGET"),
        "profile": env!("QUICKEN_PROFILE"),
        "debug_assertions": cfg!(debug_assertions),
        "hdf5": format!("{a}.{b}.{c}"),
    })
}

// ---------------------------------------------------------------------------------------
// Comparison

fn compare(files: &[&PathBuf]) -> CommandResult {
    let runs: Vec<Value> = files
        .iter()
        .map(|p| {
            let text = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
            serde_json::from_str::<Value>(&text).map_err(|e| format!("{}: {e}", p.display()))
        })
        .collect::<Result<_, _>>()?;
    for (r, p) in runs.iter().zip(files) {
        if r["schema"].as_u64() != Some(u64::from(SCHEMA)) {
            return Err(format!(
                "{}: not a quicken bench results file (schema {SCHEMA})",
                p.display()
            ));
        }
    }
    let label = |r: &Value, p: &Path| {
        format!(
            "{} {}",
            r["machine"]["hostname"].as_str().unwrap_or("?"),
            p.file_stem().and_then(|s| s.to_str()).unwrap_or("")
        )
    };
    println!("Runs:");
    for (i, (r, p)) in runs.iter().zip(files).enumerate() {
        println!(
            "  [{i}] {}: {} ({} cores, {}), {} {}, data {} ({})",
            label(r, p),
            r["machine"]["cpu"].as_str().unwrap_or("?"),
            r["machine"]["logical_cores"],
            r["machine"]["arch"].as_str().unwrap_or("?"),
            r["build"]["git"].as_str().unwrap_or("?"),
            r["build"]["profile"].as_str().unwrap_or("?"),
            r["data"]["source"].as_str().unwrap_or("?"),
            r["data"]["pixel_type"].as_str().unwrap_or("?"),
        );
    }
    // Kernel medians (ms), with the ratio to run 0.
    let mut names: Vec<String> = Vec::new();
    for r in &runs {
        for k in r["kernels"].as_array().into_iter().flatten() {
            let n = k["name"].as_str().unwrap_or("").to_string();
            if !names.contains(&n) {
                names.push(n);
            }
        }
    }
    let col = 16;
    let header: String = (0..runs.len())
        .map(|i| format!("{:>col$}", format!("[{i}]")))
        .collect();
    println!(
        "\nKernel median ms per frame (×speed vs [0]):\n{:<28}{header}",
        ""
    );
    for n in &names {
        let get = |r: &Value| {
            r["kernels"]
                .as_array()
                .and_then(|a| a.iter().find(|k| k["name"] == n.as_str()))
                .and_then(|k| k["median_ms"].as_f64())
        };
        let base = get(&runs[0]);
        let cells: String = runs
            .iter()
            .map(|r| match (get(r), base) {
                (Some(v), Some(b)) => format!("{:>col$}", format!("{v:.2} ({:.2}×)", b / v)),
                (Some(v), None) => format!("{v:>col$.2}"),
                _ => format!("{:>col$}", "-"),
            })
            .collect();
        println!("{n:<28}{cells}");
    }
    // Pipeline rates by thread count, and each run's best.
    let mut threads: Vec<u64> = runs
        .iter()
        .flat_map(|r| r["pipeline"].as_array().into_iter().flatten())
        .filter_map(|p| p["threads"].as_u64())
        .collect();
    threads.sort_unstable();
    threads.dedup();
    println!("\nPipeline frames/s:\n{:<28}{header}", "");
    let rate = |r: &Value, t: Option<u64>| -> Option<f64> {
        let runs = r["pipeline"].as_array()?;
        match t {
            Some(t) => runs.iter().find(|p| p["threads"] == t)?["frames_per_s"].as_f64(),
            None => runs
                .iter()
                .filter_map(|p| p["frames_per_s"].as_f64())
                .reduce(f64::max),
        }
    };
    for t in threads.iter().map(|&t| Some(t)).chain([None]) {
        let name = t.map_or("best".to_string(), |t| format!("{t} threads"));
        let cells: String = runs
            .iter()
            .map(|r| rate(r, t).map_or(format!("{:>col$}", "-"), |v| format!("{v:>col$.1}")))
            .collect();
        println!("{name:<28}{cells}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(pixel_type: bp::PixelType) -> Params {
        let r = crate::params::bench::MASTER
            .resolve(
                &[],
                &[
                    "frames=2".into(),
                    "pipeline_frames=12".into(),
                    "threads=1 3".into(),
                    "size=300 220".into(),
                    "spots=60".into(),
                ],
            )
            .unwrap();
        let mut p = Params::from_value(&r.value).unwrap();
        p.synthetic.pixel_type = pixel_type;
        p
    }

    #[test]
    fn kernels_and_pipeline_on_synthetic_frames() {
        for pt in [bp::PixelType::U16, bp::PixelType::U32] {
            let p = params(pt);
            let job = synthetic_job(&p.synthetic).unwrap();
            let (kernels, check, bytes) = bench_kernels(&job, &p).unwrap();
            assert_eq!(check["identical"], 2);
            assert!(bytes > 0.0);
            let names: Vec<&str> = kernels
                .as_array()
                .unwrap()
                .iter()
                .map(|k| k["name"].as_str().unwrap())
                .collect();
            assert!(names.contains(&"decode") && names.contains(&"fused.poisson_local"));
            let runs = bench_pipeline(&job, &p, None).unwrap();
            assert_eq!(runs.as_array().unwrap().len(), 2);
            assert_eq!(runs[1]["frames"], 12);
        }
    }

    #[test]
    fn synthetic_frames_have_spots() {
        let job = synthetic_job(&params(bp::PixelType::U16).synthetic).unwrap();
        let mut seen = 0;
        run_pipeline(&job, &job.frames[..4], 2, Progress::Off, |f| {
            assert!(f.row.n_spots > 20, "{:?}", f.row);
            seen += 1;
            Ok(false)
        })
        .unwrap();
        assert_eq!(seen, 4);
    }
}
