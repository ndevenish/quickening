//! The results file of `quicken bench` (docs/validation.md). Its JSON Schema
//! ([`crate::schemas`]) is generated from these types.

use schemars::JsonSchema;
use serde::Serialize;

pub const SCHEMA_ID: &str = crate::schemas::schema_id!("bench", "results", "1");

/// `schema`: bump on an incompatible change (and the schema file's name).
pub const SCHEMA_VERSION: u32 = 1;

/// One `quicken bench` run: machine, build, data, and the kernel and pipeline timings.
/// `quicken bench a.json b.json …` compares them. New fields may be added without a
/// version bump.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[schemars(title = "quicken bench results")]
pub struct Results {
    /// The `$id` of this file's JSON Schema.
    #[serde(rename = "$schema")]
    #[schemars(extend("const" = SCHEMA_ID))]
    pub schema_id: &'static str,
    /// The layout version, bumped on an incompatible change.
    #[schemars(extend("const" = SCHEMA_VERSION))]
    pub schema: u32,
    /// UTC, ISO 8601.
    pub timestamp: String,
    pub machine: Machine,
    pub build: Build,
    /// `cpu` (GPU backends later).
    pub backend: String,
    /// The SIMD level used.
    pub simd: String,
    pub data: Data,
    /// Single-thread kernel timings (`kernels=True`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kernels: Option<Vec<Timing>>,
    /// The check of the fused kernel against the staged reference (`kernels=True`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kernel_check: Option<KernelCheck>,
    /// The `screen` pipeline at each thread count (`pipeline=True`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pipeline: Option<Vec<PipelineRun>>,
}

/// Null where it could not be found.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct Machine {
    pub hostname: Option<String>,
    /// CPU model.
    pub cpu: Option<String>,
    pub arch: String,
    /// SIMD features detected at run time.
    pub features: Vec<String>,
    pub logical_cores: usize,
    pub physical_cores: Option<u64>,
    pub memory_gb: Option<f64>,
    pub os: String,
    pub os_version: Option<String>,
}

#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct Build {
    /// quicken's version.
    pub version: String,
    /// The git commit.
    pub git: String,
    pub rustc: String,
    /// The target triple.
    pub target: String,
    pub profile: String,
    pub debug_assertions: bool,
    /// The HDF5 library version.
    pub hdf5: String,
}

#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct Data {
    /// The data file, or a description of the synthetic frames.
    pub source: String,
    /// (slow, fast) pixels.
    pub shape: [usize; 2],
    pub pixel_type: String,
    pub n_images: usize,
    /// Mean compressed size of the timed frames (`kernels=True`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compressed_mb_per_frame: Option<f64>,
}

/// One kernel or stage over the timed frames.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct Timing {
    pub name: String,
    pub frames: usize,
    pub median_ms: f64,
    pub min_ms: f64,
    pub mean_ms: f64,
    /// Megapixels per second at the median.
    pub mpix_per_s: f64,
}

#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct KernelCheck {
    /// Frames checked (0 with `reference=False`).
    pub frames: usize,
    /// Frames on which the fused kernel equalled the reference (a difference stops
    /// the run, so all of them).
    pub identical: usize,
}

#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct PipelineRun {
    pub threads: usize,
    pub frames: usize,
    pub wall_s: f64,
    pub frames_per_s: f64,
    /// CPU time per frame in each stage (ms).
    pub cpu_ms_per_frame: CpuPerFrame,
}

#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct CpuPerFrame {
    pub read: f64,
    pub decode: f64,
    pub kernel: f64,
    pub post: f64,
}
