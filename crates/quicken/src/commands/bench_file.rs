//! The results file of `quicken bench` (docs/validation.md). Its JSON Schema
//! ([`crate::schemas`]) is generated from these types.

use schemars::JsonSchema;
use serde::Serialize;

use super::machine::{Build, Machine};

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
    /// Rotation integration kernels on synthetic shoeboxes (`rotation.kernels=True`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rotation: Option<RotationKernels>,
    /// The `screen` pipeline at each thread count (`pipeline=True`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pipeline: Option<Vec<PipelineRun>>,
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

/// Rotation kernels and their staged references, each timed over every box.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct RotationKernels {
    /// Synthetic shoeboxes per pass.
    pub boxes: usize,
    /// Shoebox voxels per pass.
    pub voxels: usize,
    /// Per pass over all boxes: `frames` is the number of passes and
    /// `mpix_per_s` counts shoebox voxels. References end in `(reference)`.
    pub kernels: Vec<Timing>,
    /// Boxes on which each kernel equalled its reference, over all kernels.
    pub check: KernelCheck,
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
