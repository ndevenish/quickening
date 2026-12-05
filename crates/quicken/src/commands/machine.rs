//! Machine and build details shared by the timing/benchmark harnesses.

use schemars::JsonSchema;
use serde::Serialize;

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

pub fn cmd(c: &str, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new(c).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
}

pub fn proc_field(file: &str, key: &str) -> Option<String> {
    let text = std::fs::read_to_string(file).ok()?;
    text.lines()
        .find(|l| l.starts_with(key))
        .and_then(|l| l.split_once(':'))
        .map(|(_, v)| v.trim().to_string())
}

pub fn cpu_features() -> Vec<String> {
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
    f.into_iter().map(String::from).collect()
}

pub fn machine() -> Machine {
    let (cpu, memory, os_version) = if cfg!(target_os = "macos") {
        (
            cmd("sysctl", &["-n", "machdep.cpu.brand_string"]),
            cmd("sysctl", &["-n", "hw.memsize"]).and_then(|s| s.parse::<f64>().ok()),
            cmd("sw_vers", &["-productVersion"]),
        )
    } else {
        (
            proc_field("/proc/cpuinfo", "model name").or_else(|| {
                // ARM: no "model name"; describe by implementer/architecture/part.
                let arch = proc_field("/proc/cpuinfo", "CPU architecture");
                let part = proc_field("/proc/cpuinfo", "CPU part");
                let implementer = proc_field("/proc/cpuinfo", "CPU implementer");
                arch.map(|a| {
                    let s = format!("ARM arch {}", a);
                    let mut s = s;
                    if let Some(p) = part {
                        s.push_str(&format!(" part {p}"));
                    }
                    if let Some(i) = implementer {
                        s.push_str(&format!(" impl {i}"));
                    }
                    s
                })
            }),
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
    Machine {
        hostname: cmd("hostname", &["-s"]).or_else(|| cmd("hostname", &[])),
        cpu,
        arch: std::env::consts::ARCH.into(),
        features: cpu_features(),
        logical_cores: std::thread::available_parallelism().map_or(1, |n| n.get()),
        physical_cores: physical.and_then(|s| s.parse::<u64>().ok()),
        memory_gb: memory.map(|b| b / 1e9),
        os: std::env::consts::OS.into(),
        os_version,
    }
}

pub fn build() -> Build {
    let (a, b, c) = quicken_h5io::hdf5::library_version();
    Build {
        version: crate::VERSION.into(),
        git: env!("QUICKEN_GIT").into(),
        rustc: env!("QUICKEN_RUSTC").into(),
        target: env!("QUICKEN_TARGET").into(),
        profile: env!("QUICKEN_PROFILE").into(),
        debug_assertions: cfg!(debug_assertions),
        hdf5: format!("{a}.{b}.{c}"),
    }
}

/// Peak resident set size in MiB, read from `/proc/self/status` (Linux).
/// Null elsewhere (use `/usr/bin/time -v` / `time -l` externally).
pub fn peak_rss_mb() -> Option<f64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = text.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / 1024.0)
}
