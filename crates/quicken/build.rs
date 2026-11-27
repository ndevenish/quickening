//! Build provenance: the git-based version string, and for `quicken bench` results the
//! git commit, rustc, target and profile.

use std::process::Command;

fn run(cmd: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(cmd).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// The version: the Cargo version, plus git build metadata unless this is a clean
/// checkout of the matching `v<version>` tag. `0.1.0` (at tag `v0.1.0`),
/// `0.1.0+3.gabcdef123456` (3 commits after the latest `v*` tag),
/// `0.1.0+gabcdef123456` (no tag), with `.dirty` for uncommitted changes to tracked
/// files. Without git, just the Cargo version.
fn version() -> String {
    let pkg = std::env::var("CARGO_PKG_VERSION").unwrap_or_default();
    let Some(describe) = run(
        "git",
        &[
            "describe",
            "--tags",
            "--match",
            "v[0-9]*",
            "--long",
            "--always",
            "--abbrev=12",
            "--dirty",
        ],
    ) else {
        return pkg;
    };
    let (describe, dirty) = match describe.strip_suffix("-dirty") {
        Some(d) => (d, true),
        None => (describe.as_str(), false),
    };
    // `<tag>-<n>-g<sha>` with a tag, else just `<sha>`.
    let mut parts = describe.rsplitn(3, '-');
    let meta = match (parts.next(), parts.next(), parts.next()) {
        (Some(sha), Some(n), Some(tag)) if sha.starts_with('g') => {
            if n == "0" && tag.strip_prefix('v') == Some(pkg.as_str()) {
                None
            } else {
                Some(format!("{n}.{sha}"))
            }
        }
        _ => Some(format!("g{describe}")),
    };
    let meta = match (meta, dirty) {
        (None, false) => return pkg,
        (None, true) => "dirty".to_string(),
        (Some(m), false) => m,
        (Some(m), true) => format!("{m}.dirty"),
    };
    format!("{pkg}+{meta}")
}

fn main() {
    let commit =
        run("git", &["rev-parse", "--short=12", "HEAD"]).unwrap_or_else(|| "unknown".into());
    let dirty = run("git", &["status", "--porcelain", "--untracked-files=no"])
        .is_some_and(|s| !s.is_empty());
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let rustc_version = run(&rustc, &["-V"]).unwrap_or_else(|| "unknown".into());
    println!("cargo:rustc-env=QUICKEN_VERSION={}", version());
    println!(
        "cargo:rustc-env=QUICKEN_GIT={commit}{}",
        if dirty { "-dirty" } else { "" }
    );
    println!("cargo:rustc-env=QUICKEN_RUSTC={rustc_version}");
    println!(
        "cargo:rustc-env=QUICKEN_TARGET={}",
        std::env::var("TARGET").unwrap_or_default()
    );
    println!(
        "cargo:rustc-env=QUICKEN_PROFILE={}",
        std::env::var("PROFILE").unwrap_or_default()
    );
    // Commits, branch switches and tags; and source edits, for the dirty flag.
    for p in [
        "../../.git/HEAD",
        "../../.git/index",
        "../../.git/refs/heads",
        "../../.git/refs/tags",
        "../../.git/packed-refs",
        "../../crates",
        "../../Cargo.toml",
        "../../Cargo.lock",
    ] {
        println!("cargo:rerun-if-changed={p}");
    }
}
