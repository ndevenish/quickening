# CLAUDE.md

quicken: a Rust reimplementation of DIALS processing (first: `quicken screen` for rapid feedback, then a fast
`find_spots`, for serial and rotation Nexus data). Before working, read `PLAN.md` (the
top-level plan), the `docs/` file for the milestone you're working on (`docs/phil.md`,
`docs/ingest.md`, `docs/spotfinding.md`, `docs/indexing.md` (plus `docs/dials-indexing.md`,
how DIALS indexes), `docs/integration.md` (plus `docs/dials-integration.md`, how DIALS
integrates serial data, and `docs/quicken-integrate-rotation-plan.md`, the rotation plan), `docs/dials-reduction.md` (how xia2.ssx_reduce scales and merges, and a
quicken port's feasibility; plans in `docs/quicken-scale-plan.md`, with its parity record
`docs/quicken-scale-parity.md`, and `docs/quicken-merge-plan.md`, with its parity record
`docs/quicken-merge-parity.md`; rotation scaling in `docs/quicken-scale-rotation-plan.md`), `docs/quicken-beam-search-plan.md`
(the rotation beam-centre search), `docs/quicken-xia2-plan.md` (`quicken xia2`, plus
`docs/dials-xia2.md`, how xia2 decides), `docs/sim.md` (`quicken sim`, synthetic data),
`docs/validation.md`), and `docs/formats.md` for
on-disk formats. Update them when a decision changes; each fact lives in one place.
`docs/plan-review-2026-11-26.md` is a historical snapshot: don't edit it.

## Environment

- Rust 1.100 stable (`rust-version = "1.100"`, edition 2024). Apple M3 Pro (aarch64/NEON)
  for development. Production targets include x86-64 (AVX2/AVX-512) and NVIDIA GPUs.
- HDF5 **≥ 2.0 only** (decided; no 1.x compatibility code). CI and local CI use the
  micromamba env from `environment.yml` (conda-forge `hdf5` 2.x + `hdf5plugin` for the
  bitshuffle/LZ4 filter plugins; `hdf5-external-filter-plugins` has no 2.x builds).
  The repo sets no `HDF5_DIR`. By default (`HDF5_DIR` unset) HDF5 is built from the
  bundled 2.2.0 source and linked statically (`hdf5-sys` features in the root
  `Cargo.toml`); this needs cmake ≥ 3.26 and a C compiler, which `pixi run
  build|test|clippy` supplies (`pixi.toml`, incl. glibc 2.17 for RHEL7). To use an
  installed HDF5 instead, set `HDF5_DIR` (e.g. brew's 2.2.0 in `/opt/homebrew/opt/hdf5`
  via `~/.cargo/config.toml` `[env]`; DIALS' conda in `/Users/nickd/dials/dist/conda_base`
  also has 2.2.0).
- Reference DIALS: `source /Users/nickd/dials/dist/dials`, then `dials.import`,
  `dials.find_spots` etc. Sources are in `/Users/nickd/dials/dist/modules/{dials,dxtbx}`.
- Test data: `DIALS_DATA=/Users/nickd/dials/data/dials_data`; fetch with
  `dials.data get <name>`.
- PHIL: `/Users/nickd/dials/phil/phil-rs` is a **separate project**
  (`github.com/ndevenish/phil-rs`), included as a git submodule at `external/phil-rs` and
  used as a Cargo path dependency. quicken may freely rewrite or restructure phil-rs (API,
  tree, grammar) for its needs. Keep it logically separate: commit in that repo, keep the
  changes general-purpose, and never reference quicken or dxtbx from it. It also serves a future Rust `dials` front end that validates and then
  hands off to Python, so keep it application-agnostic: no quicken types in it. It is
  a port of `libtbx.phil` (state in `docs/phil.md` §2). The correctness bar is zero
  differences against `libtbx.phil` on its corpus files `all_dials.phil` and `all.phil`,
  checked by phil-rs `tools/libtbx_compare/compare.sh`.
- Related prior art: `/Users/nickd/dials/fast-feedback-service` (CUDA spotfinder, baseline
  CPU references, `docs/rust-rewrite.md`), `/Users/nickd/dials/dx2` (C++ dxtbx models).

## Build

- `tools/ci.sh` runs the CI checks locally in the micromamba env (separate
  `target/ci` dir). Otherwise
  `cargo build`, `cargo test`, `cargo clippy --all-targets`, `cargo fmt --check`. All must
  be warning-free.
- Clone with `git clone --recurse-submodules`, or run `git submodule update --init`.
- Workspace dependencies are commented out in the root `Cargo.toml` until first used
  (cargo warns about unused ones). Uncomment the entry and add `<name>.workspace = true`
  to the crate that uses it.
- No `rust-toolchain.toml`: use current stable. `rust-version` in `Cargo.toml` sets the
  minimum.

## Rules

- License: BSD-3-Clause.
- Hit = indexable image; spotfinding proxy is ≥ 30 strong spots.
- No legacy formats: no `ImageSet`/`ImageSweep`, no pre-`properties` scan JSON. msgpack
  `.refl` is out of scope: don't implement it.

- Imagesets: `ImageSequence` only. Serial data is a *still sequence*
  (`convert_stills_to_sequences=True` shape), never `ImageSet`/`ImageSweep`.
- Serial data: spots on different images are never merged. Rotation: 3D merge as in DIALS.
- Every SIMD kernel has a scalar reference, and tests require bit-identical output.
- Correctness bar: parity with `dials.find_spots` / `dials.import` on the reference datasets,
  for import and the DIALS threshold algorithms. `quicken screen` and quicken's own
  algorithms are judged by usefulness metrics (`docs/validation.md` §3) instead. Approximations are fine there.
- Kernels: a staged scalar reference per algorithm; fused CPU/GPU kernels must be
  bit-identical to it (`docs/spotfinding.md` §3.1).
