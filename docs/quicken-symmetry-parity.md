# Rotation symmetry comparisons · 2026-12-20

`quicken symmetry` runs in Rust without DIALS or Python. It accepts
one or more alternating experiment/reflection pairs of integrated, unscaled
P1 rotation data. Run the two commands below in separate output directories
with the same inputs. Use the comparator in a Python environment with
NumPy, h5py and hdf5plugin.

```sh
dials.symmetry "$input/integrated.expt" "$input/integrated.refl" nproc=10
quicken symmetry "$input/integrated.expt" "$input/integrated.refl" nproc=10
python "$repo/tools/parity/compare_symmetry.py" "$reference" "$native"
```

The comparison uses DIALS revision
`efc16a8bdeb5d6ec472ec23b9714373116445625`. The four-sweep 1VQR input
also passed when split into four pairs with `dials.split_experiments`.

See the [terminal preview](quicken-symmetry-terminal.md) for single- and multi-sweep examples.

## Results

The final Hall symbols, experiment identifiers, row counts, indices and
all reflection column values matched. The largest relative difference in
any real-space vector or scan-point A matrix was below 1e-14. The probability
of the winning group and the resolution used for analysis differ. DIALS
prints its resolution to two decimals.

| Input | Rows | Final Hall symbol | Limit in Å, native / DIALS | Winning likelihood, native / DIALS |
|---|---:|---|---|---|
| 1VQR | 460,446 | `C 2y (x,y,-x+z)` | 1.713 / 1.71 | 0.8593 / 0.8581 |
| 8BXT | 2,587,141 | `P 61` | 1.885 / 1.89 | 0.8563 / 0.8850 |
| 9XYK | 3,339,373 | `P 2yb` | 2.343 / 2.35 | 0.8793 / 0.8697 |
| 9S04 | 4,281,814 | `P 2 2ab (y,z,x)` | 1.655 / 1.66 | 0.9882 / 0.9881 |
| 36GK | 8,338,241 | `I 2 2` | 2.531 / 2.52 | 0.9488 / 0.9464 |

Native scale (`d_min=auto`) and merge wrote MTZ files for all five
symmetrized pairs. DIALS scale and merge also wrote an MTZ for 1VQR.
These are interoperability checks. A separate comparison of downstream
statistics and a fresh native run from import are still due.

Repeating symmetry on the available native integration outputs for 1VQR
(two sweeps), 8BXT, 9XYK and 9S04 matched their corresponding DIALS
symmetry outputs. Native integration of 36GK stopped at its Eiger master
file because the NXentry lacks an NXmx definition.

## Throughput

Wall time in seconds and peak RSS in GiB from GNU time on a 72-CPU
AArch64 host. The release build used `CARGO_PROFILE_RELEASE_LTO=false`
and `CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16`. Native measurements used
CPUs 51–60, one run at one worker and the median time and maximum RSS
of three runs at ten workers. DIALS ran once per input with ten CPUs
each, concurrently on disjoint CPU sets. Other jobs shared the host and
storage. Treat these as indicative timings. Native JSON was byte-identical
at 1, 10 and 14 workers.

| Input | Native 1 | Native 10 | DIALS 10 | Native / DIALS peak GiB |
|---|---:|---:|---:|---:|
| 1VQR | 1.36 | 0.58 | 13.42 | 0.32 / 1.11 |
| 8BXT | 6.35 | 2.21 | 38.98 | 0.85 / 4.77 |
| 9XYK | 5.90 | 2.33 | 43.48 | 0.96 / 6.05 |
| 9S04 | 8.64 | 3.42 | 54.17 | 1.05 / 8.00 |
| 36GK | 15.27 | 5.30 | 91.90 | 1.90 / 13.39 |

Rayon distributes column decoding, filtering, sorting, likelihood blocks,
calibration and operator comparisons. The correlation loop uses contiguous
arrays and eight independent accumulation lanes with quicken's SIMD
dispatch. Block boundaries and reduction order stay fixed. The output
writer copies all columns in bounded batches. The analysis still holds
observations in memory. x86 SIMD throughput remains unmeasured.

## Scope and differences from DIALS

- The settings catalogue comes from synthetic cells in
  `tools/parity/gen_symmetry_settings.py`. The direct absence rules come
  from `tools/parity/gen_symmetry_absences.py`. Run both with cctbx.python
  at the repository root to regenerate them. No measured intensities or
  benchmark identifiers enter either table.
- The catalogue samples reduced settings. Its coverage is finite. The
  search checks twofold axes and approximates higher-order metric
  tolerances with strain. The first sweep supplies the common setting.
  Boundary cases, alternate monoclinic settings and cells whose individual
  top lattice groups disagree need more validation.
- The native Wilson fit, half-set splits, resolution bins, repeated-HKL
  pairing and uncertainty samples differ from the reference. Close
  decisions need a reference check. JSON and HTML report native scores
  and the final Hall symbol. The JSON schema differs from DIALS.
- Only the default automatic MX workflow is supported. Centred input
  cells, scaled data, stills, alternative normalisations, explicit group
  overrides, Fourier tests and small-molecule analysis are outside this
  implementation. See [M18](quicken-symmetry-plan.md) for the release gates.

## SHA-256 of integrated inputs

```
67f5525a6bbe98b55c2d14da64f07ab54265ca7af73abc1c759330099bbab4a2 1VQR/integrated.expt
21457201074515d31898fd82063a4d51642457fad3f021d9e5b787a50b7a7e56 1VQR/integrated.refl
a73cdcf4439905cfdd177fc73cba286893df2854ead4c9fe982a42d785aed8ae 8BXT/integrated.expt
3f024612d746f898105e9fb8222d040cafdab28054d0d11052dc9d3f0aeed198 8BXT/integrated.refl
82f783081eaf46348a15928b5e06c6a82ec3bbd385c5edb85e0eed4fad683757 9XYK/integrated.expt
a91c729c4c7b1a837ee9a411429940c672cafbc9d6e7f28b7268b9130247fb54 9XYK/integrated.refl
1ef4b8e1ddcf0d6610b05c21c963d3920aa03331febdbb5364d6603213ff1d11 9S04/integrated.expt
ac788359cdeaeeaead63aa8adea9638a1ecbb94023764672d3e09e0b4600f303 9S04/integrated.refl
f97e311ba7d2586df78f4e6342c34e482084f61d8e1d565eeb1806e9d1b9343f 36GK/integrated.expt
3ef225364fba328a7868690a853ac569f63e0e5ddb7b009edddee147277c30c4 36GK/integrated.refl
```
