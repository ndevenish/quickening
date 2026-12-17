# Rotation scaling checks

Reference revision efc16a8bdeb5d6ec472ec23b9714373116445625, DIALS
3.dev.1591, aarch64. Run in separate empty directories containing the
symmetrized input pair, using the DIALS environment. Keep the large outputs
outside the repository. Generate inputs with
`dials.symmetry integrated.expt integrated.refl nproc=24`.

    taskset -c 2 cctbx.python "$repo/tools/parity/rotation_benchmark.py" dials.scale symmetrized.expt symmetrized.refl d_min=auto > baseline.json 2> scale.log
    dials.merge scaled.expt scaled.refl
    # Separate directory, same inputs
    cctbx.python "$repo/tools/parity/rotation_capture.py" --seed 42
    # Only on 9XYK
    cctbx.python "$repo/tools/parity/rotation_capture.py" --fixture > "$repo/crates/quicken/src/scaling/rotation_fixture.json"

The benchmark sums process-tree PSS every 100 ms. The capture records the
suitable rows with input indices and fit masks, Ih blocks and models before
and after each optimisation. It adds substantial I/O, so time only the plain
command. For component comparisons use absolute tolerance 1e-12 on
normalised weights and 1e-10 on harmonics. Use a relative standard deviation
below 1e-8 for the near-constant scale exception. See the merge parity
record for the 9XYK common-cut check.

## Input SHA-256

    b1f67102a3f07887361792330b40422e2bf21f470f785a31d48368d1496928c9  8BXT/symmetrized.expt
    f111c95ed9bea65b52c3023cf09ed3f295eed4f3270bf3e8ff2c8338be179935  8BXT/symmetrized.refl
    d22b1c628b883aa07788033cd6e53f28dae81d77b8b4e2d528aeefbd5cf45604  9XYK/symmetrized.expt
    a692e2f0c89826bd866fcb4d2d88990458867c02736c6fd4db8358f325050aac  9XYK/symmetrized.refl

## Model

`pixi run cargo test -p quicken --lib scaling::rotation` passes the DIALS
weight and harmonic comparisons, span and scattering thresholds and central
differences (step 1e-6, absolute tolerance 1e-8). The local model stores only
two three-entry stencils per fit observation. The caller supplies the harmonic
slice, empty when disabled.
