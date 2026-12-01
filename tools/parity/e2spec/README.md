# E² quasi-normalisation spec, verified bit-exact against cctbx

These scripts reimplement the pieces of DIALS' E² (`emax`) outlier rejection
(`determine_Esq_outlier_index_arrays` → `quasi_normalisation` →
`intensity_quasi_normalisations`) and compare each **bit-exactly** (==, not ≈)
against the compiled cctbx in the DIALS conda environment. They are the
verification behind the spec in `docs/quicken-scale-parity.md`
("Remaining 5a/5b work" → "5a — E² (emax) rejection"): when the Rust port is
written, its output is checked against the DIALS `cap5a` captures, and these
scripts are the reference that established the spec's exact formulas
(unit-cell averaging, binning, epsilons, the `1/d`-space interpolation).

Run each with the DIALS conda python (not the system one), which is what the
cctbx build was made with:

```bash
/pal/data/dls/ue_261126_SFX/software/dials/experimental/conda_base/bin/python tools/parity/e2spec/<script>.py
```

Each prints a mismatch count; **0** means bit-exact for that stage.

| Script | Stage verified |
| --- | --- |
| `verify_e2_unit_cell.py` | the symmetry-averaged unit cell and metrical-matrix chain (`average_unit_cell`, `parameters_from_metrical_matrix`, reciprocal metric) — the bit-exact-critical part; P1, P2₁2₁2₁, P2₁/c, P4, P4₂₂, I4₁32 |
| `verify_e2_epsilons.py` | `space_group().epsilon(indices)` (the integer smx_ count) over 22 space groups |
| `verify_e2_binning.py` | the d_star_sq bin limits, `get_i_bin` assignment, and `binner().interpolate` (bin centres `a+(b-a)/2` in `1/d` space) |
| `verify_e2_quasi_normalisation.py` | the full `quasi_normalisation` pipeline end-to-end, and the `d_star_sq` polynomial vs `unit_cell.d_star_sq` |

All report 0 mismatches against cctbx-base 2026.10 (DIALS conda). Each
exits non-zero on any mismatch (and, for the epsilons script, if no space
group could be constructed), so they double as a gate.

The C++/Python source cited in the scripts (uctbx.cpp, bins.h/.cpp,
sgtbx/miller.cpp, scitbx reductions) is the `cctbx/cctbx_project` GitHub
repo, tag `v2026.10` (matching the conda cctbx-base 2026.10). The conda
package ships only the compiled modules. A scratch copy of the source is at
`/tmp/e2src/dl/cctbx_project-2026.10/` on the PAL machine; re-download with
`curl -sL -o cctbx.tar.gz
https://github.com/cctbx/cctbx_project/archive/refs/tags/v2026.10.tar.gz`
if needed.
