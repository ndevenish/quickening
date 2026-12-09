# E² quasi-normalisation spec, verified bit-exact against cctbx

These scripts reimplement the pieces of DIALS' E² (`emax`) outlier rejection
(`determine_Esq_outlier_index_arrays` → `quasi_normalisation` →
`intensity_quasi_normalisations`) and compare each **bit-exactly** (==, not ≈)
against the compiled cctbx in the DIALS conda environment. They established
the spec below, which `crates/quicken/src/scaling/outlier.rs` implements; the port's
masks are checked against the DIALS `cap5a` captures (scale parity doc, packet 5a).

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
package ships only the compiled modules; the source is
`https://github.com/cctbx/cctbx_project/archive/refs/tags/v2026.10.tar.gz`.

## The spec

The E² path is DIALS' `determine_Esq_outlier_index_arrays`
(outlier_rejection.py:80): `as_miller_array(unit_cell)` →
`quasi_normalisation` → reject rows where the quasi-normalised E² `> emax²`
(strictly; emax=10 → 100). The full chain below was reimplemented in Python
and compared **bit-exactly** (==, not ≈) against compiled cctbx-base 2026.10
with 0 mismatches (the ULP checklist at the end is the porting reference).

- **Unit cell (the hard part).** `as_miller_array`
  (Ih_table.py:836, `_reflection_table_to_iobs`) builds a `miller.set` from
  the table's **`asu_miller_index` column** (the packet-3 ASU map — the same
  one `quicken_index::scale_asu` reproduces) with
  `anomalous_flag=False`, under
  `crystal.symmetry(unit_cell, space_group,
  assert_is_compatible_unit_cell=False)`. `crystal.symmetry` is a Python
  class whose default `force_compatible_unit_cell=True` replaces the cell
  with `space_group().average_unit_cell(unit_cell)` — the
  **symmetry-averaged** cell, *not* the input cell (e.g. an orthorhombic
  group averages the angle cosines to exactly 0). Every downstream
  `d_star_sq` — the bin limits' padded range *and* the interpolation x —
  uses this averaged cell, so the Rust needs the **per-crystal unit cell**
  (from the expt) and the space group, and must reproduce the averaging
  chain (bit-exact):
  `G_avg = Σ_{op in smx_ order} tensor_transpose_transform(G, R)` (R the exact
  ±1/0 rotation; each of the 9 `ctt` terms a left-to-right 3-term dot) then a
  single `/n_ops`; `a=sqrt(G[0])`…, `alpha = acos((G[5]/b)/c)/pi_180` (note
  the `(G[5]/b)/c` division order); the **reciprocal** metric is built from
  reciprocal **parameters** (Kleber) with `r_cos = cos(acos(raw))` applied to
  the radian value (not `rad_as_deg`); `pi_180 = atan(1.)/45`,
  `rad_as_deg = x/pi_180`. Then
  `d_star_sq(h,k,l) = h²r[0]+k²r[1]+l²r[2]+2hk·r[3]+2hl·r[4]+2kl·r[5]`
  (left-to-right; = 1/d²).
- **`quasi_normalisation`** (dials/util/normalisation.py:7):
  `work = intensities.deep_copy()`; `work.data[work.data<0] = 0`;
  `n_refl_shells` = 20 if size>20000, 15 if >15000, else 10;
  `q = work.d_star_sq().data()` (from the averaged cell);
  `qmax,qmin = max,min`; `span=qmax-qmin`; `qmax += span*1e-6`;
  `qmin -= span*1e-6`; `step=(qmax-qmin)/n_refl_shells`;
  `setup_binner_d_star_sq_step(d_min=d_star_sq_as_d(qmin),
  d_max=d_star_sq_as_d(qmax), step, auto_binning=False)`;
  `N = intensity_quasi_normalisations()`; return `intensities.data()/N` —
  the division is on the **original** intensities, not `work`;
  `d_star_sq_as_d(q) = 1/sqrt(q)`.
- **binning** (cctbx/miller/bins.cpp:90): `qmin = 1/(d_max²)`,
  `qmax = 1/(d_min²)` (with `d_min/d_max` the padded d-values); limits are
  `qmin + k*step` for `k = 0,1,2,…` (recomputed per k, not accumulated) until
  `>= qmax`. A limit is `1/(d*d)` with `d = 1/sqrt(padded_q)`, so it can be
  **1 ULP off** from the padded q. A reflection with value q goes to bin 0 if
  `q < limits[0]`, else the smallest `i≥1` with `q < limits[i]`, else
  overflow; the 1e-6 padding guarantees 0 overflow.
- **`intensity_quasi_normalisations`** (cctbx/miller/__init__.py:3986, power 1):
  `epsilons = space_group().epsilon(indices)` — a **pure integer** count
  (sgtbx/miller.cpp:132) over the smx_ table: `1 + #{i ≥ 1 : op_i maps
  h→h, or (centric) h→−h}`. Two traps: (1) the C++ applies
  `miller_index * smx_[i].r()` with the index a **row vector**, i.e. the
  operation applied to `h` is **Rᵀ** — `hr[j] = Σ_k h[k]·R[k][j]`; for
  groups whose rotations are all symmetric (P1, D2, D2h) this coincides
  with R, but for e.g. hexagonal groups it differs (R3₂ (100): the row
  convention gives 1, the naive R convention gives 2); (2) the smx_ table
  holds the **representative** rotation matrices (`n_smx =
  order_z/(n_ltr·f_inv)` — for centric groups one of each Friedel pair,
  which is why the centric `h→−h` branch exists); Python's `sg.smx()` is
  exactly that table. For each real bin `i` in `1..n_bins_used`
  **inclusive** (empty or not): `v[i] = mean(I[i]/epsilons[i])` where
  `flex.mean(x) = (x[0]+…+x[n-1]) * (1.0/n)` (sequential sum, then
  **multiply by the reciprocal**, not divide), and `0.0` for an empty bin;
  then `N = binner().interpolate(v, 1)`.
- **`interpolate`** (cctbx/miller/bins.h:193, power 1) — **in `sqrt(q) = 1/d`
  space, not q-space** (`d_star_to_the(q,1) = sqrt(q)`). It runs over the
  **binner's own** `miller_indices_` (the set's ASU indices) and
  `unit_cell_` (the averaged cell): `x = sqrt(d_star_sq(unit_cell_,
  miller_indices_[i]))`; `i_bin` is the **precomputed** `bin_indices_[i]`
  (bins.cpp:144: built at setup by `get_i_bin` on the set's own d_star_sq —
  *not* an on-demand re-binning of the raw hkl); `c = centre[i_bin-1]`
  (0-based); `l_bin = max(i_bin-1, 1) if x < c else i_bin`; `s_bin =
  min(l_bin+1, n_bins_used)`; `l_bin = s_bin-1`; `N[i] =
  linear_interpolation(x, ctr[l_bin-1], ctr[s_bin-1], v[l_bin-1],
  v[s_bin-1])`. Bin centres: `a = sqrt(limits[0])`; per bin `b =
  sqrt(limits[i])`, `centre = a + (b-a)/2` (**`a+(b-a)/2`, not `(a+b)/2`**),
  then `a = b`.
- **`linear_interpolation(x,x1,x2,y1,y2)`** (scitbx/math/linear_interpolation.h:11):
  `dx = x2-x1; dy = y2-y1; return y1 + dy*(x-x1)/dx`.

**Threshold note.** The outlier decision is a **strict `> 100.0`** boolean,
and 100 is not tight on these fixtures, so the Rust does not need bit-exact E²
values — it needs them close enough that no reflection's decision flips. cos/sin
go through the same libm, so on a given machine `f64::cos`/`f64::sin` are
bit-identical to cctbx. Aim for the full chain above; if a shortcut is taken,
record any threshold-adjacent rows.

**Platform note (1 ULP).** The chain is bit-exact **on the machine the goldens
were verified on** (x86_64, compiled cctbx-base 2026.10) — `f64::cos`/`sin`/
`atan` and FMA codegen differ across machines, so elsewhere the same chain
differs by ~1 ULP in the near-zero reciprocal-metric components (the
decision-relevant components are bit-identical). The Rust
`e2_unit_cell_averaging_chain_is_bit_exact` test therefore asserts `==` on
x86_64 and a tolerance of 64 ULPs of the largest component elsewhere (never a
silent pass — a real regression still fails). The outlier masks themselves are
compared as sets (packet 5a), which is insensitive to this.

Rust: the per-crystal unit cell (from the expt's `real_space_a/b/c`, matching
dxtbx's `set_unit_cell` bit-for-bit) and the space group are on `Prepared`; the
averaging chain is in `crates/index::scale_asu`; `quasi_normalisation` is the
`e2` entry point in `crates/quicken/src/scaling/outlier.rs`. The miller array has
**one row per Ih row** (`miller.set` preserves the duplicate ASU indices), so the
per-bin means sum `I/ε` over all rows and the E² value is per row, constant within
a group. `Ih_table.as_miller_array` divides the table `intensity` by the model
scale (`Ih_table._reflection_table_to_iobs`, Ih_table.py:851), so `e2` takes
`intensity / g` per row (the example computes that division; the input JSON
carries the raw scaled values and `g`).
