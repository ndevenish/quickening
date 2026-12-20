# Symmetry terminal preview

Preview the captured 8BXT report in a colour terminal from the repository root.

```sh
cat docs/quicken-symmetry.ansi
```

The report goes to stdout. Progress, warnings and errors go to stderr.
With the default `--color=auto`, redirection gives plain text. Use
`NO_COLOR=1` to disable colour or `CLICOLOR_FORCE=1` to keep it when
redirecting. An explicit `--color=always` or `--color=never` takes precedence.

```sh
quicken symmetry integrated.expt integrated.refl --color=always > report.ansi
cat report.ansi
```

Green bars indicate scores of at least 0.75, amber bars start at 0.25,
and grey bars cover lower scores. These thresholds only affect the display.
A green triangle marks the selected group even when its score is low.
Cyan highlights headings and selected basis changes. Bold white marks the
final space group and unit cells.

## Plain text

Captured from `quicken symmetry integrated.expt integrated.refl nproc=12` at 80 columns.

## 8BXT · Hexagonal symmetry and screw-axis tests

```text
  Rotation symmetry ────────────────────────────────────────────────────────────
  1 sweep   ·   analysis limit 1.885 Å
  Unrelated pairs 20000   CC 0.321
  Expected CC 0.848   σ(CC) ≈ 0.633 / √N

  Symmetry elements ────────────────────────────────────────────────────────────
  Operator              CC    Z-CC     Pairs  Likelihood
  x,y,z              0.954    9.54    508884  │███████████████████▎    │  80.0%
  x,-y-z,y           0.959    9.59    996010  │███████████████████▏    │  79.7%
  x,-z,y+z           0.962    9.62    996392  │███████████████████▏    │  79.5%
  x,-y,-z            0.962    9.62    497940  │███████████████████     │  79.4%
  -x,y+z,-z          0.335    3.35    497758  │██▉                     │  11.9%
  -x,-y,y+z          0.334    3.34    497862  │██▉                     │  11.9%
  -x,y,-y-z          0.334    3.34    497884  │██▉                     │  11.8%
  -x,-y-z,z          0.333    3.33    500032  │██▉                     │  11.8%
  -x,z,y             0.333    3.33    497752  │██▉                     │  11.8%
  -x,-z,-y           0.331    3.31    500250  │██▉                     │  11.7%

  Laue groups ──────────────────────────────────────────────────────────────────
    Group         Likelihood                              Δ°  Reindex (sweep 1)
  ▶ P 6/m         │████████████████████▌   │  85.6%    0.011  c,b-c,-a
    P -3          │█▍                      │   5.7%    0.008  c,b-c,-a
    P 1 2/m 1     │█▍                      │   5.7%    0.011  -b+c,-a,-c
    P -1          │▍                       │   1.5%    0.000  -a,b-c,-c
    I 1 2/m 1     │                        │   0.2%    0.010  -a,b-c,a-b-c
    I 1 2/m 1     │                        │   0.2%    0.010  a,c,-a-2*b+c
    C 1 2/m 1     │                        │   0.2%    0.006  -c,-2*b+c,-a
    C 1 2/m 1     │                        │   0.2%    0.005  -b+c,b+c,-a
    C 1 2/m 1     │                        │   0.2%    0.011  b,b-2*c,-a
    I 1 2/m 1     │                        │   0.2%    0.001  a,b,-a-b+2*c
    C m m m       │                        │   0.1%    0.011  -c,-2*b+c,-a
    C m m m       │                        │   0.1%    0.011  b-c,-b-c,-a
    C m m m       │                        │   0.1%    0.011  b,b-2*c,-a
    P -3 m 1      │                        │   0.0%    0.010  c,b-c,-a
    P -3 1 m      │                        │   0.0%    0.011  c,b-c,-a
    P 6/m m m     │                        │   0.0%    0.011  c,b-c,-a
  Selected P 6/m   ·   confidence 0.827

  Systematic absences ──────────────────────────────────────────────────────────
  Axis / repeat Present  Absent  Score
  c / 6               5      26  │████████████████████████│ 1.000
  c / 3              10      21  │████████████████████████│ 1.000
  c / 2              15      16  │████████████████████████│ 1.000

    Space group   Score
    P 6           │                        │ 0.000
  ▶ P 61          │████████████████████████│ 1.000
    P 62          │                        │ 0.000
    P 63          │                        │ 0.000
  Equal score for enantiomorph P 65

  Result ───────────────────────────────────────────────────────────────────────
  Space group P 61   ·   Hall P 61
  Sweep 1   →   c,b-c,-a
    133.671  133.671  58.509 Å    90.00°  90.00°  120.00°
```

## 1VQR · Four rotation sweeps

```text
  Rotation symmetry ────────────────────────────────────────────────────────────
  4 sweeps   ·   analysis limit 1.713 Å
  Unrelated pairs 20000   CC 0.288
  Expected CC 0.863   σ(CC) ≈ 0.819 / √N

  Symmetry elements ────────────────────────────────────────────────────────────
  Operator              CC    Z-CC     Pairs  Likelihood
  x,y,z              0.888    8.88    306536  │████████████████████▋   │  86.1%
  -y,-x,-z           0.895    8.95     70799  │████████████████████▋   │  85.9%

  Laue groups ──────────────────────────────────────────────────────────────────
    Group         Likelihood                              Δ°  Reindex (sweep 1)
  ▶ I 1 2/m 1     │████████████████████▋   │  85.9%    0.037  -c,a-b,-a-b+c
    P -1          │███▍                    │  14.1%    0.000  a,b,c
  Selected I 1 2/m 1   ·   confidence 0.786

  Systematic absences ──────────────────────────────────────────────────────────
  No applicable screw-axis tests for I 1 2/m 1

  Result ───────────────────────────────────────────────────────────────────────
  Space group I 1 2 1   ·   Hall C 2y (x,y,-x+z)
  Sweep 1   →   -c,a-b,-a-b+c
    96.753  121.931  111.222 Å    90.00°  107.92°  90.00°
  Sweep 2   →   -c,a-b,-a-b+c
    96.857  122.008  111.313 Å    90.00°  107.91°  90.00°
  Sweep 3   →   -c,a-b,-a-b+c
    96.748  121.925  111.216 Å    90.00°  107.92°  90.00°
  Sweep 4   →   -c,a-b,-a-b+c
    96.857  122.008  111.313 Å    90.00°  107.91°  90.00°
```
