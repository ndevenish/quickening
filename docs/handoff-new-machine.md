# Moving `quicken scale` development to a machine without PAL access

State: branch `scaling` on origin (`github.com/ndevenish/quickening`). Packets 1–5b are
done and verified; next is packet 6 (outputs and merge), see `docs/quicken-scale-plan.md`
and `docs/quicken-scale-parity.md`.

## 1. Code

    git clone --recurse-submodules https://github.com/ndevenish/quickening.git
    cd quickening && git checkout scaling      # external/phil-rs must be populated

## 2. Toolchain

- Rust 1.100+ stable and a C toolchain. HDF5 2.2.0 is built from source and linked
  statically by default (needs cmake ≥ 3.26; `pixi run build|test|clippy` supplies it). Otherwise point `HDF5_DIR` at an HDF5 ≥ 2.0 install.
- A Python with **dials, dxtbx, numpy** (the comparators import `dials.array_family`).
  Any DIALS install works (`<dialsbin>/cctbx.python`); the pixi python has no numpy.
  The reference results came from DIALS 3.dev.1587-g9d87d99cd; a different version should
  still give the same checkpoints (they are recorded, not regenerated) but note the version.
- Packet 6 (`dials.merge` on outputs) additionally needs DIALS itself on the new machine.

## 3. Data

Copy `quicken-scale-parity-data.tar.gz` (the relocatable bundle) over and unpack anywhere:

    mkdir -p ~/parity && tar xzf quicken-scale-parity-data.tar.gz -C ~/parity
    export QUICKEN_PARITY_ROOT=~/parity

Nothing needs to be at the old `/pal/...` or `/tmp/cap5b-*` locations. The bundle holds
`fixtures/<case>/` and `captures/cap5b-*`. The old
doc commands' `root=…/quicken-scale-parity-v1/<case>` is now `$QUICKEN_PARITY_ROOT/fixtures/<case>`
and `/tmp/cap5b-…` is `$QUICKEN_PARITY_ROOT/captures/cap5b-…`.

## 4. Verify the move

    export DIALS_PYTHON=<dialsbin>/cctbx.python
    tools/parity/verify_all.sh          # BUILD="cargo" if not using pixi

Expected: ends with `ALL COMPARATORS RAN`; every packet prints matches; error model
219/219 on both error-fit fixtures and 68/68 on both failing-fit fixtures; the end-to-end
step prints `all N checks passed` for each fixture. That step needs each fixture's
`capfits/` directory and the `fixtures/ccp-partials` fixture (both added to the bundle
2026-12-05; bundles made earlier lack them).
The merge step prints `all 107 checks passed` for each fixture, with 10 informational
differences for the two Helsinki fixtures (crystal-vector ULPs, parity doc packet 6). It
runs `dials.merge` from the `DIALS_PYTHON` directory and needs `gemmi` in that python.
The last step (`tools/parity/merge_parity.sh`, `quicken merge` against the DIALS merge
captures) prints `all N checks passed` twice per capture and ends with `MERGE PARITY: all
captures match`. It needs the bundle's `fixtures/*/merge-1` (added 2026-12-06) and `h5py`
with `hdf5plugin` in that python. Before it, `tools/parity/mtz_roundtrip.py` rewrites every
DIALS `merged.mtz` there with quicken's MTZ writer and ends with `MTZ ROUND TRIP: all files
match` (needs `gemmi` and `iotbx`).
Unit tests: `pixi run test`.

## 5. What cannot move

- Re-capturing (`scale_pal.py prepare|run|capture5a|capture5b`) needs the PAL processed
  inputs (`proc/reduce/nproc20-experimental-v1`, `proc/integrate/quicken-v1`, the mask),
  raw data and the DIALS experimental build. Without them the saved fixtures are the
  ground truth; new packets that need new captures (packet 6 final columns, MTZ stats)
  must be captured on PAL first, or the needed integrated `.expt/.refl` copied over.
  Packet 6's reference outputs (`run-1/scaled.{expt,refl}`, `merged.mtz`, `merge.json`) ARE in the bundle.
- The docs still quote PAL absolute paths as history; they are not instructions for the new box.

## 6. Agent memory

Claude's memory (`~/.claude/projects/...`) is machine-local. Carry over the "scaling
milestone state" note by hand or just point the new session at this file and
`docs/quicken-scale-parity.md`.
