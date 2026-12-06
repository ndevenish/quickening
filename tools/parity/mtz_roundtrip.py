"""Round-trip DIALS' merged MTZ files through quicken's MTZ writer (merge plan, packet 3).

For every `merged.mtz` in the DIALS merge captures (`fixtures/*/merge-1`, both entry
points and xia2's cut merges), dump DIALS' header values and columns with gemmi, write
them back out with `quicken_reflection::mtz` (the `mtz_rewrite` example), and check:

- the file is byte-identical to DIALS' (the writer follows gemmi's record formats);
- gemmi reads back the same title, history, cell, space group (CCP4 number, symbol,
  operations in order), datasets, column labels, types, dataset ids and values;
- iotbx reads back the same crystals, datasets, wavelength, cell, space group, column
  labels and types, and the same miller arrays, value by value.

The cell is DIALS' own double-precision cell (the median cell; the MTZ's CELL record
holds 4 decimals, and RESO is computed from the full cell): `best_unit_cell` from the
xia2 capture, else `determine_best_unit_cell` on the fixture's `run-1/scaled.expt`, as
`dials.merge` computes it. The space group goes in as cctbx's Hall symbol, as a
`.expt` holds it.

    $DIALS_PYTHON tools/parity/mtz_roundtrip.py $QUICKEN_PARITY_ROOT target/debug/examples/mtz_rewrite

Needs gemmi, iotbx and dials (any DIALS python). Prints one line per file and ends with
"MTZ ROUND TRIP: all files match".
"""

import argparse
import json
import math
import pathlib
import subprocess
import sys
import tempfile

import gemmi
import iotbx.mtz
import numpy as np


def best_cell(mtz_path, fixture):
    """DIALS' unit cell for this merge, in full precision."""
    for d in [mtz_path.parent, *mtz_path.parents]:
        cp = d / "checkpoints.json"
        if cp.exists():
            cell = json.loads(cp.read_text()).get("best_unit_cell")
            if cell:
                return [float(x) for x in cell]
        if d.name == "merge-1":
            break
    from dials.algorithms.scaling.scaling_library import determine_best_unit_cell
    from dxtbx.model.experiment_list import ExperimentListFactory

    expts = ExperimentListFactory.from_json_file(
        str(fixture / "run-1" / "scaled.expt"), check_format=False
    )
    return list(determine_best_unit_cell(expts).parameters())


def dump(src, cell, hall, out):
    m = gemmi.read_mtz_file(str(src))
    header = {
        "title": m.title,
        "history": list(m.history),
        "cell": cell,
        "hall": hall,
        "datasets": [
            {
                "project": d.project_name,
                "crystal": d.crystal_name,
                "dataset": d.dataset_name,
                "wavelength": d.wavelength,
            }
            for d in m.datasets
            if d.id != 0
        ],
        "columns": [
            {"label": c.label, "type": c.type, "dataset": c.dataset_id} for c in m.columns
        ],
    }
    (out / "header.json").write_text(json.dumps(header))
    data = np.ascontiguousarray(m.array, dtype="<f4")
    (out / "data.f32").write_bytes(data.tobytes())
    return m


def first_difference(a, b):
    """Where two files first differ: the header record if it is one."""
    n = min(len(a), len(b))
    i = next((k for k in range(n) if a[k] != b[k]), n)
    if i < 80:
        return f"file header byte {i}"
    start = (int.from_bytes(a[4:8], "little", signed=True) - 1) * 4
    if i < start:
        return f"data byte {i - 80}"
    r = start + (i - start) // 80 * 80
    return f"record {a[r:r + 80].decode('latin1').rstrip()!r} vs {b[r:r + 80].decode('latin1').rstrip()!r}"


def same_values(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return x.shape == y.shape and bool(np.all((x == y) | (np.isnan(x) & np.isnan(y))))


def compare_gemmi(a, b):
    fails = []

    def check(what, x, y):
        if x != y:
            fails.append(f"{what}: {x!r} vs {y!r}")

    check("title", a.title, b.title)
    check("history", list(a.history), list(b.history))
    check("cell", a.cell.parameters, b.cell.parameters)
    check("space group", a.spacegroup.xhm(), b.spacegroup.xhm())
    check("ccp4 number", a.spacegroup_number, b.spacegroup_number)
    check("symops", a.nsymop, b.nsymop)  # their order: the byte comparison
    for d, e in zip(a.datasets, b.datasets, strict=False):
        check(
            f"dataset {d.id}",
            (d.id, d.project_name, d.crystal_name, d.dataset_name, d.wavelength, d.cell.parameters),
            (e.id, e.project_name, e.crystal_name, e.dataset_name, e.wavelength, e.cell.parameters),
        )
    check("datasets", len(a.datasets), len(b.datasets))
    def columns(m):  # ranges as text, so that NaN (an all-missing column) compares equal
        return [(c.label, c.type, c.dataset_id, repr(c.min_value), repr(c.max_value)) for c in m.columns]

    check("columns", columns(a), columns(b))
    check("resolution", (a.resolution_high(), a.resolution_low()), (b.resolution_high(), b.resolution_low()))
    if not same_values(a.array, b.array):
        fails.append("column values differ")
    return fails


def compare_iotbx(a_path, b_path):
    fails = []
    a, b = iotbx.mtz.object(str(a_path)), iotbx.mtz.object(str(b_path))

    def check(what, x, y):
        if x != y:
            fails.append(f"iotbx {what}: {x!r} vs {y!r}")

    check("space group", a.space_group().type().hall_symbol(), b.space_group().type().hall_symbol())
    check("n refl", a.n_reflections(), b.n_reflections())
    for ca, cb in zip(a.crystals(), b.crystals(), strict=False):
        check("crystal", (ca.name(), ca.project_name(), ca.unit_cell_parameters()),
              (cb.name(), cb.project_name(), cb.unit_cell_parameters()))
        for da, db in zip(ca.datasets(), cb.datasets(), strict=False):
            check("dataset", (da.name(), da.wavelength()), (db.name(), db.wavelength()))
            check(
                "columns",
                [(c.label(), c.type()) for c in da.columns()],
                [(c.label(), c.type()) for c in db.columns()],
            )
    check("n crystals", a.n_crystals(), b.n_crystals())
    arrays_a, arrays_b = a.as_miller_arrays(), b.as_miller_arrays()
    check("arrays", [str(x.info()) for x in arrays_a], [str(x.info()) for x in arrays_b])
    for x, y in zip(arrays_a, arrays_b, strict=False):
        label = str(x.info())
        if not x.crystal_symmetry().is_identical_symmetry(y.crystal_symmetry()):
            fails.append(f"iotbx {label}: crystal symmetry differs")
        if list(x.indices()) != list(y.indices()):
            fails.append(f"iotbx {label}: indices differ")
        if not same_values(np.array(list(x.data())), np.array(list(y.data()))):
            fails.append(f"iotbx {label}: data differ")
        if (x.sigmas() is None) != (y.sigmas() is None) or (
            x.sigmas() is not None
            and not same_values(np.array(list(x.sigmas())), np.array(list(y.sigmas())))
        ):
            fails.append(f"iotbx {label}: sigmas differ")
    return fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=pathlib.Path, help="the parity bundle ($QUICKEN_PARITY_ROOT)")
    ap.add_argument("rewrite", type=pathlib.Path, help="the mtz_rewrite example binary")
    args = ap.parse_args()
    files = sorted((args.root / "fixtures").glob("*/merge-1/**/merged.mtz"))
    if not files:
        sys.exit(f"no merged.mtz under {args.root}/fixtures/*/merge-1")
    status = 0
    with tempfile.TemporaryDirectory() as tmp:
        for n, src in enumerate(files):
            fixture = src.parents[0]
            while fixture.name != "merge-1":
                fixture = fixture.parent
            fixture = fixture.parent
            name = str(src.relative_to(args.root / "fixtures"))
            work = pathlib.Path(tmp) / str(n)
            work.mkdir()
            hall = iotbx.mtz.object(str(src)).space_group().type().hall_symbol()
            original = dump(src, best_cell(src, fixture), hall, work)
            out = work / "out.mtz"
            subprocess.run(
                [str(args.rewrite), str(work / "header.json"), str(work / "data.f32"), str(out)],
                check=True,
            )
            fails = []
            a, b = src.read_bytes(), out.read_bytes()
            if a != b:
                fails.append(f"bytes differ ({len(a)} vs {len(b)}): {first_difference(a, b)}")
            fails += compare_gemmi(original, gemmi.read_mtz_file(str(out)))
            fails += compare_iotbx(src, out)
            if fails:
                status = 1
                print(f"  FAIL  {name}")
                for f in fails:
                    print(f"          {f}")
            else:
                print(
                    f"  ok    {name}: byte-identical, {original.nreflections} reflections, "
                    f"{len(original.columns)} columns, {original.spacegroup.xhm()}"
                )
    print("MTZ ROUND TRIP: all files match" if status == 0 else "MTZ ROUND TRIP: FAILURES")
    sys.exit(status)


if __name__ == "__main__":
    main()
