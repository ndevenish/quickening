"""Compare quicken's PDB model reading with iotbx's `xray_structure_simple`.

    compare_reference_structure.py <reference_structure-binary> <model.pdb> [wavelength]

Run with `cctbx.python`. Builds the structure as DIALS does for a model
reference (`pdb.hierarchy.input(file).xray_structure_simple()`, then
`set_inelastic_form_factors(photon=wavelength, table="sasaki")` when a
wavelength is given), runs the quicken example on the same file and compares
every scatterer as a multiset keyed by label: scattering type and multiplicity
exactly; site, u_iso, u_star, occupancy, fp and fdp to 1e-12 absolute. The exit
status is non-zero on any difference.
"""

import json
import subprocess
import sys
from collections import defaultdict

import iotbx.pdb


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    binary, model = sys.argv[1], sys.argv[2]
    wavelength = float(sys.argv[3]) if len(sys.argv) == 4 else None
    xrs = iotbx.pdb.hierarchy.input(model).xray_structure_simple()
    if wavelength:
        xrs.set_inelastic_form_factors(photon=wavelength, table="sasaki")
    args = [binary, model] + ([sys.argv[3]] if wavelength else [])
    mine = json.loads(subprocess.run(args, check=True, capture_output=True, text=True).stdout)
    failures = []
    from cctbx import sgtbx

    hall = xrs.space_group().type().hall_symbol().strip()
    if sgtbx.space_group(mine["hall"]) != xrs.space_group():
        failures.append(f"space group {mine['hall']!r} != {hall!r}")
    cell = xrs.unit_cell().parameters()
    if max(abs(a - b) for a, b in zip(cell, mine["cell"])) > 1e-12:
        failures.append(f"cell {mine['cell']} != {cell}")
    theirs = defaultdict(list)
    for sc in xrs.scatterers():
        theirs[sc.label.strip()].append(sc)
    if len(mine["scatterers"]) != xrs.scatterers().size():
        failures.append(f"{len(mine['scatterers'])} scatterers, iotbx {xrs.scatterers().size()}")
    worst = defaultdict(float)
    for m in mine["scatterers"]:
        candidates = theirs.get(m["label"].strip())
        if not candidates:
            failures.append(f"{m['label']}: not in iotbx's structure")
            continue
        sc = candidates.pop(0)
        if m["scattering_type"] != sc.scattering_type:
            failures.append(f"{m['label']}: type {m['scattering_type']} != {sc.scattering_type}")
        if m["multiplicity"] != sc.multiplicity():
            failures.append(f"{m['label']}: multiplicity {m['multiplicity']} != {sc.multiplicity()}")
        pairs = {
            "site": (m["site"], sc.site),
            "occupancy": ([m["occupancy"]], [sc.occupancy]),
            "fp": ([m["fp"]], [sc.fp]),
            "fdp": ([m["fdp"]], [sc.fdp]),
        }
        if sc.flags.use_u_aniso():
            pairs["u_star"] = (m["u_star"] or [0] * 6, sc.u_star)
        else:
            pairs["u_iso"] = ([m["u_iso"]], [sc.u_iso])
        for name, (a, b) in pairs.items():
            d = max(abs(x - y) for x, y in zip(a, b))
            worst[name] = max(worst[name], d)
            if d > 1e-12:
                failures.append(f"{m['label']}: {name} {a} != {list(b)}")
    print(f"{len(mine['scatterers'])} scatterers; largest absolute differences {dict(worst)}")
    for f in failures[:20]:
        print("  " + f)
    if failures:
        sys.exit(f"FAILED: {len(failures)} differences")
    print("all scatterers match")


if __name__ == "__main__":
    main()
