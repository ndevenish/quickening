"""F_mask oracle: mmtbx's bulk-solvent mask structure factors against quicken's.

    source /home/nickd/dist/dials; cctbx.python tools/parity/gen_fmask_oracle.py \
        [--pdb model.pdb --wavelength 0.9762 --d-min 1.4508163512635606] \
        [--work DIR] [--write-test-data crates/quicken/tests/data/fmask]

For every case it builds the `xray.structure` with cctbx, runs DIALS' path
(`mmtbx.utils.fmodel_from_xray_structure` with the fmodel master params,
`high_resolution = d_min`, `k_sol = 0.35`, `b_sol = 46`) and takes
`fm.fmodel.arrays.core.f_mask()`. It writes the structure as quicken's
`reference_fmask` example reads it, runs the example (release build) and reports:

- the mask grid (`n_real`) of both;
- the solvent assignment: the asu mask of `mmtbx.masks.asu_mask` (same
  structure, same parameters) expanded to the whole cell by the space group,
  against quicken's whole-cell mask, point by point; and the solvent counts
  against `contact_surface_fraction`/`accessible_surface_fraction · N`;
- the reflections with F_mask = 0;
- |ΔF| / max|F| per reflection (max and median).

The synthetic cases cover a monoclinic and a hexagonal cell, centred groups, an
atom on a special position, hydrogens, zero-occupancy atoms, an anomalous model
(Sasaki f′/f″) and two d_min values. With `--write-test-data` the synthetic cases
(structure, indices, expected F_mask, n_real and counts) are written as JSON for
quicken's unit tests.
"""

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def fmodel_f_mask(xrs, d_min, wavelength=None):
    from mmtbx.programs.fmodel import master_phil as fmodel_phil
    from mmtbx.utils import fmodel_from_xray_structure

    if wavelength:
        xrs.set_inelastic_form_factors(photon=wavelength, table="sasaki")
    params = fmodel_phil.extract()
    params.high_resolution = d_min
    params.fmodel.k_sol = 0.35
    params.fmodel.b_sol = 46.0
    if wavelength:
        params.wavelength = wavelength
    fm = fmodel_from_xray_structure(xrs, params=params)
    f_mask = fm.fmodel.arrays.core.f_mask()
    return fm, f_mask


def asu_mask_whole_cell(fm):
    """The asu mask mmtbx used, expanded by the space group to the whole cell."""
    from mmtbx import masks

    mgr = fm.fmodel.mask_manager
    xrs = mgr.xray_structure
    wrapper = masks.asu_mask(xray_structure=xrs, mask_params=mgr.mask_params)
    am = wrapper.asu_mask
    n = tuple(am.grid_size())
    total = n[0] * n[1] * n[2]
    data = wrapper.mask_data_whole_uc().as_numpy_array().reshape(n)
    asu_points = np.argwhere(data > 0)
    full = np.zeros(n, dtype=np.uint8)
    nn = np.array(n)
    for op in xrs.space_group().all_ops():
        r = np.array(op.r().num()).reshape(3, 3) // op.r().den()
        t = np.array(op.t().num()) * nn
        assert np.all(t % op.t().den() == 0)
        t //= op.t().den()
        p = (asu_points @ r.T + t) % nn
        full[p[:, 0], p[:, 1], p[:, 2]] = 1
    return {
        "n_real": n,
        "mask": full,
        "n_solvent": round(am.contact_surface_fraction * total),
        "n_accessible": round(am.accessible_surface_fraction * total),
        "asu_points": len(asu_points),
        "solvent_radius": mgr.mask_params.solvent_radius,
        "shrink_truncation_radius": mgr.mask_params.shrink_truncation_radius,
        "step": mgr.mask_params.step,
        "Fmask_res_high": mgr.mask_params.Fmask_res_high,
        "use_asu_masks": mgr.mask_params.use_asu_masks,
    }


def structure_json(xrs, indices, d_min):
    sc = xrs.scatterers()
    scatterers = []
    for s, site in zip(sc, xrs.sites_frac()):
        scatterers.append(
            {
                "label": s.label,
                "scattering_type": s.scattering_type,
                "site": list(site),
                "occupancy": s.occupancy,
                "u_iso": s.u_iso,
                "u_star": list(s.u_star) if s.flags.use_u_aniso() else None,
                "fp": s.fp,
                "fdp": s.fdp,
                "multiplicity": s.multiplicity(),
            }
        )
    return {
        "cell": list(xrs.unit_cell().parameters()),
        "hall": xrs.space_group_info().type().hall_symbol().strip(),
        "scatterers": scatterers,
        "indices": [list(h) for h in indices],
        "d_min": d_min,
    }


def synthetic(name, cell, sg, n_atoms, seed, extras=()):
    from cctbx import crystal, xray

    rng = random.Random(seed)
    cs = crystal.symmetry(unit_cell=cell, space_group_symbol=sg)
    sps = cs.special_position_settings(min_distance_sym_equiv=0.5)
    types = ["C", "C", "C", "N", "O", "O", "S"]
    scatterers = []
    for i in range(n_atoms):
        scatterers.append(
            xray.scatterer(
                label=f"A{i}",
                scattering_type=rng.choice(types),
                site=(rng.random(), rng.random(), rng.random()),
                u=rng.uniform(0.1, 0.5),
                occupancy=rng.choice([1.0, 1.0, 1.0, 0.5]),
            )
        )
    for label, stype, site, occ in extras:
        scatterers.append(xray.scatterer(label=label, scattering_type=stype, site=site, u=0.2, occupancy=occ))
    xrs = xray.structure(special_position_settings=sps, scatterers=xray.flex.xray_scatterer(scatterers))
    return xrs


def cases(args):
    out = []
    hydrogens_and_zero = [
        ("H1", "H", (0.31, 0.42, 0.13), 1.0),
        ("H2", "H", (0.62, 0.11, 0.77), 1.0),
        ("D1", "D", (0.12, 0.81, 0.47), 1.0),
        ("Z1", "C", (0.52, 0.52, 0.52), 0.0),
        ("Z2", "O", (0.71, 0.27, 0.39), 0.0),
    ]
    out.append(
        dict(
            name="p21_mono",
            build=lambda: synthetic(
                "p21", (24.1, 18.3, 21.7, 90, 104.3, 90), "P 1 21 1", 60, 1,
                hydrogens_and_zero + [("SP1", "Zn", (0.0, 0.25, 0.5), 1.0)],
            ),
            d_mins=[2.0, 1.4],
            wavelength=None,
        )
    )
    out.append(
        dict(
            name="p61_hex",
            build=lambda: synthetic(
                "hex", (19.7, 19.7, 31.3, 90, 90, 120), "P 61", 30, 2,
                [("SP2", "Fe", (0.4, 0.8, 0.25), 1.0)] + hydrogens_and_zero,
            ),
            d_mins=[2.5],
            wavelength=None,
        )
    )
    out.append(
        dict(
            name="c2_anom",
            build=lambda: synthetic(
                "c2", (31.2, 17.4, 19.9, 90, 98.7, 90), "C 1 2 1", 40, 3,
                [("SP3", "Fe", (0.0, 0.37, 0.0), 1.0), ("SP4", "S", (0.5, 0.12, 0.5), 1.0)] + hydrogens_and_zero,
            ),
            d_mins=[1.8],
            wavelength=0.9762,
        )
    )
    out.append(
        dict(
            name="i222",
            build=lambda: synthetic(
                "i222", (22.3, 26.1, 19.4, 90, 90, 90), "I 2 2 2", 25, 4,
                [("SP5", "O", (0.0, 0.0, 0.3), 1.0), ("SP6", "O", (0.25, 0.25, 0.25), 1.0)],
            ),
            d_mins=[2.2],
            wavelength=None,
        )
    )
    out.append(
        dict(
            name="r3_hex",
            build=lambda: synthetic("r3", (27.5, 27.5, 18.2, 90, 90, 120), "R 3 :H", 20, 5, [("SP7", "Zn", (0, 0, 0.4), 1.0)]),
            d_mins=[2.0],
            wavelength=None,
        )
    )
    out.append(
        dict(
            name="p1_tric",
            build=lambda: synthetic("p1", (17.1, 19.6, 22.3, 77.2, 81.5, 68.9), "P 1", 70, 6, hydrogens_and_zero),
            d_mins=[2.0],
            wavelength=None,
        )
    )
    if args.pdb:
        import iotbx.pdb

        out.append(
            dict(
                name=Path(args.pdb).stem,
                build=lambda: iotbx.pdb.hierarchy.input(str(args.pdb)).xray_structure_simple(),
                d_mins=[args.d_min],
                wavelength=args.wavelength,
                big=True,
            )
        )
    return out


def run_case(name, xrs, d_min, wavelength, work, example, write_test_data):
    fm, f_mask = fmodel_f_mask(xrs, d_min, wavelength)
    indices = list(f_mask.indices())
    want = f_mask.data().as_numpy_array()
    ref = asu_mask_whole_cell(fm)
    case = structure_json(xrs, indices, d_min)
    case_path = work / f"{name}.json"
    case_path.write_text(json.dumps(case))
    fm_path = work / f"{name}_fmask.npy"
    mask_path = work / f"{name}_mask.npy"
    proc = subprocess.run([str(example), str(case_path), str(fm_path), str(mask_path)], capture_output=True, text=True)
    if proc.returncode:
        print(proc.stderr)
        raise SystemExit(f"{name}: reference_fmask failed")
    summary = json.loads(proc.stdout)
    got = np.load(fm_path)
    got = got[:, 0] + 1j * got[:, 1]
    mask = np.load(mask_path)

    d = np.array(f_mask.d_spacings().data())
    zero_want = want == 0
    zero_got = got == 0
    rel = np.abs(got - want) / np.abs(want).max()
    nz = ~zero_want
    rel_nz = np.abs(got - want)[nz] / np.abs(want[nz])
    mismatched = int(np.count_nonzero(mask != ref["mask"])) if mask.shape == ref["mask"].shape else -1
    report = {
        "case": name,
        "d_min": d_min,
        "anomalous": f_mask.anomalous_flag(),
        "n_reflections": len(indices),
        "n_real": [ref["n_real"], summary["n_real"]],
        "n_solvent": [ref["n_solvent"], summary["n_solvent"], int(ref["mask"].sum())],
        "n_accessible": [ref["n_accessible"], summary["n_accessible"]],
        "mask_points_differing": mismatched,
        "zero_set_equal": bool(np.array_equal(zero_want, zero_got)),
        "n_nonzero": int(nz.sum()),
        "min_d_nonzero": float(d[nz].min()) if nz.any() else None,
        "rel_max_over_maxF": float(rel.max()),
        "rel_median_over_maxF": float(np.median(rel[nz])) if nz.any() else 0.0,
        "rel_per_reflection_max": float(rel_nz.max()) if nz.any() else 0.0,
        "rel_per_reflection_median": float(np.median(rel_nz)) if nz.any() else 0.0,
        "quicken_seconds": summary["f_mask_seconds"],
        "mask_params": {k: ref[k] for k in ("use_asu_masks", "solvent_radius", "shrink_truncation_radius", "step", "Fmask_res_high")},
    }
    print(json.dumps(report))
    if write_test_data:
        case["expected"] = {
            "n_real": list(ref["n_real"]),
            "n_solvent": ref["n_solvent"],
            "n_accessible": ref["n_accessible"],
            "f_mask": [[float(v.real), float(v.imag)] for v in want],
        }
        tag = f"{name}_d{d_min:g}".replace(".", "p")
        (Path(write_test_data) / f"{tag}.json").write_text(json.dumps(case, separators=(",", ":")))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdb", type=Path)
    parser.add_argument("--wavelength", type=float)
    parser.add_argument("--d-min", type=float)
    parser.add_argument("--work", type=Path, default=Path("/tmp/claude-1000/s/436653386064/scratchpad/fmask"))
    parser.add_argument("--write-test-data", type=Path)
    parser.add_argument("--only")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if args.write_test_data:
        args.write_test_data.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cargo", "build", "--release", "-q", "-p", "quicken", "--example", "reference_fmask"], cwd=REPO, check=True)
    example = REPO / "target" / "release" / "examples" / "reference_fmask"
    ok = True
    for c in cases(args):
        if args.only and c["name"] != args.only:
            continue
        for d_min in c["d_mins"]:
            r = run_case(
                c["name"], c["build"](), d_min, c["wavelength"], args.work, example,
                None if c.get("big") else args.write_test_data,
            )
            ok &= (
                r["n_real"][0] == tuple(r["n_real"][1])
                and r["mask_points_differing"] == 0
                and r["n_solvent"][0] == r["n_solvent"][1]
                and r["zero_set_equal"]
                and r["rel_max_over_maxF"] < 1e-9
            )
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
