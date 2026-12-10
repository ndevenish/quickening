"""Oracle for quicken's FFT structure factors (`reference::fcalc`).

    source /home/nickd/dist/dials; cctbx.python tools/parity/gen_fcalc_oracle.py \
        <out-dir> [--pdb MODEL --d-min D [--wavelength W]] [--synthetic] \
        [--test-data DIR]

For each case it builds an `xray.structure` with cctbx, drives mmtbx exactly as
DIALS' `dials.util.reference._mmtbx_intensity_from_structure` does
(`set_inelastic_form_factors(photon=W, table="sasaki")`, then
`mmtbx.utils.fmodel_from_xray_structure` with the fmodel master params,
`high_resolution = d_min`), and takes `fm.fmodel.arrays.core.f_calc`. It writes
the structure as the `xray_structure` holds it (sites, ADPs, occupancies,
scattering types, f', f'', multiplicities) with the Miller indices and `d_min`
to `<case>.json`, runs `reference_fcalc` (the quicken example) on it and reports
per reflection |ΔF| / max|F| and |ΔF| / |F|. It also compares the sampling
statistics of cctbx's `sampled_model_density` (grid, u_extra, rho_cutoff,
sampling boxes, exponent table size) with quicken's.

`--test-data DIR` also writes the small synthetic cases with their F_calc as
`DIR/fcalc_<case>.json` for quicken's unit tests.
"""

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def fmodel_f_calc(xrs, d_min, wavelength):
    """DIALS' model path, up to f_calc."""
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
    return fm.fmodel.arrays.core.f_calc


def sampling_stats(xrs, miller_set):
    """cctbx's sampled_model_density for the same manager mmtbx builds."""
    from cctbx.xray import ext
    from cctbx.xray.structure_factors.from_scatterers import from_scatterers

    m = from_scatterers(miller_set=miller_set, cos_sin_table=False, grid_resolution_factor=1 / 3.0)
    m.setup_fft()
    sd = ext.sampled_model_density(
        unit_cell=xrs.unit_cell(),
        scatterers=xrs.scatterers(),
        scattering_type_registry=xrs.scattering_type_registry(),
        fft_n_real=m.rfft().n_real(),
        fft_m_real=m.rfft().m_real(),
        wing_cutoff=m.wing_cutoff(),
        exp_table_one_over_step_size=m.exp_table_one_over_step_size(),
        force_complex=m.force_complex(),
        sampled_density_must_be_positive=m.sampled_density_must_be_positive(),
        tolerance_positive_definite=m.tolerance_positive_definite(),
        **m.sampling_params(),
    )
    return {
        "d_min": m.d_min(),
        "n_real": list(m.rfft().n_real()),
        "u_base": sd.u_base(),
        "u_min": sd.u_min(),
        "u_extra": sd.u_extra(),
        "rho_cutoff": sd.rho_cutoff(),
        "anomalous": sd.anomalous_flag(),
        "n_contributing_scatterers": sd.n_contributing_scatterers(),
        "n_anomalous_scatterers": sd.n_anomalous_scatterers(),
        "exp_table_size": sd.exp_table_size(),
        "max_sampling_box_n_points": sd.max_sampling_box_n_points(),
        "sum_sampling_box_n_points": sd.sum_sampling_box_n_points(),
        "max_sampling_box_edges": list(sd.max_sampling_box_edges()),
        "excessive_sampling_radius_i_seqs": list(sd.excessive_sampling_radius_i_seqs()),
    }


def structure_json(xrs):
    scatterers = []
    uc = xrs.unit_cell()
    for sc in xrs.scatterers():
        aniso = sc.flags.use_u_aniso()
        if aniso and sc.flags.use_u_iso():
            raise RuntimeError(f"{sc.label}: both u_iso and u_aniso set; not supported")
        scatterers.append(
            {
                "label": sc.label,
                "scattering_type": sc.scattering_type,
                "site": list(sc.site),
                "occupancy": sc.occupancy,
                "u_iso": sc.u_iso if sc.flags.use_u_iso() else 0.0,
                "u_star": list(sc.u_star) if aniso else None,
                "fp": sc.fp,
                "fdp": sc.fdp,
                "multiplicity": sc.multiplicity(),
            }
        )
    del uc
    return {
        "cell": list(xrs.unit_cell().parameters()),
        "hall": xrs.space_group_info().type().hall_symbol().strip(),
        "scatterers": scatterers,
    }


def synthetic_cases():
    """Small structures covering the paths of the sampling and the symmetry sum."""
    from cctbx import adptbx, crystal, xray
    from cctbx.array_family import flex

    def build(name, cell, sg, atoms, d_min, wavelength, seed):
        rng = random.Random(seed)
        cs = crystal.symmetry(unit_cell=cell, space_group_symbol=sg)
        sps = cs.special_position_settings(min_distance_sym_equiv=0.5)
        scs = flex.xray_scatterer()
        for i, a in enumerate(atoms):
            site = a.get("site") or (rng.random(), rng.random(), rng.random())
            b = a.get("b", rng.uniform(8, 40))
            sc = xray.scatterer(
                label=f"{a['type']}{i}",
                site=site,
                u=adptbx.b_as_u(b),
                occupancy=a.get("occ", 1.0),
                scattering_type=a["type"],
            )
            if a.get("aniso"):
                u_iso = adptbx.b_as_u(b)
                u_cart = [u_iso * rng.uniform(0.6, 1.6) for _ in range(3)] + [
                    u_iso * rng.uniform(-0.2, 0.2) for _ in range(3)
                ]
                sc.u_star = adptbx.u_cart_as_u_star(cs.unit_cell(), u_cart)
                sc.flags.set_use_u_iso(False)
                sc.flags.set_use_u_aniso(True)
            scs.append(sc)
        xrs = xray.structure(special_position_settings=sps, scatterers=scs)
        return name, xrs, d_min, wavelength

    def mix(n, seed, hydrogens=True, extra=()):
        rng = random.Random(seed)
        types = ["C", "C", "C", "N", "O", "O", "S"] + (["H", "H"] if hydrogens else [])
        atoms = [{"type": rng.choice(types)} for _ in range(n)]
        for i in range(0, n, 7):
            atoms[i]["aniso"] = True
        atoms[3]["occ"] = 0.0
        atoms[4]["occ"] = 0.45
        atoms[5]["site"] = (0.9995, 0.0004, 0.5)  # at a cell edge
        atoms[6]["b"] = 2.0  # sharp
        atoms[8]["b"] = 120.0  # broad
        return atoms + list(extra)

    yield build("p21_noanom", (31.0, 42.5, 36.2, 90, 104.5, 90), "P 1 21 1", mix(40, 1), 2.1, None, 11)
    yield build("p21_anom", (31.0, 42.5, 36.2, 90, 104.5, 90), "P 1 21 1", mix(40, 2, extra=[{"type": "Fe"}, {"type": "Zn"}]), 1.7, 0.9762, 12)
    yield build("p31_anom", (40.1, 40.1, 55.3, 90, 90, 120), "P 31", mix(45, 3, extra=[{"type": "Se"}]), 1.9, 0.9795, 13)
    yield build("p61_noanom", (45.0, 45.0, 70.0, 90, 90, 120), "P 61", mix(30, 4), 2.5, None, 14)
    # Special positions on the 2-fold of C2 (x, y, z) -> (-x, y, -z) and in I222.
    yield build(
        "c2_special_anom",
        (62.0, 41.0, 33.0, 90, 96.0, 90),
        "C 1 2 1",
        mix(35, 5, extra=[{"type": "Zn", "site": (0.0, 0.31, 0.0)}, {"type": "O", "site": (0.5, 0.12, 0.0), "aniso": True}]),
        2.0,
        1.2,
        15,
    )
    yield build(
        "i222_special",
        (50.0, 58.0, 66.0, 90, 90, 90),
        "I 2 2 2",
        mix(30, 6, extra=[{"type": "S", "site": (0.0, 0.0, 0.2)}, {"type": "Fe", "site": (0.25, 0.25, 0.25)}]),
        2.3,
        None,
        16,
    )
    # Centric groups, without and with anomalous scattering.
    yield build("p21c_noanom", (28.0, 33.0, 40.0, 90, 98.0, 90), "P 1 21/c 1", mix(30, 7), 2.2, None, 17)
    yield build(
        "p21c_anom",
        (28.0, 33.0, 40.0, 90, 98.0, 90),
        "P 1 21/c 1",
        mix(30, 8, extra=[{"type": "Fe", "site": (0.0, 0.5, 0.5)}]),
        2.0,
        1.0,
        18,
    )
    yield build("p1_triclinic_anom", (25.0, 30.0, 34.0, 78.0, 85.0, 101.0), "P 1", mix(30, 9, extra=[{"type": "S"}]), 1.8, 0.9, 19)
    # Small versions for the committed unit-test data.
    yield build(
        "small_p21c_anom",
        (18.0, 21.0, 24.0, 90, 101.0, 90),
        "P 1 21/c 1",
        mix(14, 21, extra=[{"type": "Fe", "site": (0.0, 0.5, 0.5)}]),
        2.6,
        0.9762,
        31,
    )
    yield build(
        "small_c2_anom",
        (30.0, 20.0, 18.0, 90, 95.0, 90),
        "C 1 2 1",
        mix(14, 22, extra=[{"type": "Zn", "site": (0.0, 0.31, 0.0), "aniso": True}]),
        2.8,
        1.2,
        32,
    )
    yield build("small_p31", (22.0, 22.0, 30.0, 90, 90, 120), "P 31", mix(14, 23), 2.6, None, 33)
    # Low resolution: the manager's d_min >= 5 customisation.
    yield build("p212121_lowres", (40.0, 50.0, 60.0, 90, 90, 90), "P 21 21 21", mix(40, 10), 6.0, 0.9762, 20)


def run_case(name, xrs, d_min, wavelength, out_dir, binary):
    f_calc = fmodel_f_calc(xrs, d_min, wavelength)
    data = structure_json(xrs)
    data["indices"] = [list(h) for h in f_calc.indices()]
    data["d_min"] = d_min
    try:
        stats = sampling_stats(xrs, f_calc)
    except AttributeError as e:  # cctbx before sampling_params (e.g. PAL's)
        print(f"sampling statistics unavailable: {e}")
        stats = None
    f_ref = np.array(f_calc.data()).astype(complex)
    data_path = out_dir / f"{name}.json"
    data_path.write_text(json.dumps(data))
    out_path = out_dir / f"{name}.npy"
    result = subprocess.run([str(binary), str(data_path), str(out_path)], check=True, capture_output=True, text=True)
    ours_stats = json.loads(result.stdout)
    f = np.load(out_path)
    f = f[:, 0] + 1j * f[:, 1]
    diff = np.abs(f - f_ref)
    rel_max = diff / np.abs(f_ref).max()
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_each = diff / np.abs(f_ref)
    rel_each = rel_each[np.abs(f_ref) > 0]
    mismatched = {
        k: (v, ours_stats.get(k))
        for k, v in (stats or {}).items()
        if (ours_stats.get(k) != v if not isinstance(v, float) else abs(ours_stats.get(k) - v) > 1e-12 * max(1, abs(v)))
    }
    print(
        f"{name:20s} n={len(f):7d} anom={(stats or {}).get('anomalous')!s:5s} grid={ours_stats.get('n_real')} "
        f"|dF|/max|F|: max {rel_max.max():.2e} median {np.median(rel_max):.2e}  "
        f"|dF|/|F|: max {rel_each.max():.2e} median {np.median(rel_each):.2e}  "
        f"time {ours_stats['seconds']:.3f}s"
    )
    if mismatched:
        print(f"    stats differ (cctbx, quicken): {mismatched}")
    return data, f_ref, rel_max.max()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--pdb", type=Path)
    parser.add_argument("--d-min", type=float)
    parser.add_argument("--wavelength", type=float)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--test-data", type=Path)
    parser.add_argument("--binary", type=Path, default=REPO / "target/release/examples/reference_fcalc")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cargo", "build", "--release", "-p", "quicken", "--example", "reference_fcalc"], cwd=REPO, check=True)
    worst = 0.0
    if args.pdb:
        import iotbx.pdb

        xrs = iotbx.pdb.hierarchy.input(str(args.pdb)).xray_structure_simple()
        _, _, w = run_case(args.pdb.stem, xrs, args.d_min, args.wavelength, args.out_dir, args.binary)
        worst = max(worst, w)
    if args.synthetic or args.test_data:
        for name, xrs, d_min, wavelength in synthetic_cases():
            data, f_ref, w = run_case(name, xrs, d_min, wavelength, args.out_dir, args.binary)
            worst = max(worst, w)
            if args.test_data and name in TEST_CASES:
                data["f_calc"] = [[float(v.real), float(v.imag)] for v in f_ref]
                path = args.test_data / f"fcalc_{name}.json"
                path.write_text(json.dumps(data, separators=(",", ":")))
                print(f"    wrote {path} ({path.stat().st_size} bytes)")
    print(f"worst |dF|/max|F|: {worst:.2e}")
    sys.exit(0 if worst < 1e-9 else 1)


# The cases committed for unit tests (kept small).
TEST_CASES = ("small_p21c_anom", "small_c2_anom", "small_p31", "p212121_lowres")

if __name__ == "__main__":
    main()
