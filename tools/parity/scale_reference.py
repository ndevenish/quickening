"""Capture DIALS scaling against a reference (packet 8) with the installed DIALS.

    scale_reference.py reset-pdb <in.pdb> <out.pdb> <abc>
    scale_reference.py derive-mtz <merged.mtz> <out-dir>
    scale_reference.py capture <fixture> <reference> <output> [--sf-algorithm fft|direct]
    scale_reference.py intensities <model.pdb> <output.npz> --d-min D --wavelength W

`reset-pdb` re-sets a model into another basis (e.g. `c,-b,a`) and then to the
space group's reference setting, so a public model can serve as the reference
for a fixture indexed in another axis order. `derive-mtz` writes reduced copies
of a merged MTZ (`imean.mtz`: IMEAN/SIGIMEAN only; `f.mtz`: F/SIGF only;
`anomalous.mtz`: I(+)/SIGI(+)/I(-)/SIGI(-) only) to exercise DIALS' column
choice.

`capture` runs `ScalingAlgorithm` on a fixture's `input-{0,1,...}` pairs with the
settings xia2's `scale_against_reference` gives it (no `best_unit_cell`: it only
sets the median cell for resolution cuts, and there are none) and writes:

- `scale.phil`: the PHIL diff, which `quicken scale` also takes;
- `reference.npz`: the reference table DIALS builds (`miller_index`,
  `intensity`, `variance` (absent for a model), `d`) and the small-scale
  cutoff it resolves from `Auto`;
- `initial.npz`: per dataset, the suitable rows' keys, the cold-start outlier
  mask and the intensity-range selection;
- `fits.json`/`fits.npz`: every per-crystal fixed-Ih refinement (dataset,
  starting and final vectors, journal, stop reason; the fit rows' keys,
  intensities, weights and target Ih);
- `outliers.npz`: the outlier mask over every dataset's suitable rows after
  each targeted round;
- `error-models.json`: the error model after each error-model pass;
- `scaled.{expt,refl}`.

`intensities` writes mmtbx's model intensities (DIALS' `fmodel` path) and their
parts: `f_calc` by FFT and by direct summation, `f_mask`, `k_mask`, the final
`f_model` intensities, and the scatterer table (sites, ADPs, occupancies,
scattering types, f′, f″) with the mask gridding.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scale_pal import block_row_keys, row_keys, save_json, suitable_keys  # noqa: E402

XIA2_REFERENCE_PHIL = """
model=KB
scaling_options.full_matrix=False
weighting.error_model.reset_error_model=True
scaling_options.outlier_rejection=simple
scaling_options.outlier_zmax=4.0
reflection_selection.intensity_choice=sum
reflection_selection.method=intensity_ranges
reflection_selection.Isigma_range=2.0,0.0
output.additional_stats=True
anomalous=False
reflection_selection.min_partiality=0.25
cut_data.partiality_cutoff=0.25
scaling_options.reference_model.k_sol=0.35
scaling_options.reference_model.b_sol=46.0
"""


def reset_pdb(source, destination, abc):
    import iotbx.pdb
    from cctbx import sgtbx
    from scitbx.array_family import flex

    pdb_inp = iotbx.pdb.input(file_name=str(source))
    hierarchy = pdb_inp.construct_hierarchy()
    symmetry = pdb_inp.crystal_symmetry()
    cb = sgtbx.change_of_basis_op(abc)
    cb = (
        symmetry.change_basis(cb)
        .space_group_info()
        .change_of_basis_op_to_reference_setting()
        * cb
    )
    new_symmetry = symmetry.change_basis(cb)
    frac = symmetry.unit_cell().fractionalize(hierarchy.atoms().extract_xyz())
    hierarchy.atoms().set_xyz(
        new_symmetry.unit_cell().orthogonalize(flex.vec3_double([cb.c() * s for s in frac]))
    )
    hierarchy.write_pdb_file(str(destination), crystal_symmetry=new_symmetry)
    print(symmetry.unit_cell().parameters(), "->", new_symmetry.unit_cell().parameters(), new_symmetry.space_group_info())


def derive_mtz(merged, output):
    import gemmi

    output.mkdir(parents=True, exist_ok=True)
    for name, keep in (
        ("imean.mtz", ["IMEAN", "SIGIMEAN"]),
        ("f.mtz", ["F", "SIGF"]),
        ("anomalous.mtz", ["I(+)", "SIGI(+)", "I(-)", "SIGI(-)"]),
    ):
        mtz = gemmi.read_mtz_file(str(merged))
        for label in [c.label for c in mtz.columns]:
            if label not in ("H", "K", "L", *keep):
                mtz.remove_column(mtz.column_with_label(label).idx)
        mtz.write_to_file(str(output / name))
        print(output / name, [c.label for c in mtz.columns])


def sf_algorithm_patch(algorithm):
    """Make DIALS' model intensities use `algorithm` for f_calc."""
    import dials.util.reference as reference

    original = reference.fmodel_phil

    class Patched:
        @staticmethod
        def extract():
            params = original.extract()
            params.structure_factors_accuracy.algorithm = algorithm
            return params

    reference.fmodel_phil = Patched


def injected_reference_patch(model, table_json):
    """Make DIALS take a model reference's intensities from `table_json` (quicken's
    `reference.json` checkpoint) instead of computing them with this cctbx, so a
    comparison of the scaling does not depend on the cctbx version's F_model
    (mask radii, exponent table). The array has the model's symmetry and no
    sigmas, as DIALS' own model path gives it."""
    import iotbx.pdb
    from cctbx import miller
    from cctbx.array_family import flex as cflex

    import dials.algorithms.scaling.scaling_library as library

    data = json.loads(Path(table_json).read_text())
    symmetry = iotbx.pdb.input(file_name=str(model)).crystal_symmetry()
    indices = cflex.miller_index([tuple(h) for h in data["miller_index"]])
    array = miller.array(
        miller.set(symmetry, indices, anomalous_flag=False),
        data=cflex.double(data["intensity"]),
    ).set_observation_type_xray_intensity()

    def injected(filename, d_min=2.0, wavelength=None, k_sol=0.35, b_sol=46.0):
        if abs(d_min - data["d_min"]) > 0 or abs(wavelength - data["wavelength"]) > 0:
            raise ValueError(
                f"injected reference was computed at d_min {data['d_min']}, wavelength "
                f"{data['wavelength']}; DIALS asks for {d_min}, {wavelength}"
            )
        return array

    library.intensities_from_reference_file = injected


def capture(fixture, reference, output, sf_algorithm, reference_intensities=None):
    import dials.algorithms.scaling.algorithm as algorithm_mod
    import dials.algorithms.scaling.scaler as scaler_mod
    from dials.algorithms.scaling.algorithm import ScalingAlgorithm
    from dials.array_family import flex
    from dials.command_line.scale import phil_scope as scale_phil
    from dials.util import log
    from dxtbx import flumpy
    from dxtbx.model import ExperimentList
    from dxtbx.serialize import load
    from iotbx.phil import parse

    output.mkdir(parents=True)
    log.config(verbosity=0, logfile=str(output / "scale.log"))
    if sf_algorithm != "fft":
        sf_algorithm_patch(sf_algorithm)
    if reference_intensities:
        injected_reference_patch(reference, reference_intensities)
    phil = XIA2_REFERENCE_PHIL + f"scaling_options.reference={Path(reference).resolve()}\n"
    working = scale_phil.fetch(source=parse(phil))
    (output / "scale.phil").write_text(scale_phil.fetch_diff(source=working).as_str())
    params = working.extract()
    params.output.html = None

    captured = {}
    original_reference = algorithm_mod.create_datastructures_for_reference_file

    def reference_wrapper(*args, **kwargs):
        expt, table = original_reference(*args, **kwargs)
        captured["reference"] = table
        captured["reference_d_min"] = kwargs.get("d_min")
        return expt, table

    fits, rounds, error_models = [], [], []
    original_refinery = scaler_mod.scaling_refinery

    def refinery_wrapper(engine, scaler, target, prediction_parameterisation, max_iterations):
        refinery = original_refinery(
            engine=engine,
            scaler=scaler,
            target=target,
            prediction_parameterisation=prediction_parameterisation,
            max_iterations=max_iterations,
        )
        assert len(scaler.active_scalers) == 1
        valid = suitable_keys(scaler)
        keys, intensity, weight, ih = [], [], [], []
        for block in scaler.get_blocks_for_minimisation():
            frame = block.Ih_table
            keys.append(block_row_keys(block, valid))
            intensity.append(frame["intensity"].to_numpy().copy())
            weight.append(frame["weights"].to_numpy().copy())
            ih.append(frame["Ih_values"].to_numpy().copy())
        record = {
            "refinery": refinery,
            "dataset": scaler.active_scalers[0].experiment.identifier,
            "initial": [float(v) for v in prediction_parameterisation.get_param_vals()],
            "snapshots": [],
            "keys": np.concatenate(keys),
            "intensity": np.concatenate(intensity),
            "weight": np.concatenate(weight),
            "ih": np.concatenate(ih),
        }
        callback = refinery.callback_after_step

        def snapshot(minimizer):
            record["snapshots"].append([float(v) for v in refinery.x])
            return callback(minimizer)

        refinery.callback_after_step = snapshot
        fits.append(record)
        return refinery

    def outlier_masks(scaler):
        masks = {}
        for s in scaler.active_scalers:
            suitable = s.suitable_refl_for_scaling_sel.as_numpy_array()
            masks[s.experiment.identifier] = (
                row_keys(s.reflection_table)[suitable],
                s.outliers.as_numpy_array().copy(),
            )
        return masks

    original_round = scaler_mod.TargetScaler.round_of_outlier_rejection

    def round_wrapper(self):
        original_round(self)
        rounds.append(outlier_masks(self))

    original_error = scaler_mod.MultiScalerBase.perform_error_optimisation

    def error_wrapper(self, update_Ih=True):
        original_error(self, update_Ih=update_Ih)
        model = self.active_scalers[0].experiment.scaling_model.error_model
        error_models.append([float(v) for v in model.parameters])

    algorithm_mod.create_datastructures_for_reference_file = reference_wrapper
    scaler_mod.scaling_refinery = refinery_wrapper
    scaler_mod.TargetScaler.round_of_outlier_rejection = round_wrapper
    scaler_mod.MultiScalerBase.perform_error_optimisation = error_wrapper
    try:
        experiments = ExperimentList()
        tables = []
        i = 0
        while (fixture / f"input-{i}.expt").exists():
            experiments.extend(load.experiment_list(fixture / f"input-{i}.expt", check_format=False))
            tables.append(flex.reflection_table.from_file(fixture / f"input-{i}.refl"))
            i += 1
        algorithm = ScalingAlgorithm(params, experiments, tables)
        scaler = algorithm.scaler
        initial = outlier_masks(scaler)
        selected = {
            s.experiment.identifier: s.scaling_subset_sel.as_numpy_array().copy()
            for s in scaler.active_scalers
        }
        cutoff = float(algorithm.params.cut_data.small_scale_cutoff)
        algorithm.run()
        experiments, table = algorithm.finish()
    finally:
        algorithm_mod.create_datastructures_for_reference_file = original_reference
        scaler_mod.scaling_refinery = original_refinery
        scaler_mod.TargetScaler.round_of_outlier_rejection = original_round
        scaler_mod.MultiScalerBase.perform_error_optimisation = original_error
    experiments.as_file(output / "scaled.expt")
    table.as_file(output / "scaled.refl")

    ref = captured["reference"]
    columns = {
        "miller_index": flumpy.to_numpy(ref["miller_index"]).astype(np.int32),
        "intensity": flumpy.to_numpy(ref["intensity"]),
        "d": flumpy.to_numpy(ref["d"]),
        "small_scale_cutoff": np.array(cutoff),
        "d_min": np.array(captured["reference_d_min"] or 0.0),
    }
    if "variance" in ref:
        columns["variance"] = flumpy.to_numpy(ref["variance"])
    np.savez_compressed(output / "reference.npz", **columns)

    datasets = list(initial)
    save_json(output / "datasets.json", datasets)
    np.savez_compressed(
        output / "initial.npz",
        **{f"keys_{i}": initial[d][0] for i, d in enumerate(datasets)},
        **{f"outlier_{i}": initial[d][1] for i, d in enumerate(datasets)},
        **{f"selected_{i}": selected[d] for i, d in enumerate(datasets)},
    )
    np.savez_compressed(
        output / "outliers.npz",
        **{
            f"round{r}_{i}": masks[d][1]
            for r, masks in enumerate(rounds)
            for i, d in enumerate(datasets)
            if d in masks
        },
    )
    save_json(output / "error-models.json", error_models)

    summary = []
    arrays = {}
    for n, record in enumerate(fits):
        refinery = record["refinery"]
        history = refinery.history
        assert len(record["snapshots"]) == history.get_nrows(), n
        summary.append(
            {
                "dataset": record["dataset"],
                "initial": record["initial"],
                "final": [float(v) for v in refinery.x],
                "reason": history.reason_for_termination,
                "objective": [float(history["objective"][i]) for i in range(history.get_nrows())],
                "steps": record["snapshots"],
            }
        )
        for name in ("keys", "intensity", "weight", "ih"):
            arrays[f"{name}_{n}"] = record[name]
    save_json(output / "fits.json", summary)
    np.savez_compressed(output / "fits.npz", **arrays)
    print(
        f"{len(datasets)} datasets, {len(fits)} fits, {len(rounds)} outlier rounds, "
        f"error models {error_models}, small_scale_cutoff {cutoff}"
    )


def intensities(model, output, d_min, wavelength):
    import iotbx.pdb
    from cctbx import maptbx
    from mmtbx import masks
    from mmtbx.programs.fmodel import master_phil as fmodel_phil
    from mmtbx.utils import fmodel_from_xray_structure

    result = {}
    for algorithm in ("fft", "direct"):
        xrs = iotbx.pdb.hierarchy.input(str(model)).xray_structure_simple()
        if wavelength:
            xrs.set_inelastic_form_factors(photon=wavelength, table="sasaki")
        params = fmodel_phil.extract()
        params.high_resolution = d_min
        params.fmodel.k_sol = 0.35
        params.fmodel.b_sol = 46.0
        if wavelength:
            params.wavelength = wavelength
        params.structure_factors_accuracy.algorithm = algorithm
        fm = fmodel_from_xray_structure(xrs, params=params)
        core = fm.fmodel.arrays.core
        result[f"f_calc_{algorithm}"] = core.f_calc.data().as_numpy_array()
        result[f"f_mask_{algorithm}"] = core.f_mask().data().as_numpy_array()
        result[f"intensity_{algorithm}"] = fm.f_model.as_intensity_array().data().as_numpy_array()
        if algorithm == "fft":
            result["miller_index"] = np.array(fm.f_model.indices(), dtype=np.int32).reshape(-1, 3)
            result["k_mask"] = core.k_masks[0].as_numpy_array()
            result["anomalous"] = np.array(fm.f_model.anomalous_flag())
            sc = xrs.scatterers()
            registry = xrs.scattering_type_registry()
            result["site_frac"] = np.array(xrs.sites_frac()).reshape(-1, 3)
            result["u_iso"] = sc.extract_u_iso().as_numpy_array()
            result["occupancy"] = sc.extract_occupancies().as_numpy_array()
            result["fp"] = sc.extract_fps().as_numpy_array()
            result["fdp"] = sc.extract_fdps().as_numpy_array()
            result["scattering_type"] = np.array(list(sc.extract_scattering_types()))
            gaussians = registry.as_type_gaussian_dict()
            result["gaussian_type"] = np.array(sorted(gaussians))
            result["gaussian_a"] = np.array(
                [list(gaussians[t].array_of_a()) + [0.0] * (6 - gaussians[t].n_terms()) for t in sorted(gaussians)]
            )
            result["gaussian_b"] = np.array(
                [list(gaussians[t].array_of_b()) + [0.0] * (6 - gaussians[t].n_terms()) for t in sorted(gaussians)]
            )
            result["gaussian_c"] = np.array([gaussians[t].c() for t in sorted(gaussians)])
            mask_params = masks.mask_master_params.extract()
            result["mask_n_real"] = np.array(masks.gridding_n_real(mask_params, xrs))
            del maptbx
    np.savez_compressed(output, **result)
    print(f"{len(result['miller_index'])} reflections, anomalous {bool(result['anomalous'])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    reset = commands.add_parser("reset-pdb")
    reset.add_argument("source", type=Path)
    reset.add_argument("destination", type=Path)
    reset.add_argument("abc")
    derive = commands.add_parser("derive-mtz")
    derive.add_argument("merged", type=Path)
    derive.add_argument("output", type=Path)
    cap = commands.add_parser("capture")
    cap.add_argument("fixture", type=Path)
    cap.add_argument("reference", type=Path)
    cap.add_argument("output", type=Path)
    cap.add_argument("--sf-algorithm", default="fft", choices=["fft", "direct"])
    cap.add_argument(
        "--reference-intensities",
        type=Path,
        help="a model's intensities from quicken's reference.json checkpoint, used in "
        "place of this cctbx's (isolates the scaling from the cctbx version)",
    )
    ints = commands.add_parser("intensities")
    ints.add_argument("model", type=Path)
    ints.add_argument("output", type=Path)
    ints.add_argument("--d-min", type=float, required=True)
    ints.add_argument("--wavelength", type=float, default=None)
    args = parser.parse_args()
    if args.command == "reset-pdb":
        reset_pdb(args.source, args.destination, args.abc)
    elif args.command == "derive-mtz":
        derive_mtz(args.merged, args.output)
    elif args.command == "capture":
        capture(args.fixture, args.reference, args.output, args.sf_algorithm, args.reference_intensities)
    else:
        intensities(args.model, args.output, args.d_min, args.wavelength)


if __name__ == "__main__":
    main()
