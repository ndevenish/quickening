"""Capture PAL scaling fixtures with the installed DIALS/xia2 Python."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from dials.algorithms.scaling.algorithm import ScalingAlgorithm
from dials.array_family import flex
from dials.command_line.scale import phil_scope as scale_phil
from dials.util import log
from dxtbx import flumpy
from dxtbx.model import ExperimentList
from dxtbx.serialize import load
from iotbx.phil import parse
from xia2.Modules.SSX.data_reduction_definitions import FilePair, ReductionParams
from xia2.Modules.SSX.data_reduction_programs import (
    _extract_scaling_params,
    filter_,
    split_integrated_data,
)
from xia2.cli.ssx_reduce import phil_scope as reduce_phil


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def prepare(job, output, reindexed, crystals_per_pair):
    """Record full manifests and prepare a two-pair subset."""
    output.mkdir()
    reduction_log = (job / "all/xia2.ssx_reduce.log").read_text()
    inputs = {
        kind: [
            Path(p)
            for p in re.findall(rf'^  {kind} = "([^"]+)"', reduction_log, re.M)
        ]
        for kind in ("experiments", "reflections")
    }
    pairs = [
        FilePair(expt, refl)
        for expt, refl in zip(inputs["experiments"], inputs["reflections"], strict=True)
    ]
    for pair in pairs:
        pair.check()
    save_json(output / "integrated.json", [[str(p.expt), str(p.refl)] for p in pairs])
    reduction = ReductionParams.from_phil(reduce_phil.extract())
    if reindexed:
        sources = [
            (expt, expt.with_suffix(".refl"), None)
            for expt in (
                job / f"all/data_reduction/reindex/processed_{i}.expt"
                for i in range(reindexed)
            )
        ]
        manifest = [
            [
                str(e), str(r),
                [x["identifier"] for x in json.loads(e.read_text())["experiment"]],
            ]
            for e, r, _ in sources
        ]
    else:
        good, _, _ = filter_(output, pairs, reduction)
        batches = split_integrated_data(good, pairs, reduction)
        sources = [
            (p.expt, p.refl, list(batch.filepair_to_good_identifiers[p]))
            for batch in batches
            for p in batch.filepairs
        ]
        manifest = [[str(e), str(r), ids] for e, r, ids in sources]
    save_json(output / "scaling-inputs.json", manifest)
    params, diff = _extract_scaling_params(reduction, final_scale=True)
    (output / "scale.phil").write_text(diff.as_str())
    (output / "effective.phil").write_text(
        scale_phil.format(python_object=params).as_str()
    )
    subset = []
    for i, (expt, refl, retained) in enumerate(sources[:2]):
        experiments = load.experiment_list(expt, check_format=False)
        table = flex.reflection_table.from_file(refl)
        if retained is None:
            retained = list(experiments.identifiers())
        selection = flex.bool(len(table), True)
        if not reindexed:
            selection &= table.get_flags(table.flags.integrated_sum)
            if "partiality" in table:
                selection &= table["partiality"] > reduction.partiality_threshold
        eligible = set(table["id"].select(selection))
        retained = set(retained)
        identifier_map = table.experiment_identifiers()
        ids = [
            key
            for key in identifier_map.keys()
            if identifier_map[key] in retained and key in eligible
        ]
        chosen = set(ids[:crystals_per_pair])
        if len(chosen) != crystals_per_pair:
            raise ValueError(f"{refl} has fewer than {crystals_per_pair} eligible crystals")
        selection &= flex.bool([key in chosen for key in table["id"]])
        identities = {table.experiment_identifiers()[key] for key in chosen}
        rows = selection.iselection()
        # Keep source row provenance through DIALS splitting and output assembly.
        table = table.select(selection)
        table["parity_source_row"] = rows
        table["parity_pair"] = flex.size_t(len(table), i)
        table.clean_experiment_identifiers_map()
        experiments.select_on_experiment_identifiers(list(identities))
        table.reset_ids()
        table.assert_experiment_identifiers_are_consistent(experiments)
        experiments.as_file(output / f"input-{i}.expt")
        table.as_file(output / f"input-{i}.refl")
        subset.append([str(expt), str(refl), list(experiments.identifiers()), len(table)])
    save_json(output / "subset.json", subset)


def row_keys(table):
    return np.column_stack(
        [flumpy.to_numpy(table[name]) for name in ("parity_pair", "parity_source_row")]
    )


def dump_initial(scaler, output):
    """Capture the single-scaler rows and actual Ih memberships before refinement."""
    active = scaler.active_scalers
    save_json(output / "datasets.json", [s.experiment.identifier for s in active])
    save_json(
        output / "initial-models.json",
        [s.experiment.scaling_model.to_dict() for s in active],
    )
    prepared = {}
    valid_keys = []
    for s in active:
        table = s.reflection_table
        suitable = s.suitable_refl_for_scaling_sel.as_numpy_array()
        valid_keys.append(row_keys(table)[suitable])
        columns = {
            "key": row_keys(table),
            "suitable": suitable,
            "initial_outlier": np.zeros(len(table), dtype=bool),
            "fit": np.zeros(len(table), dtype=bool),
        }
        columns["initial_outlier"][suitable] = s.outliers.as_numpy_array()
        columns["fit"][suitable] = s.scaling_selection.as_numpy_array()
        for name in (
            "miller_index", "flags", "intensity.sum.value", "intensity.sum.variance",
            "partiality", "lp", "qe", "dqe", "intensity", "variance", "d",
            "prescaling_correction", "inverse_scale_factor", "Esq",
        ):
            if name in table:
                columns[name] = flumpy.to_numpy(table[name])
        for name, values in columns.items():
            prepared.setdefault(name, []).append(values.copy())
    np.savez_compressed(
        output / "prepared.npz",
        **{
            name: np.concatenate(values)
            for name, values in prepared.items()
            if len(values) == len(active)
        },
    )
    for name, ih in (("global", scaler.global_Ih_table), ("fit", scaler.Ih_table)):
        groups = []
        for block in ih.Ih_table_blocks:
            frame = block.Ih_table
            dataset = frame["dataset_id"].to_numpy()
            loc = frame["loc_indices"].to_numpy()
            key = np.empty((len(frame), 2), dtype=np.uint64)
            for i, rows in enumerate(valid_keys):
                mask = dataset == i
                key[mask] = rows[loc[mask].astype(np.intp)]
            hkl = flumpy.to_numpy(block.asu_miller_index)
            groups.append(np.column_stack((key.astype(np.int64), hkl)))
        np.save(output / f"groups-{name}.npy", np.concatenate(groups))


def run(fixture, output):
    """Run the same in-process scaling entry point as xia2."""
    output.mkdir()
    log.config(verbosity=0, logfile=str(output / "scale.log"))
    params = scale_phil.fetch(source=parse((fixture / "scale.phil").read_text())).extract()
    params.output.html = str(output / "scale.html")
    params.output.log = str(output / "scale.log")
    experiments = ExperimentList()
    tables = []
    for i in range(2):
        experiments.extend(
            load.experiment_list(fixture / f"input-{i}.expt", check_format=False)
        )
        tables.append(flex.reflection_table.from_file(fixture / f"input-{i}.refl"))
    algorithm = ScalingAlgorithm(params, experiments, tables)
    dump_initial(algorithm.scaler, output)
    algorithm.run()
    experiments, table = algorithm.finish()
    experiments.as_file(output / "scaled.expt")
    table.as_file(output / "scaled.refl")


def build_apm(scaler):
    """Build the concurrent multi active parameter manager, as _perform_scaling does."""
    from dials.algorithms.scaling.parameter_handler import (
        ScalingParameterManagerGenerator,
    )
    from dials.algorithms.scaling.target_function import ScalingTarget

    target = ScalingTarget()
    shared = scaler.determine_shared_model_components()
    pmg = ScalingParameterManagerGenerator(
        scaler.active_scalers, target, "concurrent", shared=shared
    )
    return pmg.parameter_managers()[0]


def slot_map(apm, scaler):
    """Per-dataset parameter slot map: global index of each component's parameters."""
    out = []
    for i, s in enumerate(scaler.active_scalers):
        gstart = apm.apm_data[i]["start_idx"]
        gend = apm.apm_data[i]["end_idx"]
        comps = []
        for name, c in apm.apm_list[i].components.items():
            comps.append(
                {
                    "name": name,
                    "global_start": gstart + c["start_idx"],
                    "global_end": gstart + c["end_idx"],
                }
            )
        out.append(
            {
                "identifier": s.experiment.identifier,
                "global_start": gstart,
                "global_end": gend,
                "components": comps,
            }
        )
    return out


def suitable_keys(scaler):
    """Per-dataset (pair, source_row) keys of the suitable rows, in table order."""
    keys = []
    for s in scaler.active_scalers:
        table = s.reflection_table
        suitable = s.suitable_refl_for_scaling_sel.as_numpy_array()
        keys.append(row_keys(table)[suitable])
    return keys


def block_row_keys(block, valid_keys):
    """(pair, source_row) per block row, via dataset_id and loc_indices."""
    frame = block.Ih_table
    dataset_id = frame["dataset_id"].to_numpy()
    loc = frame["loc_indices"].to_numpy()
    keys = np.empty((len(frame), 2), dtype=np.uint64)
    for i, vk in enumerate(valid_keys):
        mask = dataset_id == i
        keys[mask] = vk[loc[mask].astype(np.intp)]
    return keys


def capture_objective(scaler, apm, vector, output, tag):
    """Dump per-row/per-group objective quantities and the total at a parameter vector."""
    from dials.algorithms.scaling.target_function import ScalingTarget

    apm.set_param_vals(flex.double(vector))
    blocks = scaler.get_blocks_for_minimisation()
    for block_id, block in enumerate(blocks):
        scaler.update_for_minimisation(apm, block_id)
    valid_keys = suitable_keys(scaler)
    rows, groups = [], []
    for block in blocks:
        frame = block.Ih_table
        intensity = frame["intensity"].to_numpy()
        g = frame["inverse_scale_factor"].to_numpy()
        w = frame["weights"].to_numpy()
        ih = frame["Ih_values"].to_numpy()
        resid = intensity - g * ih
        keys = block_row_keys(block, valid_keys)
        asu = np.array(block.asu_miller_index)
        rows.append(
            np.column_stack(
                [
                    keys[:, 0], keys[:, 1], asu[:, 0], asu[:, 1], asu[:, 2],
                    intensity, g, w, ih, resid, w * resid**2,
                ]
            )
        )
        sum_gi = block.sum_in_groups(g * intensity * w)
        sum_gsq = block.sum_in_groups(g**2 * w)
        csc = block._csc_h_index_matrix
        group_asu = np.empty((block.n_groups, 3), dtype=np.int64)
        for gg in range(block.n_groups):
            group_asu[gg] = asu[csc.getcol(gg).indices[0]]
        groups.append(np.column_stack([group_asu, sum_gi, sum_gsq]))
    row_data = np.concatenate(rows)
    group_data = np.concatenate(groups)
    # The functional and gradient, summed over blocks as the refinery does.
    f_total = 0.0
    g_total = None
    for block in blocks:
        functional, gradient = apm.compute_functional_gradients(block)
        f_total += functional
        gradient = np.asarray(gradient, dtype=np.float64)
        g_total = gradient if g_total is None else g_total + gradient
    np.savez_compressed(
        output / f"objective-{tag}.npz",
        key_pair=row_data[:, 0].astype(np.uint64),
        key_source=row_data[:, 1].astype(np.uint64),
        h=row_data[:, 2].astype(np.int64),
        k=row_data[:, 3].astype(np.int64),
        l=row_data[:, 4].astype(np.int64),
        intensity=row_data[:, 5],
        g=row_data[:, 6],
        w=row_data[:, 7],
        ih=row_data[:, 8],
        residual=row_data[:, 9],
        w_r2=row_data[:, 10],
        grp_h=group_data[:, 0].astype(np.int64),
        grp_k=group_data[:, 1].astype(np.int64),
        grp_l=group_data[:, 2].astype(np.int64),
        grp_sum_gi=group_data[:, 3],
        grp_sum_gsq=group_data[:, 4],
    )
    save_json(
        output / f"objective-{tag}-total.json",
        {
            "f": float(f_total),
            "gradient": [float(v) for v in g_total],
            "gradient_norm": float(np.linalg.norm(g_total)),
            "param": [float(v) for v in vector],
            "n_active_params": len(vector),
        },
    )


def perturb_vector(x0, slots):
    """The fixed nontrivial perturbation: s=(j%5)-2, k' = k(1+0.01s), B' = B+0.2s."""
    x1 = list(x0)
    for j, slot in enumerate(slots):
        s = (j % 5) - 2
        if s == 0:
            continue
        for comp in slot["components"]:
            if comp["name"] == "scale":
                x1[comp["global_start"]] = x0[comp["global_start"]] * (1 + 0.01 * s)
            elif comp["name"] == "decay":
                x1[comp["global_start"]] = x0[comp["global_start"]] + 0.2 * s
    return x1


def run_first_round(scaler):
    """Run the real perform_scaling, returning the refinery and a snapshot of
    the parameter vector at each refinement step.

    The DIALS history table stores get_param_vals() by reference (the
    refinery's live x flex, aliased into the APM via set_param_vals), so
    after the run every journal row's parameter_vector is the final vector.
    The callback fires once per journal row, in order, with x at the
    accepted point, so snapshotting there recovers the per-step vectors.
    """
    import dials.algorithms.scaling.scaler as scaler_mod

    created = {}
    original = scaler_mod.scaling_refinery

    def capturing(*args, **kwargs):
        refinery = original(*args, **kwargs)
        snapshots = []
        original_cb = refinery.callback_after_step

        def callback(minimizer):
            snapshots.append([float(v) for v in refinery.x])
            return original_cb(minimizer)

        refinery.callback_after_step = callback
        created["refinery"] = refinery
        created["snapshots"] = snapshots
        return refinery

    scaler_mod.scaling_refinery = capturing
    try:
        scaler.perform_scaling()
    finally:
        scaler_mod.scaling_refinery = original
    return created["refinery"], created["snapshots"]


def capture4(fixture, output):
    """Capture the packet 4a objective checkpoints and the packet 4b refinery journal."""
    output.mkdir(parents=True, exist_ok=True)
    log.config(verbosity=0, logfile=str(output / "capture4.log"))
    params = scale_phil.fetch(source=parse((fixture / "scale.phil").read_text())).extract()
    experiments = ExperimentList()
    tables = []
    for i in range(2):
        experiments.extend(
            load.experiment_list(fixture / f"input-{i}.expt", check_format=False)
        )
        tables.append(flex.reflection_table.from_file(fixture / f"input-{i}.refl"))
    algorithm = ScalingAlgorithm(params, experiments, tables)
    scaler = algorithm.scaler
    apm = build_apm(scaler)
    x0 = [float(v) for v in apm.get_param_vals()]
    slots = slot_map(apm, scaler)
    save_json(output / "slots.json", slots)
    # 4b first: the real first refinement pass, on the fresh Ih table (the
    # 4a captures below mutate it, so the refinery must run before them).
    refinery, snapshots = run_first_round(scaler)
    r_apm = refinery._parameters
    history = refinery.history
    assert len(snapshots) == history.get_nrows(), (
        len(snapshots),
        history.get_nrows(),
    )
    steps = []
    for i in range(history.get_nrows()):
        steps.append(
            {
                "step": i,
                "num_reflections": int(history["num_reflections"][i]),
                "objective": float(history["objective"][i]),
                "rmsd": float(list(history["rmsd"][i])[0]),
                "parameter_vector": snapshots[i],
            }
        )
    r_final = [float(v) for v in r_apm.get_param_vals()]
    save_json(
        output / "refinery.json",
        {
            "initial_param": x0,
            "final_param": r_final,
            "steps": steps,
            "n_steps": len(steps),
            "reason": history.reason_for_termination,
        },
    )
    # The fitted per-row inverse-scale predictions at the final vector.
    r_apm.set_param_vals(flex.double(r_final))
    blocks = scaler.get_blocks_for_minimisation()
    for block_id, block in enumerate(blocks):
        scaler.update_for_minimisation(r_apm, block_id)
    valid_keys = suitable_keys(scaler)
    key, g_final = [], []
    for block in blocks:
        keys = block_row_keys(block, valid_keys)
        g = block.Ih_table["inverse_scale_factor"].to_numpy()
        key.append(keys)
        g_final.append(g)
    key = np.concatenate(key)
    g_final = np.concatenate(g_final)
    np.savez_compressed(
        output / "predictions-final.npz",
        key_pair=key[:, 0].astype(np.uint64),
        key_source=key[:, 1].astype(np.uint64),
        g=g_final,
    )
    # 4a after: the initial vector and the fixed perturbation. Each
    # capture_objective call resets g, the derivatives and Ih at its vector,
    # so the refinery run above does not affect these values.
    x1 = perturb_vector(x0, slots)
    capture_objective(scaler, apm, x0, output, "initial")
    capture_objective(scaler, apm, x1, output, "perturbed")


def compare(first, second):
    """Check repeatability of the captured DIALS data, keyed by source row."""
    import gemmi

    def sorted_rows(keys):
        return np.lexsort((keys[:, 1], keys[:, 0]))

    with np.load(first / "prepared.npz") as a, np.load(second / "prepared.npz") as b:
        assert set(a.files) == set(b.files)
        order_a, order_b = sorted_rows(a["key"]), sorted_rows(b["key"])
        for name in a.files:
            np.testing.assert_array_equal(
                a[name][order_a], b[name][order_b], err_msg=name
            )
    for name in ("global", "fit"):
        a = np.load(first / f"groups-{name}.npy")
        b = np.load(second / f"groups-{name}.npy")
        np.testing.assert_array_equal(a[sorted_rows(a)], b[sorted_rows(b)], err_msg=name)
    for name in ("datasets.json", "initial-models.json", "merge.json"):
        left = json.loads((first / name).read_text())
        right = json.loads((second / name).read_text())
        assert left == right, name
    a, b = [flex.reflection_table.from_file(p / "scaled.refl") for p in (first, second)]
    keys_a, keys_b = row_keys(a), row_keys(b)
    order_a, order_b = sorted_rows(keys_a), sorted_rows(keys_b)
    np.testing.assert_array_equal(keys_a[order_a], keys_b[order_b])
    for name in (
        "id", "flags", "miller_index", "inverse_scale_factor",
        "inverse_scale_factor_variance", "intensity.scale.value", "intensity.scale.variance",
    ):
        np.testing.assert_array_equal(
            flumpy.to_numpy(a[name])[order_a], flumpy.to_numpy(b[name])[order_b], err_msg=name
        )
    expts_a, expts_b = [
        load.experiment_list(p / "scaled.expt", check_format=False)
        for p in (first, second)
    ]
    assert {e.identifier: e.scaling_model.to_dict() for e in expts_a} == {
        e.identifier: e.scaling_model.to_dict() for e in expts_b
    }
    mtz_a, mtz_b = [gemmi.read_mtz_file(str(p / "merged.mtz")) for p in (first, second)]
    assert mtz_a.column_labels() == mtz_b.column_labels()
    assert mtz_a.spacegroup.xhm() == mtz_b.spacegroup.xhm()
    assert mtz_a.cell.parameters == mtz_b.cell.parameters
    np.testing.assert_array_equal(mtz_a.array, mtz_b.array)
    print(f"Repeated preparation, groups, scaled columns/models and merge match ({len(a)} output rows).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("prepare")
    make.add_argument("job", type=Path)
    make.add_argument("output", type=Path)
    make.add_argument(
        "--reindexed", type=int, default=0, help="Number of final batch-cosym pairs"
    )
    make.add_argument("--crystals-per-pair", type=int, default=32)
    replay = commands.add_parser("run")
    replay.add_argument("fixture", type=Path)
    replay.add_argument("output", type=Path)
    cap = commands.add_parser("capture4")
    cap.add_argument("fixture", type=Path)
    cap.add_argument("output", type=Path)
    check = commands.add_parser("compare")
    check.add_argument("first", type=Path)
    check.add_argument("second", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        if args.crystals_per_pair < 1:
            parser.error("--crystals-per-pair must be positive")
        prepare(
            args.job.resolve(), args.output.resolve(), args.reindexed, args.crystals_per_pair
        )
    elif args.command == "run":
        run(args.fixture.resolve(), args.output.resolve())
    elif args.command == "capture4":
        capture4(args.fixture.resolve(), args.output.resolve())
    else:
        compare(args.first, args.second)


if __name__ == "__main__":
    main()
