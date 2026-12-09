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


def _materialise_one(task):
    """One slice of `scaling-inputs.json`, loaded as xia2's `scale_on_batches`
    loads it (identifier selection only when it drops crystals, then the
    integrated-sum and partiality > threshold prefilter), written as a pair."""
    i, expt, refl, ids, threshold, output = task
    table = flex.reflection_table.from_file(refl)
    expts = load.experiment_list(expt, check_format=False)
    if len(ids) < len(expts):
        expts.select_on_experiment_identifiers(list(ids))
        table = table.select_on_experiment_identifiers(list(ids))
        table.reset_ids()
    sel = table.get_flags(table.flags.integrated_sum)
    if "partiality" in table:
        sel &= table["partiality"] > threshold
    table = table.select(sel)
    if len(set(table["id"])) != len(ids):
        table.clean_experiment_identifiers_map()
        table.reset_ids()
        expts.select_on_experiment_identifiers(
            list(table.experiment_identifiers().values())
        )
    expts.as_file(Path(output) / f"input-{i}.expt")
    table.as_file(Path(output) / f"input-{i}.refl")
    return list(expts.identifiers()), len(table)


def materialise(fixture, output, nproc):
    """Write every slice of a `prepare`d manifest as the pair DIALS' final scale
    received, in order: the full-size input for `quicken scale`. Only for
    unreindexed jobs (CcP); reindexed jobs (Helsinki) use their processed_N pairs
    directly. `materialised.json` lists each pair's identifiers and row count."""
    from multiprocessing import Pool

    manifest = json.loads((fixture / "scaling-inputs.json").read_text())
    threshold = ReductionParams.from_phil(reduce_phil.extract()).partiality_threshold
    output.mkdir(parents=True, exist_ok=True)
    tasks = [(i, e, r, ids, threshold, str(output)) for i, (e, r, ids) in enumerate(manifest)]
    with Pool(nproc) as pool:
        results = pool.map(_materialise_one, tasks, chunksize=1)
    save_json(
        output / "materialised.json",
        [
            {"expt": f"input-{i}.expt", "refl": f"input-{i}.refl", "rows": n, "identifiers": ids}
            for i, (ids, n) in enumerate(results)
        ],
    )
    crystals = sum(len(ids) for ids, _ in results)
    rows = sum(n for _, n in results)
    print(f"{len(results)} pairs, {crystals} crystals, {rows} rows")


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


def _loc_to_keys(loc, dataset, valid_keys):
    """Map (loc_indices, dataset_id) pairs to (pair, source_row) keys."""
    n = len(loc)
    keys = np.zeros((n, 2), dtype=np.uint64)
    for i, vk in enumerate(valid_keys):
        mask = dataset == i
        keys[mask] = vk[loc[mask].astype(np.intp)]
    return keys


def _e2_to_keys(e2_lists, valid_keys):
    """Map the per-dataset E2 loc-index arrays to (pair, source_row) keys."""
    out = []
    for i, arr in enumerate(e2_lists):
        out.append(valid_keys[i][np.asarray(arr, dtype=np.intp)])
    return np.concatenate(out) if out else np.zeros((0, 2), dtype=np.uint64)


def capture5a(fixture, output):
    """Capture per-pass outlier-rejection checkpoints (packet 5a).

    For every rejection round (the per-dataset cold-start pass, then each joint
    multi round) record the global-Ih-table input state (key, ASU, group id,
    intensity I, model scale g, weight w), the normalised-deviation / E2 /
    combined outlier masks, the scaling subset and selection, the current model
    and the groups emptied by the selection.
    """
    import dials.algorithms.scaling.outlier_rejection as orj
    import dials.algorithms.scaling.scaler as scaler_mod

    state = {
        "passes": [], "scope": None, "valid_keys": None,
        "simple": None, "e2": None,
    }

    orig_init = orj.SimpleNormDevOutlierRejection.__init__
    orig_do = orj.SimpleNormDevOutlierRejection._do_outlier_rejection
    orig_esq = orj.determine_Esq_outlier_index_arrays

    def cap_init(self, Ih_table, zmax):
        orig_init(self, Ih_table, zmax)
        block = self._Ih_table_block
        frame = block.Ih_table
        csc = block._csc_h_index_matrix
        group_id = np.zeros(block.size, dtype=np.int64)
        for g in range(block.n_groups):
            group_id[csc.getcol(g).indices] = g
        asu = np.array(block.asu_miller_index, dtype=np.int64)
        group_asu = np.zeros((block.n_groups, 3), dtype=np.int64)
        for g in range(block.n_groups):
            rows = np.where(group_id == g)[0]
            if len(rows):
                group_asu[g] = asu[rows[0]]
        state["simple"] = {
            "key": block_row_keys(block, state["valid_keys"]),
            "asu": asu,
            "group_id": group_id,
            "group_asu": group_asu,
            "intensity": frame["intensity"].to_numpy().copy(),
            "g": frame["inverse_scale_factor"].to_numpy().copy(),
            "w": frame["weights"].to_numpy().copy(),
            "variance": frame["variance"].to_numpy().copy(),
            "loc": frame["loc_indices"].to_numpy().copy(),
            "dataset": frame["dataset_id"].to_numpy().copy(),
            "n_groups": int(block.n_groups),
            "n_refl": int(block.size),
            "zmax": float(zmax),
        }

    def cap_do(self):
        orig_do(self)
        state["simple"]["normdev_loc"] = np.asarray(self._outlier_indices, dtype=np.int64)
        state["simple"]["normdev_dataset"] = np.asarray(self._datasets, dtype=np.int64)

    def cap_esq(Ih_table, experiment, emax=10.0):
        res = orig_esq(Ih_table, experiment, emax)
        state["e2"] = [np.asarray(r, dtype=np.int64) for r in res]
        return res

    def _finalize(scaler, scope):
        simple = state["simple"]
        e2 = state["e2"] or []
        valid_keys = state["valid_keys"]
        if scope == "multi":
            actives = list(scaler.active_scalers)
        else:
            actives = [scaler]
        union, subset, sel = [], [], []
        for i, s in enumerate(actives):
            vk = valid_keys[i]
            outl = s.outliers.as_numpy_array()
            union.append(vk[outl])
            if scope == "multi":
                ss = s.scaling_subset_sel.as_numpy_array()
                # The current-round selection is the subset minus the outliers
                # just set by this round; `scaling_selection` is stale (only
                # refreshed by `make_ready_for_scaling` after the round).
                sel_i = ss & ~outl
            else:
                # Cold-start single pass: the selection is ~outliers, set right
                # after this round in SingleScaler.__init__.
                ss = ~outl
                sel_i = ~outl
            subset.append(vk[ss])
            sel.append(vk[sel_i])
        # Groups emptied by the selection: a group with no selected member.
        dataset = simple["dataset"]
        loc = simple["loc"]
        group_id = simple["group_id"]
        n_refl = simple["n_refl"]
        sel_bools = []
        for s in actives:
            if scope == "multi":
                ss = s.scaling_subset_sel.as_numpy_array()
                sel_bools.append(ss & ~s.outliers.as_numpy_array())
            else:
                sel_bools.append(~s.outliers.as_numpy_array())
        active = np.zeros(n_refl, dtype=bool)
        subset_row = np.zeros(n_refl, dtype=bool)
        for i in range(len(actives)):
            s = actives[i]
            m = dataset == i
            active[m] = np.asarray(sel_bools[i])[loc[m].astype(np.intp)]
            if scope == "multi":
                ss_i = s.scaling_subset_sel.as_numpy_array()
            else:
                ss_i = ~s.outliers.as_numpy_array()
            subset_row[m] = ss_i[loc[m].astype(np.intp)]
        group_counts = np.bincount(group_id, weights=active, minlength=simple["n_groups"])
        emptied = simple["group_asu"][group_counts == 0]
        model = []
        for s in actives:
            d = s.experiment.scaling_model.to_dict()
            k = d["scale"]["parameters"][0]
            b = d["decay"]["parameters"][0]
            model.append({"identifier": s.experiment.identifier, "k": float(k), "B": float(b)})
        rec = {
            "scope": scope,
            "n_refl": simple["n_refl"],
            "n_groups": simple["n_groups"],
            "zmax": simple["zmax"],
            "emax": 10.0,
            "model": model,
            "norm_dev": _loc_to_keys(
                simple["normdev_loc"], simple["normdev_dataset"], valid_keys
            ).tolist(),
            "e2": _e2_to_keys(e2, valid_keys).tolist(),
            "union": np.concatenate(union).tolist() if union else [],
            "subset": np.concatenate(subset).tolist() if subset else [],
            "active": np.concatenate(sel).tolist() if sel else [],
            "groups_emptied": emptied.tolist(),
        }
        np.savez_compressed(
            output / f"outlier-pass-{len(state['passes'])}.npz",
            key_pair=simple["key"][:, 0].astype(np.uint64),
            key_source=simple["key"][:, 1].astype(np.uint64),
            h=simple["asu"][:, 0],
            k=simple["asu"][:, 1],
            l=simple["asu"][:, 2],
            group=simple["group_id"],
            intensity=simple["intensity"],
            g=simple["g"],
            w=simple["w"],
            variance=simple["variance"],
        )
        # The Ih-table state for the Quickening rejection example to consume.
        # The unit cell and space group come from the first active scaler's
        # experiment, exactly as `determine_Esq_outlier_index_arrays`
        # receives it.
        first_active = actives[0]
        crystal = first_active.experiment.crystal
        save_json(
            output / f"outlier-pass-{len(state['passes'])}-input.json",
            {
                "n_rows": int(simple["n_refl"]),
                "n_groups": int(simple["n_groups"]),
                "zmax": simple["zmax"],
                "emax": 10.0,
                "scope": scope,
                "key_pair": simple["key"][:, 0].astype(np.int64).tolist(),
                "key_source": simple["key"][:, 1].astype(np.int64).tolist(),
                "group": simple["group_id"].tolist(),
                "intensity": simple["intensity"].tolist(),
                "g": simple["g"].tolist(),
                "weight": simple["w"].tolist(),
                "variance": simple["variance"].tolist(),
                "asu": [[int(v) for v in row] for row in simple["asu"]],
                "subset": subset_row.tolist(),
                "unit_cell": [float(v) for v in crystal.get_unit_cell().parameters()],
                "space_group": crystal.to_dict().get("space_group_hall_symbol", ""),
            },
        )
        save_json(output / f"outlier-pass-{len(state['passes'])}.json", rec)
        state["passes"].append(rec["scope"])
        state["simple"] = None
        state["e2"] = None

    def cap_single_round(self):
        state["scope"] = "single"
        state["valid_keys"] = [
            row_keys(self.reflection_table)[
                self.suitable_refl_for_scaling_sel.as_numpy_array()
            ]
        ]
        state["simple"] = None
        state["e2"] = None
        orig_single(self)
        _finalize(self, "single")

    def cap_multi_round(self, target=None):
        state["scope"] = "multi"
        state["valid_keys"] = suitable_keys(self)
        state["simple"] = None
        state["e2"] = None
        orig_multi(self, target)
        _finalize(self, "multi")

    orj.SimpleNormDevOutlierRejection.__init__ = cap_init
    orj.SimpleNormDevOutlierRejection._do_outlier_rejection = cap_do
    orj.determine_Esq_outlier_index_arrays = cap_esq
    scaler_mod.determine_Esq_outlier_index_arrays = cap_esq
    orig_single = scaler_mod.SingleScaler.round_of_outlier_rejection
    orig_multi = scaler_mod.MultiScaler._round_of_outlier_rejection
    scaler_mod.SingleScaler.round_of_outlier_rejection = cap_single_round
    scaler_mod.MultiScaler._round_of_outlier_rejection = cap_multi_round

    output.mkdir(parents=True, exist_ok=True)
    log.config(verbosity=0, logfile=str(output / "capture5a.log"))
    params = scale_phil.fetch(source=parse((fixture / "scale.phil").read_text())).extract()
    params.output.html = str(output / "scale.html")
    try:
        experiments = ExperimentList()
        tables = []
        for i in range(2):
            experiments.extend(
                load.experiment_list(fixture / f"input-{i}.expt", check_format=False)
            )
            tables.append(flex.reflection_table.from_file(fixture / f"input-{i}.refl"))
        algorithm = ScalingAlgorithm(params, experiments, tables)
        algorithm.run()
    finally:
        orj.SimpleNormDevOutlierRejection.__init__ = orig_init
        orj.SimpleNormDevOutlierRejection._do_outlier_rejection = orig_do
        orj.determine_Esq_outlier_index_arrays = orig_esq
        scaler_mod.determine_Esq_outlier_index_arrays = orig_esq
        scaler_mod.SingleScaler.round_of_outlier_rejection = orig_single
        scaler_mod.MultiScaler._round_of_outlier_rejection = orig_multi
    save_json(output / "outlier-passes.json", {"passes": state["passes"]})


def capture5b(fixture, output):
    """Capture per-pass error-model checkpoints (packet 5b).

    For each do_error_analysis pass (the mid pass with reselect=True and the
    final pass with reselect=False) record the fresh Ih-table input to
    run_error_model_refinement (per-row key, group id, intensity, variance,
    model scale g, Ih value, partiality, min_partiality, use_stills_filtering,
    n_bins, min_Isigma, min_multiplicity, min_Ih and the model's initial
    a/b), the post-refinement state (status, error message, final a/b,
    n_filtered, binner outputs, sortedx/sortedy and the filtered-row keys),
    the global-Ih-table rows and weights after the pass's update_weights, and
    the output-side state of prepare_reflection_tables_for_output (per-scaler
    intensity, variance before/after, inverse_scale_factor_variance, g, outlier
    flags, var_cov non_zeroes and the error-model parameters).

    Writes error-pass-N-input.json (per-pass fresh-table input),
    error-pass-N.json/.npz (per-pass post-fit state), error-passes.json and
    error-output-input.json/.npz (the output-side state).
    """
    import dials.algorithms.scaling.scaler as scaler_mod

    state = {
        "active_scalers": [],
        "valid_keys": None,
        "outliers": None,
        "passes": [],
        "current_pass": None,
        "output_records": None,
    }

    def _setup_pass(scaler):
        state["active_scalers"] = list(scaler.active_scalers)
        state["valid_keys"] = [
            row_keys(s.reflection_table)[
                s.suitable_refl_for_scaling_sel.as_numpy_array()
            ]
            for s in state["active_scalers"]
        ]
        state["outliers"] = [
            s.outliers.as_numpy_array() for s in state["active_scalers"]
        ]

    def _fresh_keys(block):
        frame = block.Ih_table
        dataset = frame["dataset_id"].to_numpy()
        loc = frame["loc_indices"].to_numpy()
        keys = np.zeros((len(frame), 2), dtype=np.uint64)
        for i, vk in enumerate(state["valid_keys"]):
            filtered = vk[~state["outliers"][i]]
            mask = dataset == i
            keys[mask] = filtered[loc[mask].astype(np.intp)]
        return keys

    def _global_rows(scaler):
        keys, intensities, variances, weights = [], [], [], []
        for block in scaler.global_Ih_table.blocked_data_list:
            frame = block.Ih_table
            dataset = frame["dataset_id"].to_numpy()
            loc = frame["loc_indices"].to_numpy()
            keys_block = np.zeros((len(frame), 2), dtype=np.uint64)
            for i, vk in enumerate(state["valid_keys"]):
                mask = dataset == i
                keys_block[mask] = vk[loc[mask].astype(np.intp)]
            keys.append(keys_block)
            intensities.append(frame["intensity"].to_numpy())
            variances.append(frame["variance"].to_numpy())
            weights.append(frame["weights"].to_numpy())
        return (
            np.concatenate(keys),
            np.concatenate(intensities),
            np.concatenate(variances),
            np.concatenate(weights),
        )

    orig_refine = scaler_mod.run_error_model_refinement

    def cap_refine(model, Ih_table, min_partiality=0.4, use_stills_filtering=False):
        block = Ih_table.blocked_data_list[0]
        frame = block.Ih_table
        csc = block._csc_h_index_matrix
        group_id = np.zeros(block.size, dtype=np.int64)
        for g in range(block.n_groups):
            group_id[csc.getcol(g).indices] = g
        keys = _fresh_keys(block)
        intensity = frame["intensity"].to_numpy().copy()
        variance = frame["variance"].to_numpy().copy()
        gvals = frame["inverse_scale_factor"].to_numpy().copy()
        partiality = (
            frame["partiality"].to_numpy().copy() if "partiality" in frame else None
        )
        ih = block.Ih_values.copy()
        initial_a, initial_b = [float(v) for v in model.parameters]
        pass_idx = len(state["passes"])
        rec = {
            "pass_idx": pass_idx,
            "input": {
                "n_rows": int(block.size),
                "n_groups": int(block.n_groups),
                "min_partiality": float(min_partiality),
                "use_stills_filtering": bool(use_stills_filtering),
                "n_bins": int(model.params.n_bins),
                "min_Isigma": float(model.params.stills.min_Isigma),
                "min_multiplicity": int(model.params.stills.min_multiplicity),
                "min_Ih": float(model.params.min_Ih),
                "initial_a": initial_a,
                "initial_b": initial_b,
                "key_pair": keys[:, 0].astype(np.int64).tolist(),
                "key_source": keys[:, 1].astype(np.int64).tolist(),
                "group": group_id.tolist(),
                "intensity": intensity.tolist(),
                "variance": variance.tolist(),
                "g": gvals.tolist(),
                "ih": ih.tolist(),
                "partiality": partiality.tolist() if partiality is not None else None,
            },
        }
        state["current_pass"] = rec
        status, error = "ok", None
        try:
            result = orig_refine(
                model, Ih_table, min_partiality, use_stills_filtering
            )
            return result
        except (ValueError, RuntimeError) as e:
            status, error = "failed", str(e)
            raise
        finally:
            _record_pass(rec, model, status, error)

    def _record_pass(rec, model, status, error):
        pass_idx = rec["pass_idx"]
        save_json(output / f"error-pass-{pass_idx}-input.json", rec["input"])
        rec["status"] = status
        rec["error"] = error
        rec["final_a"], rec["final_b"] = [float(v) for v in model.parameters]
        rec["n_filtered"] = None
        rec["bin_boundaries"] = None
        rec["refl_per_bin"] = None
        rec["mean_intensities"] = None
        rec["bin_variances"] = None
        rec["initial_variances"] = None
        rec["sortedx"] = None
        rec["sortedy"] = None
        rec["filtered_keys"] = None
        rec["filtered_group"] = None
        if status == "ok":
            binner = model.binner
            rec["n_filtered"] = int(model.n_refl)
            rec["bin_boundaries"] = [
                float(v) for v in binner.binning_info["bin_boundaries"]
            ]
            rec["refl_per_bin"] = [
                float(v) for v in binner.binning_info["refl_per_bin"]
            ]
            rec["mean_intensities"] = [
                float(v) for v in binner.binning_info["mean_intensities"]
            ]
            rec["bin_variances"] = [
                float(v) for v in binner.binning_info["bin_variances"]
            ]
            rec["initial_variances"] = [
                float(v) for v in binner.binning_info["initial_variances"]
            ]
            rec["sortedx"] = np.asarray(flumpy.to_numpy(model.sortedx)).tolist()
            rec["sortedy"] = np.asarray(flumpy.to_numpy(model.sortedy)).tolist()
            filtered = model.filtered_Ih_table
            fframe = filtered.Ih_table
            floc = fframe["loc_indices"].to_numpy()
            f_dataset = fframe["dataset_id"].to_numpy()
            fkeys = np.zeros((len(fframe), 2), dtype=np.uint64)
            for i, vk in enumerate(state["valid_keys"]):
                filtered_keys = vk[~state["outliers"][i]]
                mask = f_dataset == i
                fkeys[mask] = filtered_keys[floc[mask].astype(np.intp)]
            rec["filtered_keys"] = fkeys
            csc = filtered._csc_h_index_matrix
            rec["filtered_group"] = np.zeros(filtered.size, dtype=np.int64)
            for g in range(filtered.n_groups):
                rec["filtered_group"][csc.getcol(g).indices] = g

    def _record_global(scaler, pass_idx):
        rec = state["current_pass"]
        keys, intensities, variances, weights = _global_rows(scaler)
        rec["global_key_pair"] = keys[:, 0].astype(np.int64).tolist()
        rec["global_key_source"] = keys[:, 1].astype(np.int64).tolist()
        rec["global_intensity"] = intensities
        rec["global_variance"] = variances
        rec["global_weights"] = weights
        np.savez_compressed(
            output / f"error-pass-{pass_idx}.npz",
            sortedx=np.array(rec["sortedx"] if rec["sortedx"] is not None else []),
            sortedy=np.array(rec["sortedy"] if rec["sortedy"] is not None else []),
            filtered_key_pair=(
                rec["filtered_keys"][:, 0]
                if rec["filtered_keys"] is not None
                else np.array([], dtype=np.uint64)
            ),
            filtered_key_source=(
                rec["filtered_keys"][:, 1]
                if rec["filtered_keys"] is not None
                else np.array([], dtype=np.uint64)
            ),
            filtered_group=(
                rec["filtered_group"]
                if rec["filtered_group"] is not None
                else np.array([], dtype=np.int64)
            ),
            global_key_pair=np.array(rec["global_key_pair"], dtype=np.int64),
            global_key_source=np.array(rec["global_key_source"], dtype=np.int64),
            global_intensity=np.asarray(rec["global_intensity"]),
            global_variance=np.asarray(rec["global_variance"]),
            global_weights=np.asarray(rec["global_weights"]),
        )
        save_json(
            output / f"error-pass-{pass_idx}.json",
            {
                "pass_idx": pass_idx,
                "status": rec["status"],
                "error": rec["error"],
                "initial_a": rec["input"]["initial_a"],
                "initial_b": rec["input"]["initial_b"],
                "final_a": rec["final_a"],
                "final_b": rec["final_b"],
                "n_filtered": rec["n_filtered"],
                "n_rows": rec["input"]["n_rows"],
                "n_groups": rec["input"]["n_groups"],
                "bin_boundaries": rec["bin_boundaries"],
                "refl_per_bin": rec["refl_per_bin"],
                "mean_intensities": rec["mean_intensities"],
                "bin_variances": rec["bin_variances"],
                "initial_variances": rec["initial_variances"],
            },
        )
        state["passes"].append(rec)
        state["current_pass"] = None

    orig_multi_opt = scaler_mod.MultiScalerBase.perform_error_optimisation
    orig_single_opt = scaler_mod.SingleScaler.perform_error_optimisation

    def cap_multi_opt(self, update_Ih=True):
        _setup_pass(self)
        orig_multi_opt(self, update_Ih)
        _record_global(self, len(state["passes"]))

    def cap_single_opt(self, update_Ih=True):
        _setup_pass(self)
        orig_single_opt(self, update_Ih)
        _record_global(self, len(state["passes"]))

    orig_output = scaler_mod.ScalerBase.prepare_reflection_tables_for_output

    def cap_output(self):
        records = []
        for s in self.active_scalers:
            table = s.reflection_table
            records.append(
                {
                    "identifier": s.experiment.identifier,
                    "key": row_keys(table),
                    "intensity": flumpy.to_numpy(table["intensity"]).copy(),
                    "variance_before": flumpy.to_numpy(table["variance"]).copy(),
                    "isfv_before": flumpy.to_numpy(
                        table["inverse_scale_factor_variance"]
                    ).copy(),
                    "g": flumpy.to_numpy(table["inverse_scale_factor"]).copy(),
                    "outlier_before": np.asarray(
                        table.get_flags(table.flags.outlier_in_scaling)
                    ).copy(),
                    "var_cov_non_zeroes": int(s.var_cov_matrix.non_zeroes),
                    "error_model": [
                        float(v)
                        for v in s.experiment.scaling_model.error_model.parameters
                    ],
                }
            )
        result = orig_output(self)
        for j, s in enumerate(self.active_scalers):
            table = s.reflection_table
            records[j]["variance_after"] = flumpy.to_numpy(table["variance"]).copy()
            records[j]["outlier_after"] = np.asarray(
                table.get_flags(table.flags.outlier_in_scaling)
            ).copy()
        state["output_records"] = records
        return result

    scaler_mod.run_error_model_refinement = cap_refine
    scaler_mod.MultiScalerBase.perform_error_optimisation = cap_multi_opt
    scaler_mod.SingleScaler.perform_error_optimisation = cap_single_opt
    scaler_mod.ScalerBase.prepare_reflection_tables_for_output = cap_output

    output.mkdir(parents=True, exist_ok=True)
    log.config(verbosity=0, logfile=str(output / "capture5b.log"))
    params = scale_phil.fetch(source=parse((fixture / "scale.phil").read_text())).extract()
    # The observer/plots step at the end of algorithm.run() may fail (e.g. with
    # a report-generation KeyError on the scaled tables); the scaling state we
    # capture is complete by then, so tolerate and record it.
    run_error = None
    try:
        experiments = ExperimentList()
        tables = []
        for i in range(2):
            experiments.extend(
                load.experiment_list(fixture / f"input-{i}.expt", check_format=False)
            )
            tables.append(flex.reflection_table.from_file(fixture / f"input-{i}.refl"))
        algorithm = ScalingAlgorithm(params, experiments, tables)
        algorithm.run()
    except Exception as e:
        import traceback

        run_error = f"{type(e).__name__}: {e}"
        (output / "capture5b-traceback.log").write_text(traceback.format_exc())
    finally:
        scaler_mod.run_error_model_refinement = orig_refine
        scaler_mod.MultiScalerBase.perform_error_optimisation = orig_multi_opt
        scaler_mod.SingleScaler.perform_error_optimisation = orig_single_opt
        scaler_mod.ScalerBase.prepare_reflection_tables_for_output = orig_output
    save_json(
        output / "error-passes.json",
        {
            "run_error": run_error,
            "passes": [
                {
                    "pass_idx": rec["pass_idx"],
                    "status": rec["status"],
                    "error": rec["error"],
                    "initial_a": rec["input"]["initial_a"],
                    "initial_b": rec["input"]["initial_b"],
                    "final_a": rec["final_a"],
                    "final_b": rec["final_b"],
                    "n_filtered": rec["n_filtered"],
                }
                for rec in state["passes"]
            ]
        },
    )
    output_records = state["output_records"] or []
    save_json(
        output / "error-output-input.json",
        {
            "n_scalers": len(output_records),
            "scalers": [
                {
                    "identifier": rec["identifier"],
                    "n_rows": len(rec["key"]),
                    "var_cov_non_zeroes": rec["var_cov_non_zeroes"],
                    "error_model": rec["error_model"],
                }
                for rec in output_records
            ],
        },
    )
    np.savez_compressed(
        output / "error-output-input.npz",
        **{
            f"{i}_key_pair": rec["key"][:, 0].astype(np.int64)
            for i, rec in enumerate(output_records)
        },
        **{
            f"{i}_key_source": rec["key"][:, 1].astype(np.int64)
            for i, rec in enumerate(output_records)
        },
        **{f"{i}_intensity": rec["intensity"] for i, rec in enumerate(output_records)},
        **{
            f"{i}_variance_before": rec["variance_before"]
            for i, rec in enumerate(output_records)
        },
        **{
            f"{i}_variance_after": rec["variance_after"]
            for i, rec in enumerate(output_records)
        },
        **{f"{i}_isfv_before": rec["isfv_before"] for i, rec in enumerate(output_records)},
        **{f"{i}_g": rec["g"] for i, rec in enumerate(output_records)},
        **{
            f"{i}_outlier_before": rec["outlier_before"]
            for i, rec in enumerate(output_records)
        },
        **{
            f"{i}_outlier_after": rec["outlier_after"]
            for i, rec in enumerate(output_records)
        },
    )


def capture_fits(fixture, output):
    """Capture every joint refinement pass of a full DIALS run.

    For each `scaling_refinery` the run creates (pass 1, 2 and 3 of the joint
    sequence), record at creation the starting parameter vector and the fit
    Ih-table rows (key, ASU index, intensity, variance, weight) in block
    order, then per accepted step the journal row and a snapshot of the
    parameter vector (see `run_first_round` for why the snapshot is needed),
    and finally the stop reason and the final vector.
    Writes `fit-N.json` (journal) and `fit-N.npz` (rows) per pass and
    `fits.json` (the pass count).
    """
    import dials.algorithms.scaling.scaler as scaler_mod

    original = scaler_mod.scaling_refinery
    fits = []

    def capturing(engine, scaler, target, prediction_parameterisation, max_iterations):
        refinery = original(
            engine=engine,
            scaler=scaler,
            target=target,
            prediction_parameterisation=prediction_parameterisation,
            max_iterations=max_iterations,
        )
        valid_keys = suitable_keys(scaler)
        keys, asu, intensity, variance, weight = [], [], [], [], []
        for block in scaler.get_blocks_for_minimisation():
            frame = block.Ih_table
            keys.append(block_row_keys(block, valid_keys))
            asu.append(np.array(block.asu_miller_index, dtype=np.int64).reshape(-1, 3))
            intensity.append(frame["intensity"].to_numpy().copy())
            variance.append(frame["variance"].to_numpy().copy())
            weight.append(frame["weights"].to_numpy().copy())
        record = {
            "refinery": refinery,
            "initial_param": [float(v) for v in prediction_parameterisation.get_param_vals()],
            "snapshots": [],
            "rows": {
                "key": np.concatenate(keys),
                "asu": np.concatenate(asu),
                "intensity": np.concatenate(intensity),
                "variance": np.concatenate(variance),
                "weight": np.concatenate(weight),
            },
        }
        original_cb = refinery.callback_after_step

        def callback(minimizer):
            record["snapshots"].append([float(v) for v in refinery.x])
            return original_cb(minimizer)

        refinery.callback_after_step = callback
        fits.append(record)
        return refinery

    output.mkdir(parents=True, exist_ok=True)
    log.config(verbosity=0, logfile=str(output / "capturefits.log"))
    params = scale_phil.fetch(source=parse((fixture / "scale.phil").read_text())).extract()
    params.output.html = str(output / "scale.html")
    scaler_mod.scaling_refinery = capturing
    try:
        experiments = ExperimentList()
        tables = []
        for i in range(2):
            experiments.extend(
                load.experiment_list(fixture / f"input-{i}.expt", check_format=False)
            )
            tables.append(flex.reflection_table.from_file(fixture / f"input-{i}.refl"))
        algorithm = ScalingAlgorithm(params, experiments, tables)
        algorithm.run()
    finally:
        scaler_mod.scaling_refinery = original
    for n, record in enumerate(fits):
        refinery = record["refinery"]
        history = refinery.history
        assert len(record["snapshots"]) == history.get_nrows(), n
        steps = [
            {
                "step": i,
                "num_reflections": int(history["num_reflections"][i]),
                "objective": float(history["objective"][i]),
                "rmsd": float(list(history["rmsd"][i])[0]),
                "parameter_vector": record["snapshots"][i],
            }
            for i in range(history.get_nrows())
        ]
        save_json(
            output / f"fit-{n}.json",
            {
                "initial_param": record["initial_param"],
                "final_param": [float(v) for v in refinery.x],
                "steps": steps,
                "n_steps": len(steps),
                "reason": history.reason_for_termination,
            },
        )
        rows = record["rows"]
        np.savez_compressed(
            output / f"fit-{n}.npz",
            key_pair=rows["key"][:, 0].astype(np.uint64),
            key_source=rows["key"][:, 1].astype(np.uint64),
            asu=rows["asu"],
            intensity=rows["intensity"],
            variance=rows["variance"],
            weight=rows["weight"],
        )
    save_json(output / "fits.json", {"n_fits": len(fits)})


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
    full = commands.add_parser("materialise")
    full.add_argument("fixture", type=Path, help="a prepare output (scaling-inputs.json)")
    full.add_argument("output", type=Path)
    full.add_argument("--nproc", type=int, default=8)
    replay = commands.add_parser("run")
    replay.add_argument("fixture", type=Path)
    replay.add_argument("output", type=Path)
    cap = commands.add_parser("capture4")
    cap.add_argument("fixture", type=Path)
    cap.add_argument("output", type=Path)
    cap5a = commands.add_parser("capture5a")
    cap5a.add_argument("fixture", type=Path)
    cap5a.add_argument("output", type=Path)
    cap5b = commands.add_parser("capture5b")
    cap5b.add_argument("fixture", type=Path)
    cap5b.add_argument("output", type=Path)
    capfits = commands.add_parser("capturefits")
    capfits.add_argument("fixture", type=Path)
    capfits.add_argument("output", type=Path)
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
    elif args.command == "materialise":
        materialise(args.fixture.resolve(), args.output.resolve(), args.nproc)
    elif args.command == "run":
        run(args.fixture.resolve(), args.output.resolve())
    elif args.command == "capture4":
        capture4(args.fixture.resolve(), args.output.resolve())
    elif args.command == "capture5a":
        capture5a(args.fixture.resolve(), args.output.resolve())
    elif args.command == "capture5b":
        capture5b(args.fixture.resolve(), args.output.resolve())
    elif args.command == "capturefits":
        capture_fits(args.fixture.resolve(), args.output.resolve())
    else:
        compare(args.first, args.second)


if __name__ == "__main__":
    main()
