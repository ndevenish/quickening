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
    else:
        compare(args.first, args.second)


if __name__ == "__main__":
    main()
