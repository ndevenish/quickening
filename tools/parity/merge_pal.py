"""Capture `dials.merge` baselines for `quicken merge` (merge plan, packet 1).

Runs DIALS' two merge entry points on a fixture's DIALS-scaled `run-1/scaled.{expt,refl}`
and records checkpoints between their stages:

- `command`: the `dials.merge` command (`dials.command_line.merge.run`), in process.
- `xia2`: what `xia2.ssx_reduce`'s `_merge` does: `save_scaled_array_for_merge` writes the
  minimal `group_0_0` table, `prepare_scaled_array` builds the miller array, and
  `merge` (→ `merge_scaled_array_to_mtz_with_report_collection`) merges it. When table 1
  shows a "Suggested" limit, xia2 merges again at that limit (`xia2-cut`).

Each entry point runs in its own process (DIALS configures logging per run), with the
DIALS functions between stages wrapped to record what passes through them. Nothing is
reimplemented: the outputs are DIALS' own.

Then the merging statistics are recomputed from the recorded unmerged array with the
half-dataset split reseeded (seeds 1..N, every `split_unmerged` call of a trial using the
trial's seed, as DIALS uses seed 0 for every call). Seed 0 is replayed the same way and
must reproduce the captured run exactly. The spread over seeds is the statistical
tolerance for quicken's own split.

Usage (DIALS python):
  merge_pal.py derive <src-fixture> <dst-fixture>
      [--space-group SG] [--min-d D] [--crystals N] [--replicate K [--noise S]]
  merge_pal.py capture <fixture> <out> [--seeds 50] [--variant NAME:key=value,...]
      [--command-extra key=value,...] [--no-xia2]
  merge_pal.py compare <out-a> <out-b>

The commands and results are in docs/quicken-merge-parity.md.
"""

import argparse
import dataclasses
import json
import os
import re
import resource
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# The parameters xia2.ssx_reduce passes to its merge (reduction notes §6), given to the
# command so both entry points merge the same way. `assess_space_group` is off in
# xia2 and unsupported by quicken.
COMMAND_PARAMS = [
    "partiality_threshold=0.25",
    "combine_partials=False",
    "assess_space_group=False",
    "output.additional_stats=True",
]
XIA2_PARTIALITY_THRESHOLD = 0.25


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=_json_default) + "\n")


def _json_default(value):
    from scitbx.array_family import flex

    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (flex.double, flex.int, flex.size_t, flex.bool)):
        return list(value)
    raise TypeError(f"not JSON serialisable: {type(value)}")


def plain(value, depth=0):
    """Scalars, lists and dicts of an object's state, for JSON; skips arrays and objects."""
    from scitbx.array_family import flex

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (flex.double, flex.int, flex.size_t, flex.bool)):
        return list(value)
    if depth > 3:
        return None
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: plain(getattr(value, f.name), depth + 1)
                for f in dataclasses.fields(value)}
    if isinstance(value, tuple) and hasattr(value, "_asdict"):
        return {k: plain(v, depth + 1) for k, v in value._asdict().items()}
    if isinstance(value, (list, tuple)):
        return [plain(v, depth + 1) for v in value]
    if isinstance(value, dict):
        return {str(k): plain(v, depth + 1) for k, v in value.items()}
    return None


def stats_state(obj):
    """The scalar state of a merging_stats bin or overall object."""
    out = {}
    for key, value in sorted(vars(obj).items()):
        converted = plain(value)
        if converted is not None or value is None:
            out[key] = converted
    return out


def dataset_stats(stats):
    """An iotbx dataset_statistics (DIALS' ExtendedDatasetStatistics), as JSON."""
    if stats is None:
        return None
    out = {
        "overall": stats_state(stats.overall),
        "bins": [stats_state(b) for b in stats.bins],
    }
    for key, value in sorted(vars(stats).items()):
        if key in ("overall", "bins"):
            continue
        converted = plain(value)
        if converted is not None:
            out[key] = converted
    return out


def miller_arrays(prefix, arrays):
    """npz entries for (name, miller array) pairs: indices, data, sigmas."""
    out = {}
    for name, array in arrays:
        if array is None:
            continue
        out[f"{prefix}{name}_hkl"] = np.array(array.indices(), dtype=np.int32).reshape(-1, 3)
        data = array.data()
        out[f"{prefix}{name}_data"] = np.array(data)
        if array.sigmas() is not None:
            out[f"{prefix}{name}_sigma"] = np.array(array.sigmas())
    return out


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def versions():
    import cctbx
    import dials.util.version
    import gemmi
    import xia2.XIA2Version

    try:
        from libtbx import env

        cctbx_dir = Path(env.dist_path("cctbx")).parent
    except Exception:
        cctbx_dir = Path(cctbx.__file__).parent
    cctbx_version = None
    try:
        from importlib.metadata import version

        cctbx_version = version("cctbx-base")
    except Exception:
        pass
    return {
        "dials": dials.util.version.dials_version(),
        "xia2": xia2.XIA2Version.Version,
        "cctbx": cctbx_version,
        "cctbx_path": str(cctbx_dir),
        "gemmi": gemmi.__version__,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }


class Recorder:
    """Wraps DIALS merge functions; collects what passes through them."""

    def __init__(self, out):
        self.out = out
        self.npz = {}
        self.data = {"stats_calls": [], "resolution_fits": [], "truncate": []}
        self.scaled_array = None
        self.stats_args = None

    def install(self):
        import dials.algorithms.merging.merge as M

        rec = self
        names = ("filter_reflection_table", "merge_scaled_array",
                 "merging_stats_from_scaled_array", "resolution_cc_half", "truncate",
                 "show_wilson_scaling_analysis")
        self.originals = {name: getattr(M, name) for name in names}

        original_filter = M.filter_reflection_table

        def filter_reflection_table(table, *args, **kwargs):
            result = original_filter(table, *args, **kwargs)
            rec.record_filtered(result, kwargs)
            return result

        M.filter_reflection_table = filter_reflection_table

        original_msa = M.merge_scaled_array

        def merge_scaled_array(experiments, scaled_array, *args, **kwargs):
            rec.scaled_array = scaled_array
            rec.npz.update(miller_arrays("unmerged_", [("", scaled_array)]))
            merged, merged_anom, stats_data = original_msa(
                experiments, scaled_array, *args, **kwargs
            )
            rec.npz.update(
                miller_arrays("", [("merged", merged.array()),
                                   ("merged_anom", merged_anom and merged_anom.array())])
            )
            rec.npz["merged_n"] = np.array(merged.redundancies().data())
            if merged_anom is not None:
                rec.npz["merged_anom_n"] = np.array(merged_anom.redundancies().data())
            rec.data["merged_r_int"] = merged.r_int()
            rec.data["merged_anom_r_int"] = merged_anom and merged_anom.r_int()
            return merged, merged_anom, stats_data

        M.merge_scaled_array = merge_scaled_array

        original_stats = M.merging_stats_from_scaled_array

        def merging_stats_from_scaled_array(array, *args, **kwargs):
            call = {"n_obs": array.size(), "args": plain(args), "kwargs": plain(kwargs),
                    "d_max_min": list(array.d_max_min())}
            if rec.stats_args is None:
                rec.stats_args = (args, kwargs)
            try:
                stats, anom = original_stats(array, *args, **kwargs)
            except Exception as e:
                call["error"] = f"{type(e).__name__}: {e}"
                rec.data["stats_calls"].append(call)
                raise
            n = len(rec.data["stats_calls"])
            call["stats"] = dataset_stats(stats)
            call["anom_stats"] = dataset_stats(anom)
            if stats.merged_half_datasets is not None:
                h = stats.merged_half_datasets
                rec.npz.update(miller_arrays(f"stats{n}_half", [("1", h.data1), ("2", h.data2)]))
                rec.npz[f"stats{n}_half1_n"] = np.array(h.multiplicity1.data())
                rec.npz[f"stats{n}_half2_n"] = np.array(h.multiplicity2.data())
            rec.data["stats_calls"].append(call)
            return stats, anom

        M.merging_stats_from_scaled_array = merging_stats_from_scaled_array

        original_fit = M.resolution_cc_half

        def resolution_cc_half(stats, *args, **kwargs):
            fit = {
                "args": plain(args),
                "kwargs": plain(kwargs),
                "input_d_min": [b.d_min for b in stats.bins],
                "input_d_max": [b.d_max for b in stats.bins],
                "input_cc_one_half": [b.cc_one_half for b in stats.bins],
                "input_cc_one_half_critical_value": [
                    getattr(b, "cc_one_half_critical_value", None) for b in stats.bins
                ],
            }
            try:
                result = original_fit(stats, *args, **kwargs)
            except Exception as e:
                fit["error"] = f"{type(e).__name__}: {e}"
                rec.data["resolution_fits"].append(fit)
                raise
            fit.update({k: plain(v) for k, v in result._asdict().items()})
            rec.data["resolution_fits"].append(fit)
            return result

        M.resolution_cc_half = resolution_cc_half

        original_truncate = M.truncate

        def truncate(merged_intensities, *args, **kwargs):
            amplitudes, anom_amplitudes, dano = original_truncate(
                merged_intensities, *args, **kwargs
            )
            n = len(rec.data["truncate"])
            rec.data["truncate"].append({
                "n_input": merged_intensities.size(),
                "anomalous": merged_intensities.anomalous_flag(),
                "n_amplitudes": amplitudes.size(),
                "n_anom_amplitudes": anom_amplitudes and anom_amplitudes.size(),
                "n_rejected": merged_intensities.size()
                - (anom_amplitudes or amplitudes).size(),
                "kwargs": plain(kwargs),
            })
            rec.npz.update(miller_arrays(f"fw{n}_", [
                ("input", merged_intensities), ("F", amplitudes),
                ("Fanom", anom_amplitudes), ("dano", dano),
            ]))
            return amplitudes, anom_amplitudes, dano

        M.truncate = truncate

        original_wilson = M.show_wilson_scaling_analysis

        def show_wilson_scaling_analysis(*args, **kwargs):
            b = original_wilson(*args, **kwargs)
            rec.data["wilson_b"] = b
            return b

        M.show_wilson_scaling_analysis = show_wilson_scaling_analysis

    def uninstall(self):
        import dials.algorithms.merging.merge as M

        for name, original in self.originals.items():
            setattr(M, name, original)

    def record_filtered(self, table, kwargs):
        from dxtbx import flumpy

        self.data["filter_kwargs"] = plain(kwargs)
        self.data["n_filtered"] = len(table)
        for name in ("parity_pair", "parity_source_row", "id", "partial_id"):
            if name in table:
                self.npz[f"filtered_{name}"] = flumpy.to_numpy(table[name]).copy()
        self.npz["filtered_hkl"] = np.array(table["miller_index"], dtype=np.int32).reshape(-1, 3)
        for name in ("intensity.scale.value", "intensity.scale.variance",
                     "inverse_scale_factor", "d", "partiality"):
            if name in table:
                self.npz[f"filtered_{name}"] = flumpy.to_numpy(table[name]).copy()

    def save(self):
        np.savez_compressed(self.out / "checkpoints.npz", **self.npz)
        self.data["peak_rss_mb"] = rss_mb()
        save_json(self.out / "checkpoints.json", self.data)


def run_command(fixture_dir, out, extra):
    """The dials.merge command, in process, with recorders."""
    from dials.command_line import merge as merge_cli

    out.mkdir(parents=True)
    rec = Recorder(out)
    rec.install()
    run_dir = fixture_dir / "run-1"
    args = [
        str(run_dir / "scaled.expt"), str(run_dir / "scaled.refl"), *COMMAND_PARAMS,
        f"output.mtz={out / 'merged.mtz'}", f"output.json={out / 'merged.json'}",
        "output.html=None", f"output.log={out / 'dials.merge.log'}",
        *extra,  # last, so a variant can override the outputs (e.g. output.json=None)
    ]
    (out / "args.json").write_text(json.dumps(args, indent=2) + "\n")
    start = time.monotonic()
    merge_cli.run(args)
    rec.data["wall_s"] = time.monotonic() - start
    rec.save()
    return rec


XIA2_LIMIT = re.compile(r"High resolution limit\s+(\d+(?:\.\d+)?)")


def run_xia2(fixture_dir, out):
    """xia2.ssx_reduce's _merge for a single scaled file pair and one merge group."""
    from cctbx import uctbx
    from dials.array_family import flex
    from dials.util.image_grouping import GroupsForExpt, SplittingIterable
    from dxtbx.serialize import load
    from xia2.Modules.SSX import data_reduction_programs as P
    from xia2.Modules.SSX import yml_handling as Y
    from xia2.Modules.SSX.data_reduction_definitions import FilePair

    out.mkdir(parents=True)
    rec = Recorder(out)
    rec.install()
    # Keep the row keys through xia2's column trim and record its filter's output.
    P.scaled_cols_to_keep.extend(["parity_pair", "parity_source_row"])
    original_filter = Y.filter_reflection_table

    def filter_reflection_table(table, *args, **kwargs):
        result = original_filter(table, *args, **kwargs)
        rec.record_filtered(result.select(result["inverse_scale_factor"] > 0), kwargs)
        return result

    Y.filter_reflection_table = filter_reflection_table

    start = time.monotonic()
    run_dir = fixture_dir / "run-1"
    pair = FilePair(run_dir / "scaled.expt", run_dir / "scaled.refl")
    uc_params = [flex.double() for _ in range(6)]
    for c in load.experiment_list(pair.expt, check_format=False).crystals():
        unit_cell = c.get_recalculated_unit_cell() or c.get_unit_cell()
        for i, p in enumerate(unit_cell.parameters()):
            uc_params[i].append(p)
    best_unit_cell = uctbx.unit_cell(parameters=[flex.median(p) for p in uc_params])
    rec.data["best_unit_cell"] = list(best_unit_cell.parameters())
    params = SimpleNamespace(
        d_min=None, partiality_threshold=XIA2_PARTIALITY_THRESHOLD,
        central_unit_cell=best_unit_cell,
    )
    work = out / "work"
    work.mkdir()
    name, group_pair = Y.save_scaled_array_for_merge(
        SplittingIterable(work, pair, 0, 0, GroupsForExpt(0), "merged", params)
    )
    scaled_array, experiments = P.prepare_scaled_array([group_pair], best_unit_cell)
    result = P.merge(work, scaled_array, experiments, None, best_unit_cell,
                     XIA2_PARTIALITY_THRESHOLD, name)
    rec.data["wall_s"] = time.monotonic() - start
    rec.data["table_1_stats"] = result.table_1_stats
    limit = None
    if result.table_1_stats and "Suggested" in result.table_1_stats:
        match = XIA2_LIMIT.search(result.table_1_stats.split("\n")[1])
        if match:
            limit = float(match.group(1))
    rec.data["suggested_limit"] = limit
    rec.save()
    if limit is not None:
        # xia2 merges again at the suggested limit, in place of the full merge.
        cut = Recorder(out / "cut")
        (out / "cut").mkdir()
        rec.uninstall()
        cut.install()
        data = scaled_array.select(scaled_array.d_spacings().data() >= limit)
        cut_work = out / "cut" / "work"
        cut_work.mkdir()
        cut_result = P.merge(cut_work, data, experiments, limit, best_unit_cell,
                             XIA2_PARTIALITY_THRESHOLD, name)
        cut.data["table_1_stats"] = cut_result.table_1_stats
        cut.data["applied_d_min"] = limit
        cut.save()
    return rec


def split_key_values(stats, anom):
    """Per-bin and overall values that depend on the half-dataset split."""
    def row(obj):
        return {k: getattr(obj, k, None) for k in ("cc_one_half", "cc_one_half_n_refl",
                                                    "cc_anom", "cc_one_half_significance")}

    out = {"bins": [row(b) for b in stats.bins], "overall": row(stats.overall)}
    for name in ("r_split", "weighted_r_split", "weighted_cc_data", "weighted_cc_anom_data"):
        value = getattr(stats, name, None)
        out[name] = plain(value) if value is not None else None
    out["anom"] = None
    if anom is not None:
        out["anom"] = {"bins": [row(b) for b in anom.bins], "overall": row(anom.overall)}
        for name in ("r_split", "weighted_r_split", "weighted_cc_data"):
            value = getattr(anom, name, None)
            out["anom"][name] = plain(value) if value is not None else None
    if stats.merged_half_datasets is not None:
        h = stats.merged_half_datasets
        out["nhalf_total"] = int(sum(h.multiplicity1.data()) + sum(h.multiplicity2.data()))
    return out


def seed_trials(rec, n_seeds):
    """Recompute the split-dependent statistics with reseeded half-dataset splits."""
    import cctbx.miller
    import dials.algorithms.scaling.scaling_library as L
    from dials.algorithms.scaling.scaling_library import merging_stats_from_scaled_array
    from dials.util.resolution_analysis import resolution_cc_half

    array = rec.scaled_array
    args, kwargs = rec.stats_args
    originals = (cctbx.miller.split_unmerged, L.split_unmerged)

    def forced(original, seed):
        def split_unmerged(*a, **kw):
            kw.pop("seed", None)
            if len(a) > 4:
                a = a[:4]
            return original(*a, seed=seed, **kw)
        return split_unmerged

    trials = []
    for seed in range(n_seeds + 1):
        cctbx.miller.split_unmerged = forced(originals[0], seed)
        L.split_unmerged = forced(originals[1], seed)
        try:
            stats, anom = merging_stats_from_scaled_array(array, *args, **kwargs)
        finally:
            cctbx.miller.split_unmerged, L.split_unmerged = originals
        trial = {"seed": seed, **split_key_values(stats, anom)}
        try:
            trial["suggested_d_min"] = resolution_cc_half(stats, limit=0.3).d_min
        except RuntimeError as e:
            trial["suggested_d_min"] = None
            trial["fit_error"] = str(e)
        trials.append(trial)
    return trials


def summarise_trials(trials):
    """Mean, std, min, max over seeds 1..N of each split-dependent value."""
    reseeded = trials[1:]

    def spread(values):
        values = [v for v in values if v is not None]
        if not values:
            return None
        a = np.array(values, dtype=float)
        return {"mean": a.mean(), "std": a.std(ddof=1) if len(a) > 1 else 0.0,
                "min": a.min(), "max": a.max(), "n": len(a)}

    def binned(get):
        n_bins = len(get(trials[0]))
        return [spread([get(t)[i] for t in reseeded]) for i in range(n_bins)]

    out = {
        "n_seeds": len(reseeded),
        "seed0": {k: v for k, v in trials[0].items() if k != "seed"},
        "cc_one_half": binned(lambda t: [b["cc_one_half"] for b in t["bins"]]),
        "cc_one_half_overall": spread([t["overall"]["cc_one_half"] for t in reseeded]),
        "cc_anom": binned(lambda t: [b["cc_anom"] for b in t["bins"]]),
        "cc_anom_overall": spread([t["overall"]["cc_anom"] for t in reseeded]),
        "suggested_d_min": spread([t["suggested_d_min"] for t in reseeded]),
        "n_fit_failed": sum(t["suggested_d_min"] is None for t in reseeded),
    }
    if trials[0].get("r_split"):
        out["r_split"] = binned(lambda t: t["r_split"]["value_binned"])
        out["r_split_overall"] = spread([t["r_split"]["value"] for t in reseeded])
        out["weighted_cc_half"] = binned(lambda t: t["weighted_cc_data"]["value_binned"])
        out["weighted_cc_half_overall"] = spread([t["weighted_cc_data"]["value"] for t in reseeded])
        out["weighted_r_split_overall"] = spread([t["weighted_r_split"]["value"] for t in reseeded])
    if trials[0]["anom"] is not None:
        out["anom_cc_one_half"] = binned(lambda t: [b["cc_one_half"] for b in t["anom"]["bins"]])
        out["anom_cc_anom"] = binned(lambda t: [b["cc_anom"] for b in t["anom"]["bins"]])
    return out


def worker(args):
    """One entry point, in its own process."""
    fixture, out = args.fixture.resolve(), args.out.resolve()
    if args.entry == "xia2":
        rec = run_xia2(fixture, out)
    else:
        extra = [x for x in args.extra.split(",") if x] if args.extra else []
        rec = run_command(fixture, out, extra)
    if args.seeds:
        start = time.monotonic()
        trials = seed_trials(rec, args.seeds)
        seed0 = trials[0]
        captured = rec.data["stats_calls"][0]
        # Seed 0 replays DIALS' own split: it must reproduce the captured run.
        for i, b in enumerate(seed0["bins"]):
            assert b["cc_one_half"] == captured["stats"]["bins"][i]["cc_one_half"], i
        np.savez_compressed(out / "seeds.npz", trials=np.array(json.dumps(trials, default=_json_default)))
        save_json(out / "seeds.json", {"wall_s": time.monotonic() - start,
                                       **summarise_trials(trials)})


def capture(args):
    """Run each entry point in a subprocess, timed, then record versions."""
    fixture, out = args.fixture.resolve(), args.out.resolve()
    out.mkdir(parents=True)
    runs = [("command", "command", args.command_extra)]
    if not args.no_xia2:
        runs.append(("xia2", "xia2", ""))
    for variant in args.variant or []:
        name, _, params = variant.partition(":")
        runs.append((name, "command", params))
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for name, entry, params in runs:
        cmd = ["/usr/bin/time", "-v", "-o", str(out / f"{name}.time"), sys.executable,
               __file__, "worker", str(fixture), str(out / name), "--entry", entry,
               "--seeds", str(args.seeds if name in ("command", "xia2") else 0)]
        if params:
            cmd += ["--extra", params]
        print("+", " ".join(cmd[5:]), flush=True)
        with open(out / f"{name}.stdout", "w") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    save_json(out / "versions.json", versions())


# --- derived fixtures -----------------------------------------------------------------


def derive(args):
    """A fixture made from another's DIALS-scaled output (run-1/scaled.{expt,refl})."""
    from cctbx import sgtbx
    from dials.algorithms.scaling.scaling_library import determine_best_unit_cell
    from dials.array_family import flex
    from dxtbx.serialize import load

    src, dst = args.src.resolve() / "run-1", args.dst.resolve() / "run-1"
    dst.mkdir(parents=True)
    experiments = load.experiment_list(src / "scaled.expt", check_format=False)
    table = flex.reflection_table.from_file(src / "scaled.refl")
    note = {"source": str(src)}
    if args.space_group:
        group = sgtbx.space_group_info(args.space_group).group()
        for crystal in experiments.crystals():
            crystal.set_space_group(group)
        note["space_group"] = args.space_group
    if args.min_d:
        cell = determine_best_unit_cell(experiments)
        keep = cell.d(table["miller_index"]) >= args.min_d
        table = table.select(keep)
        note["min_d"] = args.min_d
        note["median_cell"] = list(cell.parameters())
    if args.crystals:
        ids = sorted(set(table["id"]))[: args.crystals]
        identifiers = [table.experiment_identifiers()[i] for i in ids]
        table = table.select(flex.bool([i in set(ids) for i in table["id"]]))
        table.clean_experiment_identifiers_map()
        experiments.select_on_experiment_identifiers(identifiers)
        table.reset_ids()
        note["crystals"] = args.crystals
    if args.replicate:
        experiments, table = replicate(experiments, table, args.replicate, args.noise)
        note["replicate"] = args.replicate
        note["noise"] = args.noise
    table.assert_experiment_identifiers_are_consistent(experiments)
    experiments.as_file(dst / "scaled.expt")
    table.as_file(dst / "scaled.refl")
    note["n_rows"] = len(table)
    note["n_crystals"] = len(experiments)
    save_json(args.dst.resolve() / "derived.json", note)
    print(json.dumps(note, indent=2))


def replicate(experiments, table, copies, noise):
    """`copies` copies of every crystal under new identifiers, each copy's scaled
    intensities perturbed by N(0, (noise·σ)²) (seeded) and its variances scaled by
    1 + noise², so that CC½ falls through 0.3 inside the data and the "Suggested"
    limit and cut statistics are exercised. Synthetic: for code paths only."""
    import copy

    from dials.array_family import flex
    from dxtbx import flumpy
    from dxtbx.model import ExperimentList

    rng = np.random.default_rng(20261205)
    n = len(experiments)
    out_experiments = ExperimentList()
    tables = []
    for r in range(copies):
        for expt in experiments:
            e = copy.deepcopy(expt)
            e.identifier = f"{expt.identifier}-copy{r}"
            out_experiments.append(e)
        t = table.copy()
        t["id"] = t["id"] + r * n
        t["parity_pair"] = t["parity_pair"] + flex.size_t(len(t), 1000 * r)
        value = flumpy.to_numpy(t["intensity.scale.value"]).copy()
        variance = flumpy.to_numpy(t["intensity.scale.variance"]).copy()
        sigma = np.sqrt(np.maximum(variance, 0.0))
        value += rng.normal(0.0, 1.0, len(value)) * noise * sigma
        t["intensity.scale.value"] = flumpy.from_numpy(value)
        t["intensity.scale.variance"] = flumpy.from_numpy(variance * (1 + noise**2))
        for key in list(t.experiment_identifiers().keys()):
            del t.experiment_identifiers()[key]
        for i in range(n):
            t.experiment_identifiers()[i + r * n] = out_experiments[i + r * n].identifier
        tables.append(t)
    joined = tables[0]
    for t in tables[1:]:
        ids = dict(t.experiment_identifiers())
        joined.extend(t)
        for k, v in ids.items():
            joined.experiment_identifiers()[k] = v
    return out_experiments, joined


# --- repeatability ----------------------------------------------------------------------


IGNORE_JSON = {"wall_s", "peak_rss_mb"}


def strip(value):
    if isinstance(value, dict):
        return {k: strip(v) for k, v in value.items() if k not in IGNORE_JSON}
    if isinstance(value, list):
        return [strip(v) for v in value]
    return value


def compare(args):
    """Everything except FreeR_flag and timings must be identical between two captures."""
    import gemmi

    a_root, b_root = args.a.resolve(), args.b.resolve()
    checked = 0
    for a_dir in sorted(p.parent for p in a_root.rglob("checkpoints.npz")):
        rel = a_dir.relative_to(a_root)
        b_dir = b_root / rel
        with np.load(a_dir / "checkpoints.npz") as a, np.load(b_dir / "checkpoints.npz") as b:
            assert set(a.files) == set(b.files), rel
            for name in a.files:
                np.testing.assert_array_equal(a[name], b[name], err_msg=f"{rel}:{name}")
                checked += 1
        for name in ("checkpoints.json", "seeds.json"):
            if (a_dir / name).exists():
                left = strip(json.loads((a_dir / name).read_text()))
                right = strip(json.loads((b_dir / name).read_text()))
                assert left == right, f"{rel}/{name}"
                checked += 1
        if (a_dir / "seeds.npz").exists():
            with np.load(a_dir / "seeds.npz") as a, np.load(b_dir / "seeds.npz") as b:
                assert str(a["trials"]) == str(b["trials"]), f"{rel}/seeds.npz"
        for mtz_path in sorted(a_dir.glob("*.mtz")) + sorted(a_dir.glob("work/*.mtz")):
            mrel = mtz_path.relative_to(a_dir)
            ma, mb = gemmi.read_mtz_file(str(mtz_path)), gemmi.read_mtz_file(str(b_dir / mrel))
            labels = ma.column_labels()
            assert labels == mb.column_labels(), mrel
            assert ma.spacegroup.xhm() == mb.spacegroup.xhm()
            assert ma.cell.parameters == mb.cell.parameters
            keep = [i for i, label in enumerate(labels) if label != "FreeR_flag"]
            np.testing.assert_array_equal(
                np.array(ma.array)[:, keep], np.array(mb.array)[:, keep], err_msg=str(mrel)
            )
            checked += 1
        for json_path in sorted(a_dir.glob("*.json")) + sorted(a_dir.glob("work/*.json")):
            jrel = json_path.relative_to(a_dir)
            if jrel.name in ("checkpoints.json", "seeds.json", "args.json"):
                continue
            left = json.loads(json_path.read_text())
            right = json.loads((b_dir / jrel).read_text())
            assert left == right, f"{rel}/{jrel}"
            checked += 1
    print(f"{a_root.parent.name}: {a_root.name} vs {b_root.name}: {checked} checks identical (FreeR_flag excluded)")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    d = commands.add_parser("derive")
    d.add_argument("src", type=Path)
    d.add_argument("dst", type=Path)
    d.add_argument("--space-group")
    d.add_argument("--min-d", type=float)
    d.add_argument("--crystals", type=int)
    d.add_argument("--replicate", type=int, help="copies of each crystal (synthetic)")
    d.add_argument("--noise", type=float, default=3.0, help="extra noise per copy, in σ")
    c = commands.add_parser("capture")
    c.add_argument("fixture", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--seeds", type=int, default=50)
    c.add_argument("--command-extra", default="",
                   help="param=value,... added to the main dials.merge command run")
    c.add_argument("--no-xia2", action="store_true",
                   help="skip the xia2 entry point (it always builds the JSON report)")
    c.add_argument("--variant", action="append",
                   help="NAME:param=value,... an extra dials.merge command run")
    w = commands.add_parser("worker")
    w.add_argument("fixture", type=Path)
    w.add_argument("out", type=Path)
    w.add_argument("--entry", choices=("command", "xia2"), required=True)
    w.add_argument("--seeds", type=int, default=0)
    w.add_argument("--extra", default="")
    k = commands.add_parser("compare")
    k.add_argument("a", type=Path)
    k.add_argument("b", type=Path)
    args = parser.parse_args()
    {"derive": derive, "capture": capture, "worker": worker, "compare": compare}[
        args.command
    ](args)


if __name__ == "__main__":
    main()
