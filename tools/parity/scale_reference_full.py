"""Rebuild the per-batch inputs of a full xia2 job that scales against a reference.

    scale_reference_full.py prepare <job> <output> [--nproc N]

xia2's targeted workflow (`DataReductionWithReference`, `reference=` set)
filters the integrated data (`filter_`), splits it into batches
(`split_integrated_data`) and scales each batch on its own against the
reference (`scale_against_reference`, which loads it with
`combined_files_for_batch`). `prepare` repeats those three steps with the
installed xia2 and writes, for each batch N (1-based, as xia2 names
`scaled_batchN`):

- `batchN/input.{expt,refl}`: the batch exactly as DIALS received it;
- `batchN/scale.phil`: the PHIL diff from DIALS' `dials.scale.scaled_batchN.log`
  (without its `output` block), which `quicken scale` takes as is;
- `batchN/dials/scaled.{expt,refl}`: links to DIALS' outputs, for
  `compare_scale_full.py batchN/dials batchN/quicken`.

`batches.json` lists each batch's crystal and row counts and whether its
identifiers equal those of DIALS' output (DIALS keeps every crystal unless one
has nothing to fit against the reference, which it then drops).
"""

import argparse
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

from dials.array_family import flex  # noqa: F401  (registers the table type)
from xia2.cli.ssx_reduce import phil_scope as reduce_phil
from xia2.Modules.SSX.data_reduction_definitions import FilePair, ReductionParams
from xia2.Modules.SSX.data_reduction_programs import (
    combined_files_for_batch,
    filter_,
    split_integrated_data,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scale_pal import save_json


def integrated_pairs(job):
    log = (job / "all/xia2.ssx_reduce.log").read_text()
    inputs = {
        kind: [
            Path(p) for p in re.findall(rf'^  {kind} = "([^"]+)"', log, re.MULTILINE)
        ]
        for kind in ("experiments", "reflections")
    }
    return [
        FilePair(e, r)
        for e, r in zip(inputs["experiments"], inputs["reflections"], strict=True)
    ]


def dials_phil(log):
    """The 'modified parameters' block of a dials.scale log, minus `output`."""
    text = log.read_text()
    start = text.index("The following parameters have been modified:\n")
    body = text[start:].split("\n", 1)[1]
    block, depth, out, skip = [], 0, [], False
    for line in body.splitlines():
        if not line.strip():
            break
        block.append(line)
    for line in block:
        stripped = line.strip()
        if depth == 0 and stripped.startswith("output {"):
            skip = True
        if not skip:
            out.append(line)
        depth += stripped.count("{") - stripped.count("}")
        if skip and depth == 0:
            skip = False
    return "\n".join(out) + "\n"


def _write_batch(task):
    index, batch, remove, threshold, directory = task
    expts, table = combined_files_for_batch(batch, remove, threshold)
    directory.mkdir(parents=True, exist_ok=True)
    expts.as_file(directory / "input.expt")
    table.as_file(directory / "input.refl")
    return index, list(expts.identifiers()), len(table)


def prepare(job, output, nproc):
    from dxtbx.model.experiment_list import ExperimentListFactory

    output.mkdir(parents=True)
    pairs = integrated_pairs(job)
    reduction = ReductionParams.from_phil(reduce_phil.extract())
    good, best_cell, space_group = filter_(output, pairs, reduction)
    batches = split_integrated_data(good, pairs, reduction)
    scale_dir = job / "all/data_reduction/scale"
    width = len(str(len(batches)))
    tasks = []
    for i, batch in enumerate(batches):
        directory = output / f"batch{i + 1:0{width}d}"
        tasks.append(
            (
                i,
                batch,
                reduction.remove_filtered_reflections,
                reduction.partiality_threshold,
                directory,
            )
        )
    with Pool(nproc) as pool:
        results = sorted(pool.map(_write_batch, tasks, chunksize=1))
    report = []
    for (i, ids, rows), (_, _, _, _, directory) in zip(results, tasks):
        name = f"scaled_batch{i + 1:0{width}d}"
        (directory / "scale.phil").write_text(
            dials_phil(scale_dir / f"dials.scale.{name}.log")
        )
        dials = directory / "dials"
        dials.mkdir(exist_ok=True)
        for ext in ("expt", "refl"):
            link = dials / f"scaled.{ext}"
            if not link.exists():
                link.symlink_to(scale_dir / f"{name}.{ext}")
        dials_ids = ExperimentListFactory.from_json_file(
            str(scale_dir / f"{name}.expt"), check_format=False
        ).identifiers()
        report.append(
            {
                "batch": directory.name,
                "crystals": len(ids),
                "rows": rows,
                "dials_crystals": len(dials_ids),
                "dials_subset": set(dials_ids) <= set(ids),
                "dials_dropped": len(set(ids) - set(dials_ids)),
            }
        )
    save_json(output / "batches.json", report)
    print(f"best cell {best_cell}, {space_group}; {len(batches)} batches")
    for r in report:
        print(json.dumps(r))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("prepare")
    make.add_argument("job", type=Path)
    make.add_argument("output", type=Path)
    make.add_argument("--nproc", type=int, default=8)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.job.resolve(), args.output.resolve(), args.nproc)


if __name__ == "__main__":
    main()
