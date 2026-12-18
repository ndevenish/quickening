"""Interim DIALS kernel backend. The Rust front end supplies ordered rays on stdin."""
import importlib.util
import logging
import os
from pathlib import Path
import resource
import sys
import tempfile

limit, reserve = map(int, sys.argv[1:3])
soft, hard = resource.getrlimit(resource.RLIMIT_AS)
if soft != resource.RLIM_INFINITY:
    limit = min(limit, soft)
resource.setrlimit(resource.RLIMIT_AS, (limit, hard))

# dxtbx records the caller in the experiment history. This module is
# embedded in the binary and executed via python -c.
__file__ = "quicken.integrate.py"
if importlib.util.find_spec("dials") is None:
    raise SystemExit("rotation integration requires an activated DIALS Python environment")

import numpy as np
from dials.array_family import flex
from dials.algorithms.profile_model.gaussian_rs.model import Model
from dials.command_line.integrate import (
    ProfileModelFactory, create_integrator, filter_reference_pixels,
    process_reference, working_phil,
)
from dxtbx.model.experiment_list import ExperimentListFactory


def require(n):
    if n > limit:
        raise SystemExit(f"rotation integration needs an estimated {n} bytes, limit {limit} bytes")


def predictions(exp, n):
    if n == -1:
        rows = flex.reflection_table.from_predictions_multi(exp, margin=1, padding=1.0)
        h, k, l = rows["miller_index"].as_vec3_double().parts()
        z = rows["xyzcal.px"].parts()[2].as_numpy_array()
        order = np.lexsort((z, rows["entering"].as_numpy_array(), l.as_numpy_array(),
                            k.as_numpy_array(), h.as_numpy_array(), np.floor(z)))
        return rows.select(flex.size_t(order.astype(np.uint64)))
    dtype = np.dtype([("h", "<i4", 3), ("enter", "<i4"), ("s1", "<f8", 3),
                      ("mm", "<f8", 3), ("px", "<f8", 3)])
    data = np.fromfile(sys.stdin.buffer, dtype=dtype, count=n)
    if len(data) != n:
        raise ValueError("truncated rotation prediction stream")
    rows = flex.reflection_table()
    rows["miller_index"] = flex.miller_index(*[flex.int(x.copy()) for x in data["h"].T])
    rows["entering"] = flex.bool(data["enter"].astype(bool))
    for key, field in (("s1", "s1"), ("xyzcal.mm", "mm"), ("xyzcal.px", "px")):
        rows[key] = flex.vec3_double(*[flex.double(x.copy()) for x in data[field].T])
    rows["panel"] = flex.size_t(n, 0)
    rows["id"] = flex.int(n, 0)
    rows["flags"] = flex.size_t(n, rows.flags.predicted)
    rows.experiment_identifiers()[0] = exp[0].identifier
    return rows


def prepare_sweep(exp, ref, n, params):
    rows = predictions(exp, n)
    count = len(rows)
    rows["imageset_id"] = flex.int(count, 0)
    if n == -1:
        ref, _ = process_reference(ref)
        ref = filter_reference_pixels(ref, exp)
        matched, ref, _ = rows.match_with_reference(ref)
        if not matched.count(True):
            raise ValueError("no indexed reference spots matched predictions")
        exp = ProfileModelFactory.create(params, exp, ref)
    else:
        sb, sm, size, estimate = np.fromfile(
            sys.stdin.buffer, dtype="<f8,<f8,<u8,<u8", count=1
        )[0]
        flags = np.fromfile(sys.stdin.buffer, dtype="<u8", count=2*int(size)).reshape(-1, 2)
        if len(flags) != size:
            raise ValueError("truncated reference flags")
        values = rows["flags"].as_numpy_array()
        values[flags[:, 0]] |= flags[:, 1]
        rows["flags"] = flex.size_t(values)
        exp[0].profile = Model(params.profile, 3.0, float(sb), float(sm))
        # The integrator initializes boxes at the beginning of the pass.
        # Rust has already checked this sweep without allocating a full
        # prediction table or its box columns.
        return rows, exp[0].profile, int(estimate)
    rows.compute_bbox(exp)
    # The sequential DIALS processor retains every box intersecting a frame.
    # Charge all three planes and allow for table copies and frame conversion.
    scan = exp[0].scan
    lo, hi = scan.get_array_range()
    x, X, y, Y, z, Z = (p.as_numpy_array().astype(np.int64) for p in rows["bbox"].parts())
    sizes = (X - x) * (Y - y) * (Z - z)
    live = np.zeros(hi - lo + 1, dtype=np.int64)
    np.add.at(live, np.clip(z, lo, hi) - lo, sizes)
    np.add.at(live, np.clip(Z, lo, hi) - lo, -sizes)
    frame = np.prod(exp[0].detector[0].get_image_size())
    boxes = int(live.cumsum().max()) * 16
    tables = count * 2048
    frames = int(frame) * 48
    estimate = reserve + boxes + tables + frames
    print(f"  {exp[0].identifier}: {count} predictions, peak estimate {estimate} bytes "
          f"(input {reserve}, live boxes {boxes}, tables {tables}, frames {frames})",
          flush=True)
    return rows, exp[0].profile, estimate


def integrate_sweep(exp, rows, offset, params):
    count = len(rows)
    rows = create_integrator(params, exp, rows).integrate()
    if len(rows) != count:
        raise ValueError("unexpected split reflections")
    rows = rows.select(rows.get_flags(rows.flags.integrated, all=False))
    if "shoebox" in rows:
        del rows["shoebox"]
    rows["partial_id"] += offset
    rows.sort("partial_id")
    return rows, count


def set_identifier(rows, index, identifier):
    rows["id"] = flex.int(len(rows), index)
    rows["imageset_id"] = flex.int(len(rows), index)
    ids = rows.experiment_identifiers()
    for key in list(ids.keys()):
        del ids[key]
    ids[index] = identifier


def run(tmp):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    expts = ExperimentListFactory.from_json_file(sys.argv[3], check_format=True)
    refs = flex.reflection_table.from_file(sys.argv[4]) if "-1" in sys.argv[5:] else None
    params = working_phil.extract()
    params.integration.mp.nproc = 1
    params.integration.integrator = "3d"
    # Preflight every sweep before touching the first frame. For multiple
    # sweeps, spill prepared tables so only one needs to be resident.
    peak = output = 0
    for i, n in enumerate(map(int, sys.argv[5:])):
        identifier = expts[i].identifier
        ref = None
        if n == -1:
            ref = refs.select(refs["id"] == i)
            if not len(ref):
                raise ValueError(f"no references for sweep {i}")
            set_identifier(ref, 0, identifier)
        prepared, expts[i].profile, estimate = prepare_sweep(expts[i:i+1], ref, n, params)
        del ref
        peak = max(peak, output + estimate)
        output += 512 * len(prepared)
        if len(expts) > 1:
            prepared.as_file(str(tmp / f"sweep-{i}.refl"))
            del prepared
    del refs
    peak = max(peak, reserve + 2 * output)
    print(f"Rotation preflight: sequential two-pass peak {peak} bytes including "
          f"accumulated output, ceiling {limit} bytes", flush=True)
    require(peak)
    print(f"Schedule fits with {limit - peak} bytes estimated headroom. Starting image reads.",
          flush=True)
    combined = flex.reflection_table()
    offset = 0
    for i, exp in enumerate(expts):
        if len(expts) > 1:
            prepared = flex.reflection_table.from_file(str(tmp / f"sweep-{i}.refl"))
        rows, count = integrate_sweep(expts[i:i+1], prepared, offset, params)
        del prepared
        offset += count
        set_identifier(rows, i, exp.identifier)
        combined.extend(rows)
        del rows
    if not len(combined):
        raise ValueError("no integrated reflections")
    table = tmp / "integrated.refl"
    models = tmp / "integrated.expt"
    combined.as_file(str(table))
    expts.as_file(str(models), history_as_integrated=True)
    os.replace(table, table.name)
    os.replace(models, models.name)


try:
    with tempfile.TemporaryDirectory(dir=".") as directory:
        run(Path(directory))
except MemoryError:
    raise SystemExit(f"rotation exceeded the address-space ceiling of {limit} bytes")
except (ValueError, RuntimeError) as error:
    raise SystemExit(f"rotation integration failed: {error}")
