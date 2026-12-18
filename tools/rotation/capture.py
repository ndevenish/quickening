"""Run in a single-sweep fixture directory with the DIALS environment's python."""
from pathlib import Path

import numpy as np
from dials.algorithms.integration import integrator
from dials.algorithms.profile_model.modeller import GridSampler
from dials.command_line import integrate

fit = integrator.Integrator.fit_profiles
process = integrator.IntegratorExecutor.process
finalize = integrator.Integrator3D.finalize_reflections


def profiles(self):
    exp, = self.experiments
    rows = self.reflections
    rows.as_file("predictions.refl")
    model = fit(self)
    grid = model[0]
    sampler = GridSampler(exp.detector[0].get_image_size(), exp.scan.get_array_range(),
                          (3, 3, len(grid) // 9))
    arrays = {}
    for i in range(len(grid)):
        arrays[f"count_{i}"] = grid.n_reflections(i)
        try:
            arrays[f"profile_{i}"] = grid.data(i).as_numpy_array()
            arrays[f"mask_{i}"] = grid.mask(i).as_numpy_array()
        except RuntimeError:
            if grid.n_reflections(i):
                raise
    np.savez("profiles.npz", **arrays)
    lo, hi = exp.scan.get_array_range()
    width, height = exp.detector[0].get_image_size()
    refs = rows.get_flags(rows.flags.reference_spot)
    with open("assignments.tsv", "w") as f:
        for bbox, xyz, ref in zip(rows["bbox"], rows["xyzcal.px"], refs):
            if not (lo <= xyz[2] < hi and 0 <= xyz[0] < width and 0 <= xyz[1] < height):
                print(*bbox, -1, sep="\t", file=f)
                continue
            targets = sampler.nearest_n(0, xyz) if ref else ()
            print(*bbox, sampler.nearest(0, xyz), *targets, sep="\t", file=f)
    return model


def sample(self, frame, rows):
    process(self, frame, rows)
    if len(rows) and frame % 5 == 0:
        rows[:16].as_file(f"sample-{frame}.refl")


def results(*args):
    rows, experiments = finalize(*args)
    rows.as_file("unfiltered.refl")
    return rows, experiments


if __name__ == "__main__":
    integrator.Integrator.fit_profiles = profiles
    integrator.IntegratorExecutor.process = sample
    integrator.Integrator3D.finalize_reflections = staticmethod(results)
    integrate.run(["refined.expt", "refined.refl", "nproc=1"])
    assert Path("unfiltered.refl").exists()
