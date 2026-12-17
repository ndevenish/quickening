"""Run under cctbx.python in a fresh directory with symmetrized inputs."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from dials.command_line import scale
from dials.algorithms.scaling.model.model import initialise_smooth_input
from dials.algorithms.scaling.model.components.smooth_scale_components import GaussianSmoother1D
from dials.algorithms.scaling.scaling_utilities import calc_crystal_frame_vectors, sph_harm_table
from dials.algorithms.scaling.scaler import ScalerBase
from dials.array_family import flex
from dxtbx.model.experiment_list import ExperimentListFactory


def fixture():
    exp = ExperimentListFactory.from_json_file("symmetrized.expt", check_format=False)[0]
    table = flex.reflection_table.from_file("symmetrized.refl")
    idx = flex.size_t(np.flatnonzero(table.get_flags(table.flags.integrated, all=False).as_numpy_array())[::10000][:8].tolist())
    rows = calc_crystal_frame_vectors(table.select(idx), exp)
    basis = sph_harm_table(rows, 4)
    samples = []
    for i, row in enumerate(idx):
        samples.append(dict(row=row, s0=rows["s0c"][i], s1=rows["s1c"][i],
                            harmonics=[basis[j, i] for j in range(24)]))
    smooth = []
    for span, interval in [(1, 1), (2, 1), (59.99, 8), (60, 8), (60.01, 8), (360, 15)]:
        n, norm, step = initialise_smooth_input((0, span), 0.1, interval)
        bins = n - (1 if n <= 3 else 2)
        gaussian = GaussianSmoother1D((0, bins), bins)
        for x in [0, 0.25, bins/2, bins-0.01]:
            _, weights, total = gaussian.value_weight(x, flex.double(n, 1))
            smooth.append(dict(span=span, n=n, norm=norm, step=step, x=x,
                               weights=[weights[j]/total for j in range(n)]))
    print(json.dumps(dict(samples=samples, smooth=smooth), indent=2))


def capture(seed):
    original = ScalerBase._perform_scaling
    rounds = itertools.count()

    def record(self, *args, **kwargs):
        prefix = f"fit-{next(rounds)}"
        for i, scaler in enumerate(self.active_scalers):
            rows = scaler.get_valid_reflections()
            rows["capture.selected"] = scaler.scaling_selection
            rows["capture.outlier"] = scaler.outliers
            rows["capture.row"] = scaler.suitable_refl_for_scaling_sel.iselection()
            rows.as_file(f"{prefix}-{i}.refl")
        for i, block in enumerate(self.Ih_table.Ih_table_blocks):
            np.savez(f"{prefix}-block-{i}.npz", **{k: np.asarray(v) for k, v in block.Ih_table.items()})
        for stage in ("before", "after"):
            if stage == "after":
                result = original(self, *args, **kwargs)
            models = [s.experiment.scaling_model.to_dict() for s in self.active_scalers]
            Path(f"{prefix}-{stage}.json").write_text(json.dumps(models))
        return result

    ScalerBase._perform_scaling = record
    flex.set_random_seed(seed)
    scale.run(["symmetrized.expt", "symmetrized.refl", "d_min=auto"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.fixture:
        fixture()
    else:
        capture(args.seed)
