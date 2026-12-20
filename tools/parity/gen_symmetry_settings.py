"""Generate reduced-cell settings with cctbx.python, independent of test data."""
import json
import random
from cctbx import crystal, uctbx
from cctbx.sgtbx.lattice_symmetry import metric_subgroups


def matrix(op):
    return tuple(round(x) for x in op.c_inv().r().transpose().as_double())


def settings():
    rng = random.Random(230)
    seen = set()
    for symbol in ("P 2", "C 2", "P 2 2 2", "C 2 2 2", "I 2 2 2", "F 2 2 2",
                   "P 4 2 2", "I 4 2 2", "P 6 2 2", "R 3 2:H", "P 4 3 2",
                   "I 4 3 2", "F 4 3 2"):
        for _ in range(100):
            cell = uctbx.unit_cell([rng.uniform(50, 180) for _ in range(3)]
                                   + [90, rng.uniform(90, 130), 90])
            s = crystal.symmetry(unit_cell=cell, space_group_symbol=symbol,
                                 assert_is_compatible_unit_cell=False)
            p = s.minimum_cell().unit_cell().parameters()
            p = [x * rng.uniform(.999, 1.001) for x in p]
            g = metric_subgroups(crystal.symmetry(p, "P1"), 1, bravais_types_only=False)
            for d in g.result_groups:
                group = d["subsym"].space_group().build_derived_acentric_group()
                ops = tuple(sorted(tuple(round(x) for x in op.r().transpose().as_double())
                                   for op in group))
                best = d["best_subsym"].space_group().build_derived_acentric_group()
                cb = matrix(d["cb_op_inp_best"] * g.cb_op_inp_minimum.inverse())
                seen.add((ops, best.info().type().hall_symbol().strip(), cb))
    return sorted(seen)


if __name__ == "__main__":
    with open("crates/index/src/data/symmetry_settings.json", "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(row, separators=(",", ":"))
                                    for row in settings()) + "\n]\n")
