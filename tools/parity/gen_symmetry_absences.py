"""Freeze the MX axis tests and Hall symbols with cctbx.python."""
import json
from cctbx import sgtbx
from dials.algorithms.symmetry.absences.laue_groups_info import laue_groups

rules = {}
for name, info in laue_groups.items():
    group = sgtbx.space_group_info(name).group().build_derived_acentric_group()
    axes = []
    for axis in info["unique_axes"]:
        equivalent = info.get("equivalent_axes", {}).get(axis, [])
        axes.append(([a().axis_idx for a in [axis, *equivalent]], axis().axis_repeat))
    groups = [(sgtbx.space_group_info(s).type().hall_symbol().strip(),
               [None if x == "pass" else x for x in test])
              for s, test in info["space_groups"]]
    rules[group.info().type().hall_symbol().strip()] = (axes, groups)
with open("crates/quicken/src/commands/symmetry/absences.json", "w") as f:
    json.dump(rules, f, sort_keys=True)
    f.write("\n")
