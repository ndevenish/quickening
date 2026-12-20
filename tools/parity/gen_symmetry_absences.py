"""Freeze the MX axis tests and Hall symbols with cctbx.python."""
import json
from pathlib import Path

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

# Human-readable symbols in the actual output setting, including alternatives
# that cannot be distinguished by screw-axis tests.

directory = Path("crates/quicken/src/commands/symmetry")
settings = json.loads(Path("crates/index/src/data/symmetry_settings.json").read_text())
labels = {}
for hall in sorted({row[1] for row in settings}):
    group = sgtbx.space_group_info("Hall: " + hall).group()
    labels[hall] = str(group.info())
    labels["-" + hall] = str(group.build_derived_patterson_group().info())
for info in laue_groups.values():
    for symbol, _ in info["space_groups"]:
        labels[sgtbx.space_group_info(symbol).type().hall_symbol().strip()] = symbol
mates = {sgtbx.space_group_info(s).type().hall_symbol().strip(): mate
         for info in laue_groups.values()
         for s, mate in info.get("enantiomorphic pairs", {}).items()}
with (directory / "symbols.json").open("w") as f:
    json.dump({"labels": labels, "mates": mates}, f, indent=2, sort_keys=True)
    f.write("\n")
