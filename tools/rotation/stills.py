"""Run with the DIALS environment's python via the stills_guard cargo test."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import h5py
from dials.array_family import flex
from dxtbx.model.experiment_list import ExperimentListFactory


def digest(path):
    h = hashlib.sha256()
    if path.suffix == ".expt":
        text = path.read_text()
        obj = json.loads(text)
        for i, exp in enumerate(obj["experiment"]):
            text = text.replace(exp["identifier"], f"id-{i}")
        for entry in obj["history"]:
            timestamp, program, version = entry.split("|")
            text = text.replace(entry, Path(program).name)
        for images in obj["imageset"]:
            template = images["template"]
            text = text.replace(template, Path(template).name)
        h.update(text.encode())
    else:
        def visit(name, node):
            h.update(name.encode())
            for key, value in sorted(node.attrs.items()):
                if key == "identifiers":
                    ids = [e["identifier"] for e in json.loads(path.with_suffix(".expt").read_text())["experiment"]]
                    assert list(value) == ids and len(ids) == len(set(ids))
                    continue
                h.update(str((key, value.tolist() if hasattr(value, "tolist") else value)).encode())
            if isinstance(node, h5py.Dataset):
                h.update(str((node.shape, node.dtype)).encode())
                h.update(node[()].tobytes())
        with h5py.File(path) as f:
            f.visititems(visit)
    return h.hexdigest()


def check(name, expt, refl, params):
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        experiments = ExperimentListFactory.from_json_file(str(expt), check_format=False)
        spots = flex.reflection_table.from_file(str(refl))
        if name == "albion":
            experiments = experiments[:350]
            spots = spots.select(spots["id"] < 350)
        experiments.as_file("input.expt")
        spots.as_file("input.refl")
        subprocess.run([sys.argv[1], "index", "input.expt", "input.refl", "nproc=4", *params], check=True)
        subprocess.run([sys.argv[1], "integrate", "indexed.expt", "indexed.refl", "nproc=4"], check=True)
        result = {str(p): digest(p) for p in sorted(Path().glob("i*.*"))
                  if p.stem.startswith(("indexed", "integrated")) and p.suffix in (".expt", ".refl")}
        with h5py.File("integrated_1.refl", "r+") as f:
            f["dials/processing/group_0/intensity.sum.value"][0] += 1
        assert digest(Path("integrated_1.refl")) != result["integrated_1.refl"]
        os.chdir(root)
        return result


root = Path.cwd()
cu = Path(os.environ["DIALS_DATA"]).resolve() / "cunir_serial_processed"
al = Path(os.environ["ALBION_REF"]).resolve()
actual = {
    "cunir": check("cunir", cu / "imported_with_ref_5.expt", cu / "strong_5.refl",
                   ["unit_cell=96.4,96.4,96.4,90,90,90", "space_group=P213", "max_lattices=3"]),
    "albion": check("albion", al / "imported.expt", al / "strong.refl",
                    ["unit_cell=51.07,51.07,51.07,90,90,90", "space_group=I23"]),
}
print(json.dumps(actual, indent=2))
if len(sys.argv) == 3:
    assert actual == json.loads(Path(sys.argv[2]).read_text())
