"""Run in a DIALS environment with the path to a built quicken executable."""

from copy import deepcopy
from pathlib import Path
import json
import subprocess
import sys
import tempfile
from time import perf_counter
import os
from dxtbx.model import (
    BeamFactory,
    DetectorFactory,
    GoniometerFactory,
    ScanFactory,
    Crystal,
    Experiment,
    ExperimentList,
)
from dxtbx.imageset import ImageSetFactory
from dials.array_family import flex
import numpy as np

from compare_hdrmx import PREDICTION_COLUMNS, same_model

binary = Path(sys.argv[1]).resolve()
scratch = tempfile.TemporaryDirectory()
os.chdir(sys.argv[2] if len(sys.argv) > 2 else scratch.name)
rng = np.random.default_rng(1)
beam = BeamFactory.simple(1.0)
det = DetectorFactory.simple(
    "PAD", 170, (100, 100), "+x", "-y", (0.1, 0.1), (2000, 2000), (-1, 65535)
)
gon = GoniometerFactory.single_axis()
scan = ScanFactory.make_scan((1, 300), 0.1, (0.0, 0.1), {i: 0.0 for i in range(300)})
xtal = Crystal((41, 0, 0), (0, 52, 0), (0, 0, 63), "P 1")
xtal.rotate_around_origin((1, 2, 3), 23)
seq = ImageSetFactory.make_sequence(
    "fake_####.cbf",
    list(range(1, 301)),
    check_format=False,
    beam=beam,
    detector=det,
    goniometer=gon,
    scan=scan,
)
exp = Experiment(
    beam=beam,
    detector=det,
    goniometer=gon,
    scan=scan,
    crystal=xtal,
    imageset=seq,
    identifier="sweep",
)
exps = ExperimentList([exp])
r = flex.reflection_table.from_predictions(exp, dmin=2.5)

r["id"] = flex.int(len(r), 0)
r.experiment_identifiers()[0] = "sweep"
r["flags"] = flex.size_t(len(r), r.flags.strong | r.flags.indexed)
r["xyzobs.px.value"] = flex.vec3_double(
    r["xyzcal.px"].as_numpy_array() + rng.normal(0, 0.1, (len(r), 3))
)
r["xyzobs.px.variance"] = flex.vec3_double(len(r), (0.01, 0.01, 0.01))
r.centroid_px_to_mm(exps)
r.as_file("indexed.refl")
xtal.rotate_around_origin((1, 0, 0), 0.02)
exps.as_file("indexed.expt")
still = Experiment(beam=beam, detector=det, crystal=xtal, identifier="still")
stills = ExperimentList([still])
stills.as_file("still.expt")
s = r.select(r["xyzobs.px.value"].parts()[2] < 2)
s.experiment_identifiers()[0] = "still"
for key in ["xyzobs.px.value", "xyzobs.mm.value"]:
    x, y, z = s[key].parts()
    s[key] = flex.vec3_double(x, y, flex.double(len(s), 0.0))
s.as_file("still.refl")


def compare(name, command, inputs, settings):
    # Every case runs natively, so quicken must not need Python. Refinement
    # matches DIALS to solver roundoff; indexing is compared statistically.
    static = command == "refine"
    for prefix, program in [
        ("reference", ["dials." + command]),
        ("native", [binary, command]),
    ]:
        out = prefix + name
        timer = []
        if sys.platform.startswith("linux") and Path("/usr/bin/time").exists():
            timer = ["/usr/bin/time", "-f", "%M", "-o", out + ".rss"]
        start = perf_counter()
        run = subprocess.run(
            [
                *timer,
                *program,
                *inputs,
                *settings,
                "output.experiments=" + out + ".expt",
                "output.reflections=" + out + ".refl",
            ],
            env={**os.environ, "PATH": "/nonexistent"} if prefix == "native" else None,
            stdout=subprocess.PIPE,
            text=True,
        )
        if run.returncode:
            print(run.stdout)
            run.check_returncode()
        rss = f" {Path(out + '.rss').read_text().strip()} KiB peak RSS" if timer else ""
        print(f"{name} {prefix} {perf_counter() - start:.2f} s{rss}", flush=True)

    if command == "index":
        here = Path(__file__).resolve().parents[1] / "indexing" / "compare_rotation.py"
        subprocess.run(
            [sys.executable, str(here), "reference" + name, "native" + name], check=True
        )
        print(name, "matches DIALS")
        return

    def models(prefix):
        data = json.loads(Path(prefix + name + ".expt").read_text())
        data.pop("history", None)
        if static:
            for imageset in data.get("imageset", []):
                if "template" in imageset:
                    imageset["template"] = str(Path(imageset["template"]))
        if command == "index":
            data["experiment"][0].pop("identifier")
        if name == "varying":
            # DIALS skips the covariance offset of a scan-varying orientation
            # (calculate_model_state_uncertainties), so its static cell takes
            # the orientation samples' block. quicken keeps the correct value.
            for crystal in data["crystal"]:
                crystal.pop("B_covariance", None)
        return data

    assert same_model(models("reference"), models("native"), static), name

    def table(prefix):
        base = prefix + name
        refl = flex.reflection_table.from_file(base + ".refl")
        experiments = json.loads(Path(base + ".expt").read_text())["experiment"]
        for i, experiment in enumerate(experiments):
            assert refl.experiment_identifiers()[i] == experiment["identifier"]
        return refl

    a, b = table("reference"), table("native")
    assert set(a.keys()) == set(b.keys())
    for key in a:
        left, right = a[key], b[key]
        if command == "index" and key in ("xyzcal.mm", "xyzcal.px"):
            # DIALS leaves calculated coordinates undefined for unassigned rows.
            assigned = a["id"] >= 0
            left, right = left.select(assigned), right.select(assigned)
        if static and key in PREDICTION_COLUMNS:
            np.testing.assert_allclose(
                list(left), list(right), rtol=1e-8, atol=1e-9, err_msg=key
            )
        else:
            np.testing.assert_array_equal(list(left), list(right), err_msg=key)
    print(name, "matches DIALS")


compare(
    "still",
    "refine",
    ["still.expt", "still.refl"],
    ["beam.fix=all", "detector.fix=all"],
)
compare("default_still", "refine", ["still.expt", "still.refl"], [])
compare("static", "refine", ["indexed.expt", "indexed.refl"], ["scan_varying=False"])

exp.crystal = None
ExperimentList([exp]).as_file("imported.expt")
t = flex.reflection_table()
for key in ["id", "panel", "xyzobs.px.value", "xyzobs.px.variance"]:
    t[key] = r[key]
t["flags"] = flex.size_t(len(t), t.flags.strong)
t.experiment_identifiers()[0] = "sweep"
t.as_file("strong.refl")
compare("rotation", "index", ["imported.expt", "strong.refl"], ["-v", "-v"])

compare("auto", "refine", ["nativerotation.expt", "nativerotation.refl"], [])
compare(
    "varying",
    "refine",
    ["indexed.expt", "indexed.refl"],
    [
        "scan_varying=True",
        "beam.fix=all",
        "detector.fix=distance",
        "crystal.unit_cell.force_static=True",
    ],
)
for case in ["auto", "varying"]:
    model = json.loads(Path("native" + case + ".expt").read_text())
    assert len(model["crystal"][0]["A_at_scan_points"]) == 301

# Two separate crystals with shared instrument parameters exercise the sparse
# path without scan variation. Restrict the fit via PHIL and the command line.
first, second = deepcopy(still), deepcopy(still)
second.identifier = "still-2"
second.beam = first.beam
second.detector = first.detector
ExperimentList([first, second]).as_file("joint.expt")
extra = deepcopy(s)
extra["id"] = flex.int(len(extra), 1)
del extra.experiment_identifiers()[0]
extra.experiment_identifiers()[1] = second.identifier
joint = deepcopy(s)
joint.extend(extra)
joint.as_file("joint.refl")
Path("joint.phil").write_text(
    "refinement.parameterisation {\n beam.fix=all\n detector.fix=position\n crystal.fix=cell\n}\n"
)
compare(
    "joint",
    "refine",
    ["joint.expt", "joint.refl"],
    ["joint.phil", "output.include_unused_reflections=False"],
)
