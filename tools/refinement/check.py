"""Run in a DIALS environment with the path to a built quicken executable."""

from pathlib import Path
import json
import subprocess
import sys
import tempfile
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

binary = Path(sys.argv[1]).resolve()
scratch = tempfile.TemporaryDirectory()
os.chdir(scratch.name)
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
    for prefix, program in [
        ("reference", ["dials." + command]),
        ("native", [binary, command]),
    ]:
        out = prefix + name
        run = subprocess.run(
            [
                *program,
                *inputs,
                *settings,
                "output.experiments=" + out + ".expt",
                "output.reflections=" + out + ".refl",
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        if run.returncode:
            print(run.stdout)
            run.check_returncode()
        if prefix == "native" and "dense equations:" not in run.stdout:
            raise AssertionError("Build quicken-index alongside quicken to test SIMD")

    if command == "index":
        assert "quicken-index FFT3D" in run.stdout

    def models(prefix):
        data = json.loads(Path(prefix + name + ".expt").read_text())
        data.pop("history", None)
        if command == "index":
            data["experiment"][0].pop("identifier")
        return data

    assert models("reference") == models("native"), name

    def table(prefix):
        base = prefix + name
        refl = flex.reflection_table.from_file(base + ".refl")
        identifier = json.loads(Path(base + ".expt").read_text())["experiment"][0][
            "identifier"
        ]
        assert refl.experiment_identifiers()[0] == identifier
        return refl

    a, b = table("reference"), table("native")
    assert set(a.keys()) == set(b.keys())
    for key in a:
        left, right = a[key], b[key]
        if command == "index" and key in ("xyzcal.mm", "xyzcal.px"):
            # DIALS leaves calculated coordinates undefined for unassigned rows.
            assigned = a["id"] >= 0
            left, right = left.select(assigned), right.select(assigned)
        np.testing.assert_array_equal(list(left), list(right), err_msg=key)
    print(name, "matches DIALS")


compare(
    "still",
    "refine",
    ["still.expt", "still.refl"],
    ["beam.fix=all", "detector.fix=all"],
)
compare("static", "refine", ["indexed.expt", "indexed.refl"], ["scan_varying=False"])

exp.crystal = None
ExperimentList([exp]).as_file("imported.expt")
t = flex.reflection_table()
for key in ["id", "panel", "xyzobs.px.value", "xyzobs.px.variance"]:
    t[key] = r[key]
t["flags"] = flex.size_t(len(t), t.flags.strong)
t.experiment_identifiers()[0] = "sweep"
t.as_file("strong.refl")
compare("rotation", "index", ["imported.expt", "strong.refl"], [])
