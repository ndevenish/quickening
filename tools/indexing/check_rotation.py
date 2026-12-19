"""Index a synthetic sweep with DIALS and native quicken and compare the results.

Run in a DIALS environment: ``dials.python check_rotation.py path/to/quicken``.
The sweep is a P1 crystal over 90° with noisy predicted centroids. The
comparison is compare_rotation.py's: matching indexed sets, Miller indices and
cells rather than identical values (docs/indexing.md §4.5).
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from dials.array_family import flex
from dxtbx.imageset import ImageSetFactory
from dxtbx.model import (
    BeamFactory,
    Crystal,
    DetectorFactory,
    Experiment,
    ExperimentList,
    GoniometerFactory,
    ScanFactory,
)

binary = Path(sys.argv[1]).resolve()
here = Path(__file__).resolve().parent
work = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp())
work.mkdir(parents=True, exist_ok=True)
os.chdir(work)
rng = np.random.default_rng(1)
beam = BeamFactory.simple(1.0)
det = DetectorFactory.simple(
    "PAD", 170, (100, 100), "+x", "-y", (0.1, 0.1), (2000, 2000), (-1, 65535)
)
gon = GoniometerFactory.single_axis()
n = 900
scan = ScanFactory.make_scan((1, n), 0.1, (0.0, 0.1), {i: 0.0 for i in range(n)})
xtal = Crystal((41, 0, 0), (0, 52, 0), (0, 0, 63), "P 1")
xtal.rotate_around_origin((1, 2, 3), 23)
seq = ImageSetFactory.make_sequence(
    "fake_####.cbf",
    list(range(1, n + 1)),
    check_format=False,
    beam=beam,
    detector=det,
    goniometer=gon,
    scan=scan,
)
exp = Experiment(
    beam=beam, detector=det, goniometer=gon, scan=scan, crystal=xtal, imageset=seq
)
r = flex.reflection_table.from_predictions(exp, dmin=2.5)
exp.crystal = None
ExperimentList([exp]).as_file("imported.expt")
t = flex.reflection_table()
t["id"] = flex.int(len(r), 0)
t["panel"] = r["panel"]
t["xyzobs.px.value"] = flex.vec3_double(
    r["xyzcal.px"].as_numpy_array() + rng.normal(0, 0.2, (len(r), 3))
)
t["xyzobs.px.variance"] = flex.vec3_double(len(r), (0.04, 0.04, 0.04))
t["flags"] = flex.size_t(len(t), t.flags.strong)
t.as_file("strong.refl")
print(len(t), "strong spots")

for name, program in [("dials", ["dials.index"]), ("quicken", [binary, "index"])]:
    start = perf_counter()
    run = subprocess.run(
        [
            *program,
            "imported.expt",
            "strong.refl",
            f"output.experiments={name}.expt",
            f"output.reflections={name}.refl",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    Path(f"{name}.log").write_text(run.stdout)
    if run.returncode:
        print(run.stdout)
        run.check_returncode()
    print(f"{name} {perf_counter() - start:.2f} s")

sys.exit(
    subprocess.run(
        [sys.executable, str(here / "compare_rotation.py"), "dials", "quicken"]
    ).returncode
)
