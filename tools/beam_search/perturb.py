"""Write the beam-centre perturbation corpus (docs/quicken-beam-search-plan.md §4.2).

Run in DIALS Python:

    perturb.py OUT RUN_DIR [RUN_DIR ...]

Each RUN_DIR is an archived HDRMX ``*-base`` run; its ``work/`` holds the header
models (``imported.expt``), the strong spots and the reference ``indexed`` and
``refined`` results. For every dataset this writes ``OUT/<ID>/<case>/imported.expt``
with every detector moved in its own plane so that the beam meets it at the case's
centre, and appends the case to ``OUT/manifest.json``.

Cases, each relative to the reference (refined) centre of every sweep:

* ``control``: the reference centre;
* ``r<mm>_<deg>``: radial shifts of 0.5–32 mm in 8 directions;
* header metadata errors: fast and slow swapped, mirrored about the detector centre
  (``mirror_x``, ``mirror_y``, ``mirror_xy``), the detector midpoint, and the two unit
  mix-ups (``mm_as_px``: the centre in mm read as pixels; ``px_as_mm``: in pixels
  read as mm).
"""

import json
import math
import os
import sys

from dxtbx.model.experiment_list import ExperimentListFactory
from scitbx import matrix

SHIFTS_MM = [0.5, 1, 2, 4, 8, 16, 32]
DIRECTIONS_DEG = [0, 45, 90, 135, 180, 225, 270, 315]
VARIANTS = ["swap", "mirror_x", "mirror_y", "mirror_xy", "midpoint", "mm_as_px", "px_as_mm"]


def centre_mm(expt):
    panel = expt.detector[0]
    return panel.get_beam_centre(expt.beam.get_s0())


def move_to(expt, target_mm):
    """Move the detector origin in its plane so the beam meets it at target_mm."""
    panel = expt.detector[0]
    cx, cy = centre_mm(expt)
    dx, dy = target_mm[0] - cx, target_mm[1] - cy
    fast = matrix.col(panel.get_fast_axis())
    slow = matrix.col(panel.get_slow_axis())
    origin = matrix.col(panel.get_origin()) - dx * fast - dy * slow
    panel.set_frame(fast, slow, origin)


def variant(name, ref_mm, panel):
    w, h = panel.get_image_size_mm()
    px = panel.get_pixel_size()
    x, y = ref_mm
    return {
        "swap": (y, x),
        "mirror_x": (w - x, y),
        "mirror_y": (x, h - y),
        "mirror_xy": (w - x, h - y),
        "midpoint": (w / 2, h / 2),
        # The centre in mm taken as a pixel count, and the reverse.
        "mm_as_px": (x * px[0], y * px[1]),
        "px_as_mm": (x / px[0], y / px[1]),
    }[name]


def dataset_id(run_dir):
    name = os.path.basename(os.path.normpath(run_dir))
    return name.split("-")[-2]


def main():
    out = sys.argv[1]
    manifest_path = os.path.join(out, "manifest.json")
    manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else []
    for run_dir in sys.argv[2:]:
        work = os.path.join(run_dir, "work")
        ident = dataset_id(run_dir)
        header = ExperimentListFactory.from_json_file(
            os.path.join(work, "imported.expt"), check_format=False
        )
        refined = ExperimentListFactory.from_json_file(
            os.path.join(work, "refined.expt"), check_format=False
        )
        if len(refined) != len(header):
            raise SystemExit(f"{ident}: {len(refined)} refined, {len(header)} imported")
        ref = [centre_mm(e) for e in refined]
        cases = {"control": [tuple(r) for r in ref]}
        for s in SHIFTS_MM:
            for d in DIRECTIONS_DEG:
                a = math.radians(d)
                cases[f"r{s:g}_{d}"] = [
                    (r[0] + s * math.cos(a), r[1] + s * math.sin(a)) for r in ref
                ]
        for v in VARIANTS:
            cases[v] = [variant(v, r, e.detector[0]) for r, e in zip(ref, header)]
        manifest = [m for m in manifest if m["dataset"] != ident]
        for case, targets in cases.items():
            expts = ExperimentListFactory.from_json_file(
                os.path.join(work, "imported.expt"), check_format=False
            )
            # Several sweeps may share one detector model: move each model once.
            moved = set()
            for e, t in zip(expts, targets):
                if id(e.detector) in moved:
                    continue
                moved.add(id(e.detector))
                move_to(e, t)
            d = os.path.join(out, ident, case)
            os.makedirs(d, exist_ok=True)
            expts.as_file(os.path.join(d, "imported.expt"))
            panel = header[0].detector[0]
            manifest.append(
                {
                    "dataset": ident,
                    "case": case,
                    "kind": "control"
                    if case == "control"
                    else ("radial" if case.startswith("r") else "metadata"),
                    "shift_mm": math.dist(targets[0], ref[0]),
                    "pixel_mm": list(panel.get_pixel_size()),
                    "reference_mm": [list(r) for r in ref],
                    "header_mm": [list(centre_mm(e)) for e in header],
                    "perturbed_mm": [list(t) for t in targets],
                    "work": os.path.realpath(work),
                }
            )
        print(f"{ident}: {len(cases)} cases")
    json.dump(manifest, open(manifest_path, "w"), indent=1)


if __name__ == "__main__":
    main()
