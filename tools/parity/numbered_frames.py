"""Write single-frame geometry and signed raw pixel hashes with DIALS Python."""

import argparse
import hashlib
from pathlib import Path

from dxtbx.format.Registry import get_format_class_for_file
from dxtbx.model.experiment_list import ExperimentListFactory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(args.images):
        image = str(path.resolve())
        stem = args.directory / f"frame_{index:04d}"
        experiments = ExperimentListFactory.from_filenames([image])
        experiments.as_file(str(stem.with_suffix(".expt")))
        pixels = get_format_class_for_file(image)(image).get_raw_data()
        if isinstance(pixels, tuple):
            (pixels,) = pixels
        raw = pixels.as_numpy_array().astype("<i4", copy=False)
        stem.with_suffix(".sha256").write_text(hashlib.sha256(raw.tobytes()).hexdigest())


if __name__ == "__main__":
    main()
