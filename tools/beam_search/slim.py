"""Replace indexed.refl files by the columns score.py reads (indexed.npz).

Run in DIALS Python: slim.py DIR [DIR ...]. Each DIR holds an indexed.refl; it is
deleted once indexed.npz is written. The corpus otherwise needs ~30 GB per tool.
"""

import os
import sys

import numpy as np
from dials.array_family import flex

for d in sys.argv[1:]:
    p = os.path.join(d, "indexed.refl")
    if not os.path.exists(p):
        continue
    try:
        r = flex.reflection_table.from_file(p)
        np.savez_compressed(
            os.path.join(d, "indexed.npz"),
            id=r["id"].as_numpy_array(),
            imageset_id=r["imageset_id"].as_numpy_array(),
            xyz=r["xyzobs.px.value"].as_numpy_array(),
            hkl=np.array(list(r["miller_index"]), dtype=np.int32).reshape(-1, 3),
        )
    except Exception as e:
        print(f"{p}: {e}", file=sys.stderr)
        continue
    os.remove(p)
