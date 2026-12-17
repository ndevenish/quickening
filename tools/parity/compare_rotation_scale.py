"""Compare scaled pairs by experiment identifier and original row, using cctbx.python."""
import sys
from pathlib import Path

import numpy as np
from dials.array_family import flex
from dxtbx.model.experiment_list import ExperimentListFactory


def load(path):
    expts = ExperimentListFactory.from_json_file(str(path / "scaled.expt"), check_format=False)
    table = flex.reflection_table.from_file(str(path / "scaled.refl"))
    models = {e.identifier: e.scaling_model.to_dict() for e in expts}
    columns = {k: table[k].as_numpy_array().copy() for k in (
        "original_index", "id", "flags", "inverse_scale_factor",
        "inverse_scale_factor_variance", "intensity.scale.value", "intensity.scale.variance"
    )}
    for i in table.experiment_identifiers().keys():
        identifier = table.experiment_identifiers()[i]
        columns["id"][table["id"].as_numpy_array() == i] = sorted(models).index(identifier)
    order = np.lexsort((columns["original_index"], columns["id"]))
    return models, {k: v[order] for k, v in columns.items()}


def compare(reference, test):
    models, a = load(reference)
    fitted, b = load(test)
    assert models.keys() == fitted.keys()
    for key in ("id", "original_index"):
        np.testing.assert_array_equal(a[key], b[key])
    passed = True
    for name, ref in models.items():
        model = fitted[name]
        expected = ref["configuration_parameters"]
        actual = model["configuration_parameters"]
        assert set(expected["corrections"]) == set(actual["corrections"])
        for component in expected["corrections"]:
            assert ref[component]["n_parameters"] == model[component]["n_parameters"]
        for key in ("Imid", "error_model_parameters"):
            print(name, key, expected.get(key), actual.get(key))
            passed &= np.allclose(expected.get(key, 0), actual.get(key, 0),
                                  rtol=0.02 if key != "Imid" else 1e-8)
    flags = flex.reflection_table.flags
    for flag in ("outlier_in_scaling", "user_excluded_in_scaling", "scaled"):
        x, y = [(t["flags"] & int(getattr(flags, flag))) != 0 for t in (a, b)]
        union = np.count_nonzero(x | y)
        score = np.count_nonzero(x & y) / union if union else 1.
        print(flag, "Jaccard", score, "reference only", np.sum(x & ~y), "test only", np.sum(y & ~x))
        if flag == "outlier_in_scaling":
            passed &= score >= 0.99
    valid = x & y & (a["inverse_scale_factor"] > 0)
    assert np.any(valid)
    for key in ("inverse_scale_factor", "inverse_scale_factor_variance",
                "intensity.scale.value", "intensity.scale.variance"):
        u, v = a[key][valid], b[key][valid]
        delta = np.abs(u-v)
        rel = np.median(delta / np.maximum(np.abs(u), 1e-30))
        corr = np.corrcoef(u, v)[0, 1] if np.std(u) else float("nan")
        print(key, "correlation", corr, "median relative", rel, "max absolute", delta.max())
        if key == "inverse_scale_factor":
            passed &= rel <= 0.01 and (corr > 0.999 or np.std(u) < 1e-8*np.mean(u))
    return passed


if __name__ == "__main__":
    sys.exit(0 if compare(*map(Path, sys.argv[1:])) else 1)
