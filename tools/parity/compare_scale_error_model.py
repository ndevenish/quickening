"""Compare the Quickening error-model checkpoint to the DIALS capture (5b).

Usage: compare_scale_error_model.py <cap-dir> <scale_error-binary>

The capture dir holds the DIALS artifacts from `scale_pal.py capture5b`:
`error-pass-N-input.json` / `error-pass-N.json` / `error-pass-N.npz` for each
refinement pass, and `error-output-input.json` / `error-output-input.npz` for
the final output adjustment.

For each pass with status "ok", runs the Quickening `scale_error fit` example
on the captured pass input and compares the emitted checkpoint to the DIALS
capture: the a/b parameters (rtol=1e-5, atol=1e-7), the population size, bin
edges/counts/means, the initial and final bin variances, the sorted deviations
(sortedx/sortedy) and the filtered row keys/groups. Failed passes are compared
on status and the error message.

Output-side: runs the `scale_error output` example and compares the adjusted
variances (and, when present, the global weights) to the DIALS capture at
rtol=1e-5 / atol=1e-7. The echoed outlier_after flags are compared as sets and
reported (the output-side masks are not reconstructed by the Quickening
example; masks are compared exactly in packet 5a).
"""

import json
import os
import subprocess
import sys

import numpy as np

RTOL = 1e-5
ATOL = 1e-7


def close(name, actual, expected):
    """Exact element-wise or rtol/atol numeric comparison."""
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if actual.shape != expected.shape:
        return False, f"{name}: shape {actual.shape} vs {expected.shape}"
    if not np.allclose(actual, expected, rtol=RTOL, atol=ATOL):
        diff = np.abs(actual - expected)
        rel = diff / np.maximum(np.abs(expected), 1.0)
        return False, f"{name}: max rel diff {rel.max():.3e} (max abs {diff.max():.3e})"
    return True, None


class Report:
    def __init__(self):
        self.checked = 0
        self.failed = 0

    def check(self, name, ok, detail=None):
        self.checked += 1
        if ok:
            print(f"  OK  {name}")
        else:
            self.failed += 1
            print(f"  FAIL {name}: {detail}")

    def summary(self):
        print(
            f"\n{self.checked - self.failed}/{self.checked} checks pass"
            + ("" if self.failed == 0 else f" — {self.failed} FAILURES")
        )
        return self.failed


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    cap, ex = sys.argv[1], sys.argv[2]
    rep = Report()

    pass_inputs = sorted(
        f for f in os.listdir(cap) if f.endswith("-input.json") and f.startswith("error-pass-")
    )
    for input_file in pass_inputs:
        pass_idx = int(input_file.replace("error-pass-", "").replace("-input.json", ""))
        expected_path = os.path.join(cap, f"error-pass-{pass_idx}.json")
        expected = json.load(open(expected_path))
        result = subprocess.run(
            [ex, "fit", os.path.join(cap, input_file)],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            rep.check(
                f"pass {pass_idx} fit crashed",
                False,
                f"{result.stderr.strip()}",
            )
            continue
        q = json.loads(result.stdout)
        print(f"pass {pass_idx}: DIALS status={expected['status']} "
              f"a={expected.get('final_a')} b={expected.get('final_b')}")
        if expected["status"] != "ok":
            ok = q["status"] == "failed"
            rep.check(f"pass {pass_idx} status", ok, f"want failed, got {q['status']}")
            err_match = (q.get("error") == expected.get("error"))
            rep.check(
                f"pass {pass_idx} error message",
                err_match,
                f"want {expected.get('error')!r}, got {q.get('error')!r}",
            )
            continue
        rep.check(
            f"pass {pass_idx} status",
            q["status"] == "ok",
            f"want ok, got {q['status']} ({q.get('error')!r})",
        )
        if q["status"] != "ok":
            continue
        rep.check(
            f"pass {pass_idx} final_a",
            *close("final_a", np.array([q["final_a"]]), np.array([expected["final_a"]])),
        )
        rep.check(
            f"pass {pass_idx} final_b",
            *close("final_b", np.array([q["final_b"]]), np.array([expected["final_b"]])),
        )
        rep.check(
            f"pass {pass_idx} n_filtered",
            q.get("n_filtered") == expected.get("n_filtered"),
            f"want {expected.get('n_filtered')}, got {q.get('n_filtered')}",
        )
        rep.check(
            f"pass {pass_idx} bin_boundaries",
            *close("bin_boundaries", q.get("bin_boundaries") or [], expected.get("bin_boundaries") or []),
        )
        rep.check(
            f"pass {pass_idx} refl_per_bin",
            *close("refl_per_bin", q.get("refl_per_bin") or [], expected.get("refl_per_bin") or []),
        )
        rep.check(
            f"pass {pass_idx} mean_intensities",
            *close("mean_intensities", q.get("mean_intensities") or [], expected.get("mean_intensities") or []),
        )
        rep.check(
            f"pass {pass_idx} bin_variances",
            *close("bin_variances", q.get("bin_variances") or [], expected.get("bin_variances") or []),
        )
        rep.check(
            f"pass {pass_idx} initial_variances",
            *close("initial_variances", q.get("initial_variances") or [], expected.get("initial_variances") or []),
        )
        # sortedx/sortedy live in the npz, not the pass json
        npz = np.load(os.path.join(cap, f"error-pass-{pass_idx}.npz"))
        dials_sortedx = np.asarray(npz["sortedx"], dtype=np.float64)
        dials_sortedy = np.asarray(npz["sortedy"], dtype=np.float64)
        rep.check(
            f"pass {pass_idx} sortedx",
            *close("sortedx", q.get("sortedx") or [], dials_sortedx),
        )
        rep.check(
            f"pass {pass_idx} sortedy",
            *close("sortedy", q.get("sortedy") or [], dials_sortedy),
        )
        # filtered keys (pair, source_row) and internal groups
        dials_filtered_pair = np.asarray(npz["filtered_key_pair"], dtype=np.int64)
        dials_filtered_source = np.asarray(npz["filtered_key_source"], dtype=np.int64)
        dials_filtered_group = np.asarray(npz["filtered_group"], dtype=np.int64)
        q_filtered_keys = np.asarray(q.get("filtered_keys") or [], dtype=np.int64)
        q_filtered_group = np.asarray(q.get("filtered_internal_group") or [], dtype=np.int64)
        dials_keys = np.column_stack([dials_filtered_pair, dials_filtered_source])
        if q_filtered_keys.shape == dials_keys.shape:
            keys_match = np.all(q_filtered_keys == dials_keys)
            groups_match = np.all(q_filtered_group == dials_filtered_group)
        else:
            keys_match = False
            groups_match = False
        rep.check(
            f"pass {pass_idx} filtered keys",
            bool(keys_match),
            f"filtered keys differ ({int(np.all(q_filtered_keys == dials_keys, axis=1).sum()) if q_filtered_keys.shape == dials_keys.shape else 0}/{len(dials_keys)} match)",
        )
        rep.check(
            f"pass {pass_idx} filtered groups",
            bool(groups_match),
            f"filtered internal groups differ",
        )

    # ── Output phase ──────────────────────────────────────────────────────
    output_json = json.load(open(os.path.join(cap, "error-output-input.json")))
    output_npz = np.load(os.path.join(cap, "error-output-input.npz"))
    n_scalers = output_json["n_scalers"]
    scalers_in = []
    for i in range(n_scalers):
        info = output_json["scalers"][i]
        scalers_in.append({
            "identifier": info["identifier"],
            "error_model": [float(v) for v in info["error_model"]],
            "var_cov_non_zeroes": int(info["var_cov_non_zeroes"]),
            "intensity": output_npz[f"{i}_intensity"].tolist(),
            "variance_before": output_npz[f"{i}_variance_before"].tolist(),
            "isfv_before": output_npz[f"{i}_isfv_before"].tolist(),
            "g": output_npz[f"{i}_g"].tolist(),
            "outlier_before": np.asarray(output_npz[f"{i}_outlier_before"]).astype(bool).tolist(),
        })
    # global weights: use the last pass' final model (the output error model)
    last_pass = None
    for f in sorted(pass_inputs):
        pass_idx = int(f.replace("error-pass-", "").replace("-input.json", ""))
        last_pass = json.load(open(os.path.join(cap, f"error-pass-{pass_idx}.json")))
    if last_pass is not None and last_pass.get("status") == "ok":
        npz = np.load(os.path.join(cap, f"error-pass-{last_pass['pass_idx']}.npz"))
        global_in = {
            "error_model": [float(last_pass["final_a"]), float(last_pass["final_b"])],
            "intensity": npz["global_intensity"].tolist(),
            "variance": npz["global_variance"].tolist(),
        }
    else:
        global_in = None
    output_input = {"n_scalers": n_scalers, "scalers": scalers_in}
    if global_in is not None:
        output_input["global"] = global_in
    import tempfile
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False
    ) as tf:
        json.dump(output_input, tf)
        out_input_path = tf.name
    result = subprocess.run(
        [ex, "output", out_input_path], capture_output=True, text=True
    )
    os.unlink(out_input_path)
    if result.returncode != 0:
        rep.check("output mode crashed", False, result.stderr.strip())
        returncode = rep.summary()
        sys.exit(1 if returncode else 0)
    q = json.loads(result.stdout)

    n_flag_mismatch = 0
    for i in range(n_scalers):
        after = output_npz[f"{i}_variance_after"]
        q_scalers = q["scalers"]
        q_variance_after = q_scalers[i]["variance_after"]
        if len(after) != len(q_variance_after):
            rep.check(
                f"scaler {i} restricted shape",
                False,
                f"DIALS has {len(after)} rows, quicken {len(q_variance_after)}",
            )
            continue
        rep.check(
            f"scaler {i} adjusted variance",
            *close(
                "variance_after",
                np.array(q_variance_after),
                np.array(after),
            ),
        )
        # echoed flags: informational
        q_after_flags = np.array(q_scalers[i]["outlier_after"], dtype=bool)
        dials_after_flags = np.asarray(output_npz[f"{i}_outlier_after"], dtype=bool)
        n_flag_mismatch += int((q_after_flags != dials_after_flags).sum())
    total_flags = sum(int(output_npz[f"{i}_outlier_after"].size) for i in range(n_scalers))
    print(f"\n(informational: {n_flag_mismatch}/{total_flags} outlier-flag rows differ between the echo and the DIALS capture — masks are compared exactly in packet 5a)")

    # global weights
    if global_in is not None:
        npz = np.load(os.path.join(cap, f"error-pass-{last_pass['pass_idx']}.npz"))
        dials_weights = np.asarray(npz["global_weights"], dtype=np.float64)
        q_weights = np.asarray(q["global_weights"], dtype=np.float64)
        rep.check(
            "global weights",
            *close("global_weights", q_weights, dials_weights),
        )

    returncode = rep.summary()
    sys.exit(1 if returncode else 0)


if __name__ == "__main__":
    main()
