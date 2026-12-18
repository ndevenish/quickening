"""DIALS model/solver adapter shared by indexing and refinement."""

import ctypes
import sys


def install_equations(path):
    """Replace the dense block accumulation only, retaining sparse engines."""
    import numpy as np
    from dials.algorithms.refinement import engine
    from dials.array_family import flex

    kernel = ctypes.CDLL(path).quicken_equations_v1
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    kernel.argtypes = [ctypes.c_size_t] * 2 + [array] * 5
    kernel.restype = None

    class DenseLevMar(engine.LevenbergMarquardtIterations):
        def add_equations(self, residuals, jacobian, weights, *args, **kwargs):
            if (
                args
                or kwargs
                or not isinstance(jacobian, flex.double)
                or len(weights) != len(residuals)
            ):
                return super().add_equations(
                    residuals, jacobian, weights, *args, **kwargs
                )
            matrix = self.normal_matrix_packed_u()
            rhs = self.step_equations().right_hand_side()
            n, p = len(residuals), len(rhs)
            if (
                jacobian.all() != (n, p)
                or len(matrix) != p * (p + 1) // 2
                or n * p > 8_000_000
            ):
                # flex exports copies. Bound extra workspace for long scans.
                return super().add_equations(residuals, jacobian, weights)
            self.add_residuals(residuals, weights)
            a, b = matrix.as_numpy_array().copy(), rhs.as_numpy_array().copy()
            if not getattr(self, "_native_reported", False):
                print(
                    f"native dense equations: {n} rows x {p} free parameters",
                    flush=True,
                )
                self._native_reported = True
            kernel(
                n,
                p,
                jacobian.as_numpy_array(),
                residuals.as_numpy_array(),
                weights.as_numpy_array(),
                a,
                b,
            )
            matrix.set_selected(flex.size_t_range(len(matrix)), flex.double(a))
            rhs.set_selected(flex.size_t_range(len(rhs)), flex.double(b))

    engine.LevenbergMarquardtIterations = DenseLevMar


if __name__ == "__main__":
    try:
        from dials.command_line import refine
    except ImportError as exc:
        sys.exit(f"Activate a DIALS Python environment for refinement ({exc})")
    if sys.argv[1]:
        install_equations(sys.argv[1])
    refine.run(args=["scan_varying=False", *sys.argv[2:]])
