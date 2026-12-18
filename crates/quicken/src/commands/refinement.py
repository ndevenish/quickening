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
            if not getattr(DenseLevMar, "_native_reported", False):
                print(
                    f"native dense equations: {n} rows x {p} free parameters",
                    flush=True,
                )
                DenseLevMar._native_reported = True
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


def install_fft(path):
    from dials.algorithms.indexing.basis_vector_search.fft3d import FFT3D
    from dials.array_family import flex
    import numpy as np

    kernel = ctypes.CDLL(path).quicken_fft3d_v1
    kernel.argtypes = [
        np.ctypeslib.ndpointer(
            dtype=np.float64, ndim=3, flags=("C_CONTIGUOUS", "WRITEABLE", "ALIGNED")
        ),
        ctypes.c_size_t,
    ]
    kernel.restype = None
    original = FFT3D._fft

    def transform(self, vectors, d_min):
        n = self._gridding[0]
        if n <= 1 or tuple(self._gridding) != (n, n, n):
            return original(self, vectors, d_min)
        mapped, used = self._map_centroids_to_reciprocal_space_grid(vectors, d_min)
        grid = mapped.as_numpy_array()
        del mapped
        if grid.shape != (n, n, n):
            raise ValueError("Unexpected reciprocal grid shape")
        print(f"quicken-index FFT3D: {n} cubed", flush=True)
        kernel(grid, n)
        return flex.double(grid), used

    FFT3D._fft = transform


if __name__ == "__main__":
    command, path = sys.argv[1:3]
    try:
        if command == "index":
            from dials.command_line import index as driver
        else:
            from dials.command_line import refine as driver
    except ImportError as exc:
        sys.exit(f"Activate a DIALS Python environment for {command} ({exc})")
    if path:
        install_equations(path)
        if command == "index":
            install_fft(path)
    args = sys.argv[3:]
    if command == "refine":
        args.insert(0, "scan_varying=False")
    driver.run(args=args)
