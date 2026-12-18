"""DIALS model/solver adapter shared by indexing and refinement."""

import ctypes
import sys


def install_equations(path):
    """Accumulate bounded LevMar blocks while retaining the DIALS solver."""
    import numpy as np
    from dials.algorithms.refinement import engine
    from dials.array_family import flex

    kernel = ctypes.CDLL(path).quicken_equations_v2
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    kernel.argtypes = [ctypes.c_bool] + [ctypes.c_size_t] * 2 + [array] * 5
    kernel.restype = None

    class BlockLevMar(engine.LevenbergMarquardtIterations):
        def add_equations(self, residuals, jacobian, weights, *args, **kwargs):
            from scitbx import sparse

            if (
                args
                or kwargs
                or len(weights) != len(residuals)
                or not isinstance(jacobian, (flex.double, sparse.matrix))
            ):
                return super().add_equations(
                    residuals, jacobian, weights, *args, **kwargs
                )

            matrix = self.normal_matrix_packed_u()
            rhs = self.step_equations().right_hand_side()
            n, p = len(residuals), len(rhs)
            varying = isinstance(jacobian, sparse.matrix)
            shape = (jacobian.n_rows, jacobian.n_cols) if varying else jacobian.all()
            if (
                not n
                or not p
                or shape != (n, p)
                or len(matrix) != p * (p + 1) // 2
                or n * p > 8_000_000
                or p > 512
                or (varying and p > 128)
            ):
                return super().add_equations(residuals, jacobian, weights)
            if varying:
                # Pack short scans only. Keep the wide, very sparse problems
                # in scitbx rather than allocating a global dense Jacobian.
                j = np.empty((n, p))
                for i in range(p):
                    j[:, i] = jacobian.col(i).as_dense_vector().as_numpy_array()
                a, b = np.zeros(len(matrix)), np.zeros(p)
            else:
                j = jacobian.as_numpy_array()
                a, b = matrix.as_numpy_array().copy(), rhs.as_numpy_array().copy()
            self.add_residuals(residuals, weights)
            if not getattr(BlockLevMar, "_native_reported", False):
                print(
                    f"native normal equations: {n} rows x {p} free parameters",
                    flush=True,
                )
                BlockLevMar._native_reported = True
            kernel(
                varying,
                n,
                p,
                j,
                residuals.as_numpy_array(),
                weights.as_numpy_array(),
                a,
                b,
            )
            if varying:
                matrix += flex.double(a)
                rhs += flex.double(b)
            else:
                matrix.set_selected(flex.size_t_range(len(matrix)), flex.double(a))
                rhs.set_selected(flex.size_t_range(len(rhs)), flex.double(b))

    engine.LevenbergMarquardtIterations = BlockLevMar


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
    driver.run(args=sys.argv[3:])
