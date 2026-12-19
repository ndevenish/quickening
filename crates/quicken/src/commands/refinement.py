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


def install_rotation_candidates(path):
    """Fit DIALS-selected candidate observations with the native static solver."""
    import json
    import logging
    import math

    import numpy as np
    from dials.algorithms.indexing import model_evaluation
    from dials.algorithms.refinement.target import (
        LeastSquaresPositionalResidualWithRmsdCutoff,
    )

    kernel = getattr(ctypes.CDLL(path), "quicken_rotation_candidate_v1", None)
    if kernel is None:
        return
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    kernel.argtypes = [ctypes.c_char_p, ctypes.c_size_t, array, array]
    kernel.restype = ctypes.c_bool
    original = model_evaluation.ModelEvaluation.evaluate

    def native_rmsds(refiner, exp):
        target = refiner._target
        if (
            not isinstance(target, LeastSquaresPositionalResidualWithRmsdCutoff)
            or refiner._refinery._constr_manager is not None
            or target._restraints_parameterisation is not None
        ):
            return
        matches = refiner.get_matches()
        if not len(matches):
            return
        rows = np.empty((len(matches), 10))
        rows[:, :3] = np.asarray(list(matches["miller_index"]))
        rows[:, 3:6] = matches["xyzobs.mm.value"].as_numpy_array()
        rows[:, 6:9] = matches["xyzobs.mm.weights"].as_numpy_array()
        rows[:, 9] = matches["entering"].as_numpy_array()
        panel = exp.detector[0]
        gonio = exp.goniometer

        def matrix(values):
            return [values[:3], values[3:6], values[6:9]]

        model = dict(
            a=matrix(exp.crystal.get_A()),
            hall=exp.crystal.get_space_group().type().hall_symbol(),
            origin=panel.get_origin(),
            fast=panel.get_fast_axis(),
            slow=panel.get_slow_axis(),
            pixel_size=panel.get_pixel_size(),
            image_size=panel.get_image_size(),
            beam=exp.beam.get_s0(),
            polarization_normal=exp.beam.get_polarization_normal(),
            axis=gonio.get_rotation_axis_datum(),
            fixed=matrix(gonio.get_fixed_rotation()),
            setting=matrix(gonio.get_setting_rotation()),
            free=refiner._pred_param.get_param_names(),
            cutoff=target._binsize_cutoffs,
        )
        rmsds = np.empty(3)
        if kernel(json.dumps(model).encode(), len(matches), rows, rmsds):
            result = tuple(map(float, rmsds))
            model_evaluation.logger.debug(
                "Native rotation candidate fit: %d observations, RMSDs %s",
                len(matches),
                result,
            )
            return result

    def evaluate(self, experiments, reflections):
        if len(experiments) != 1 or self._params.refinement.refinery.engine != "LevMar":
            return original(self, experiments, reflections)
        exp = experiments[0]
        if (
            len(exp.detector) != 1
            or exp.goniometer is None
            or exp.scan is None
            or exp.scan.is_still()
            or any(
                model.num_scan_points
                for model in (exp.beam, exp.goniometer, exp.crystal)
            )
        ):
            return original(self, experiments, reflections)
        settings = self._params.indexing.basis_vector_combinations
        indexed = reflections.select(reflections["id"] > -1)
        if len(indexed) < settings.n_indexed_threshold:
            return
        with model_evaluation.LoggingContext(
            "dials.algorithms.refinement", level=logging.ERROR
        ):
            try:
                refiner = (
                    model_evaluation.RefinerFactory.from_parameters_data_experiments(
                        self._params, indexed, experiments
                    )
                )
                rmsds = native_rmsds(refiner, exp)
                if rmsds is None:
                    refiner.run()
                    rmsds = refiner.rmsds()
            except (RuntimeError, ValueError):
                return
        xy = math.hypot(*rmsds[:2])
        if xy / exp.detector[0].get_pixel_size()[0] > settings.xy_rmsd_threshold:
            return
        return model_evaluation.Result(
            model_likelihood=1.0 - xy,
            # DIALS scores the fit but passes the input crystal to shell refinement.
            crystal=experiments.crystals()[0],
            rmsds=rmsds,
            n_indexed=len(indexed),
            fraction_indexed=len(indexed) / len(reflections),
            hkl_offset=(0, 0, 0),
        )

    model_evaluation.ModelEvaluation.evaluate = evaluate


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
            install_rotation_candidates(path)
    driver.run(args=sys.argv[3:])
