"""Complete Voigt on the current literal finite support, from prepared features."""
from __future__ import annotations

from dataclasses import dataclass
import importlib
import os
import platform
import time
import numpy as np
import scipy
from scipy.special import voigt_profile
from threadpoolctl import threadpool_limits, threadpool_info

from ._vendor.opencl.grid_utils import canonical_wavenumber_grid
from .resources import array_identity, source_identity

FIELDS = ("integratedArea", "transWavenum", "gammaD", "gamma0")
RAW_DTYPE = np.dtype([(name, "<f8") for name in FIELDS])
BACKEND_CHOICES = ("cpu", "gpu-atomic", "gpu-block", "atomic", "block")


@dataclass(frozen=True)
class SpectrumResult:
    grid: np.ndarray
    values: np.ndarray
    metadata: dict


def validate_features(features):
    original = np.asarray(features)
    if original.dtype.names:
        if original.ndim != 1 or any(name not in original.dtype.names for name in FIELDS):
            raise ValueError("Structured features require one dimension and the four raw fields")
        values = np.column_stack([original[name] for name in FIELDS])
    else:
        values = original
    if values.dtype.kind not in "fiu" or values.ndim != 2 or values.shape[1] != 4:
        raise ValueError("Features must be a real numeric (n, 4) array in IA, center, Gaussian HWHM, Lorentz HWHM order")
    values = np.ascontiguousarray(values, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("All prepared feature values must be finite")
    if np.any(values[:, 0] < 0.) or np.any(values[:, 2] <= 0.) or np.any(values[:, 3] < 0.):
        raise ValueError("Areas must be nonnegative, Gaussian HWHM positive, and Lorentz HWHM nonnegative")
    return values


def validate_grid(grid):
    original = np.asarray(grid)
    if original.dtype.kind not in "fiu" or original.ndim != 1:
        raise ValueError("Grid must be a one-dimensional real numeric array")
    values = np.ascontiguousarray(original, dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values[1:] <= values[:-1]):
        raise ValueError("Grid coordinates must be finite and strictly increasing")
    return values


def line_halfwidths(features, wing_mode="relative", wing_halfwidth_mult=50., wing_abs_cm=50.):
    mode = str(wing_mode).lower()
    if mode not in {"relative", "absolute", "hybrid"}:
        raise ValueError("wing_mode must be relative, absolute, or hybrid")
    multiplier, absolute = float(wing_halfwidth_mult), float(wing_abs_cm)
    if not np.isfinite(multiplier) or multiplier <= 0. or not np.isfinite(absolute) or absolute <= 0.:
        raise ValueError("Wing multiplier and absolute halfwidth must be finite and positive")
    with np.errstate(over="ignore", invalid="ignore"):
        relative = multiplier * np.maximum(features[:, 2], features[:, 3])
    widths = (relative if mode == "relative" else np.full(features.shape[0], absolute)
              if mode == "absolute" else np.maximum(relative, absolute))
    if not np.all(np.isfinite(widths)) or np.any(widths <= 0.):
        raise ValueError("Derived finite-support halfwidths must be finite and positive")
    if features.size and (not np.all(np.isfinite(features[:, 1] - widths)) or not np.all(np.isfinite(features[:, 1] + widths))):
        raise ValueError("Line support boundaries overflow float64")
    return widths


def cpu_spectrum_on_grid(features, grid, *, wing_mode="relative", wing_halfwidth_mult=50., wing_abs_cm=50.):
    """Serial Neumaier sum in original line order, independent at each point."""
    values, axis = validate_features(features), validate_grid(grid)
    radii = line_halfwidths(values, wing_mode, wing_halfwidth_mult, wing_abs_cm)
    total, correction = np.zeros(axis.shape, dtype=np.float64), np.zeros(axis.shape, dtype=np.float64)
    with threadpool_limits(limits=1):
        for (area, center, gd, gl), radius in zip(values, radii):
            if area == 0.:
                continue
            lo, end = np.searchsorted(axis, [center - radius, center + radius], side="right")
            if end <= lo:
                continue
            contribution = area * voigt_profile(axis[lo:end] - center, gd / np.sqrt(2. * np.log(2.)), gl)
            previous = total[lo:end]
            updated = previous + contribution
            correction[lo:end] += np.where(np.abs(previous) >= np.abs(contribution),
                                          (previous - updated) + contribution,
                                          (contribution - updated) + previous)
            total[lo:end] = updated
    result = total + correction
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("Prepared CPU spectrum contains nonfinite values")
    return result


def compute_prepared(features, *, start, end, step, backend="gpu-atomic", wing_mode="relative",
                     wing_halfwidth_mult=50., wing_abs_cm=50., workers=1, cpu_pool=None):
    """Compute integrated-optical-depth prepared lines, without physical fitting.

    The default is gpu-atomic; CPU-only callers must request backend="cpu".
    The legacy atomic and block names remain aliases for the GPU backends.
    Empty input returns the requested zero spectrum without initializing OpenCL.
    Such a result records execution='empty_input' and is not a GPU execution test.
    A supplied PreparedCPUPool must have the same worker count and is not closed
    by this call. With workers=1 and no pool, CPU execution remains in-process.
    """
    started = time.perf_counter()
    values = validate_features(features)
    grid = canonical_wavenumber_grid(start, end, step)
    widths = line_halfwidths(values, wing_mode, wing_halfwidth_mult, wing_abs_cm)
    requested = str(backend).lower()
    if requested not in BACKEND_CHOICES:
        raise ValueError("backend must be cpu, gpu-atomic, or gpu-block (aliases: atomic, block)")
    mode = {"gpu-atomic": "atomic", "gpu-block": "block"}.get(requested, requested)
    if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if mode != "cpu" and workers != 1:
        raise ValueError("workers applies only to CPU execution")
    if cpu_pool is not None:
        from .parallel import PreparedCPUPool
        if mode != "cpu" or not isinstance(cpu_pool, PreparedCPUPool) or cpu_pool.workers != workers:
            raise ValueError("cpu_pool must match a CPU backend and its requested worker count")
    sources = source_identity()
    kwargs = dict(wing_mode=wing_mode, wing_halfwidth_mult=wing_halfwidth_mult, wing_abs_cm=wing_abs_cm)
    info = dict(requested_backend={"atomic": "gpu-atomic", "block": "gpu-block"}.get(mode, mode),
                backend_argument=requested, workers_requested=int(workers), source_identity=sources,
                features=array_identity(values), grid=array_identity(grid), line_halfwidths=array_identity(widths),
                grid_request=dict(start=float(start), end_exclusive=float(end), step=float(step)),
                grid_contract="affine-f64-half-open-v2", support="center-radius < grid <= center+radius",
                wing=kwargs, certified=False, ML=False, shortcut=False, finite_math_only=False,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                scope="Prepared integrated-optical-depth Voigt only; no PAR, TIPS, isotope, physical-source or instrument preparation")
    if values.shape[0] == 0:
        output = np.zeros_like(grid)
        info.update(actual_backend="none", execution="empty_input", workers_used=0)
    elif mode == "cpu":
        from .parallel import available_cpu_count
        if workers == 1 and cpu_pool is None:
            with threadpool_limits(limits=1):
                output = cpu_spectrum_on_grid(values, grid, **kwargs)
                libraries = threadpool_info()
            info.update(actual_backend="scipy_voigt_neumaier_serial", execution="computed",
                        workers_started=0, workers_used=1, worker_pids=[], parent_pid=os.getpid(),
                        execution_pids=[os.getpid()], inner_threads=1, thread_libraries=libraries,
                        available_logical_cpus=available_cpu_count(), system_logical_cpus=os.cpu_count(),
                        pool_startup_wall_s=0., reused_pool=False)
        else:
            from .parallel import cpu_spectrum_parallel
            output, execution = cpu_spectrum_parallel(values, grid, workers=int(workers),
                                                      pool=cpu_pool, return_metadata=True, **kwargs)
            info.update(execution)
    else:
        if grid.size > np.iinfo(np.int32).max:
            raise ValueError("The packaged raw OpenCL API requires an int32 grid count")
        api_module = importlib.import_module("voigt_radiance._vendor.opencl.GAASOpenCL")
        api = api_module.Gaas_OCL_API()
        device = api.get_active_device_info()
        if device["type"] != "GPU":
            raise RuntimeError("An explicit GPU backend requires an actual GPU device")
        packed = np.empty(values.shape[0], dtype=RAW_DTYPE)
        for i, name in enumerate(FIELDS):
            packed[name] = values[:, i]
        if mode == "atomic":
            actual_grid, output, timing = api.voigtSim_raw(packed, float(start), float(step), float(end), **kwargs, return_timing=True)
        elif mode == "block":
            actual_grid, output, timing = api.voigtSim_raw_blockdriven(packed, float(start), float(step), float(end),
                **kwargs, profile_mode="faddeeva", block_size=256, return_timing=True)
        api.queue.finish()
        if not np.array_equal(actual_grid, grid):
            raise RuntimeError("GPU returned coordinates different from the declared actual grid")
        options = api.prg.get_build_info(api.ctx.devices[0], api_module.cl.program_build_info.OPTIONS)
        if "-cl-finite-math-only" in options or "-DGAAS_FADDEEVA_FAR_WING_SHORTCUT=0" not in options:
            raise RuntimeError("The executed OpenCL build does not match fixed H precision options")
        info.update(actual_backend=f"opencl_transient_{mode}", execution="computed", device=device,
                    build_options=options, pyopencl=api_module.cl.__version__, api_module=api_module.__file__,
                    timing=timing, workers_used=1)
    if output.shape != grid.shape or not np.all(np.isfinite(output)):
        raise FloatingPointError("Spectrum shape or finite-value check failed")
    info.update(output=array_identity(output), compute_wall_s=time.perf_counter() - started,
                timing_scope="API validation, identities, grid, lazy initialization, compute and completed output; no file serialization")
    return SpectrumResult(grid=grid, values=output, metadata=info)
