"""Complete Voigt on the current literal finite support, from prepared features."""
from __future__ import annotations

from dataclasses import dataclass
import os
import platform
import time
import numpy as np
import scipy
from scipy.special import voigt_profile
from threadpoolctl import threadpool_limits, threadpool_info

from ._vendor.opencl.grid_utils import canonical_wavenumber_grid
from .resources import array_identity, source_identity
from . import gpu_runtime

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
    """Prepared arrays to completed host optical depth with explicit phase timing.

    GPU context/program state is process-local and reusable; scientific buffers,
    block candidates and grids are rebuilt on every call. ``t_compute_s`` sums
    directly measured phases in this call, excluding startup, source/hash audit,
    lock waiting and owned CPU-pool teardown. ``compute_wall_s`` retains the
    inclusive public-call meaning. The first scientific GPU call per backend
    and runtime must be excluded from benchmarks, followed by explicit warmups.
    """
    started = time.perf_counter()
    input_started = time.perf_counter()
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
    kwargs = dict(wing_mode=wing_mode, wing_halfwidth_mult=wing_halfwidth_mult, wing_abs_cm=wing_abs_cm)
    phases = dict(input_validation_grid_support=time.perf_counter() - input_started,
                  runtime_control=0., prepared_to_host=0., output_validation=0.)
    audit_started = time.perf_counter()
    sources = source_identity()
    info = dict(requested_backend={"atomic": "gpu-atomic", "block": "gpu-block"}.get(mode, mode),
                backend_argument=requested, workers_requested=int(workers), source_identity=sources,
                features=array_identity(values), grid=array_identity(grid), line_halfwidths=array_identity(widths),
                grid_request=dict(start=float(start), end_exclusive=float(end), step=float(step)),
                grid_contract="affine-f64-half-open-v2", support="center-radius < grid <= center+radius",
                wing=kwargs, certified=False, ML=False, shortcut=False, finite_math_only=False,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                scope="Prepared integrated-optical-depth Voigt only; no PAR, TIPS, isotope, physical-source or instrument preparation")
    fingerprint = tuple(sorted((name, item["sha256"]) for name, item in sources["installed"].items()))
    audit_s = time.perf_counter() - audit_started
    info.update(t_startup_s=0., startup_in_this_call=False, startup_complete=True,
                startup_contract="no_startup_required", first_call=False, lock_wait_wall_s=0.,
                teardown_wall_s=0., benchmark_eligible=True)
    if values.shape[0] == 0:
        compute_started = time.perf_counter()
        output = np.zeros_like(grid)
        phases["prepared_to_host"] = time.perf_counter() - compute_started
        info.update(actual_backend="none", execution="empty_input", workers_used=0, benchmark_eligible=False)
    elif mode == "cpu":
        from .parallel import available_cpu_count, PreparedCPUPool
        if workers == 1 and cpu_pool is None:
            compute_started = time.perf_counter()
            with threadpool_limits(limits=1):
                output = cpu_spectrum_on_grid(values, grid, **kwargs)
            phases["prepared_to_host"] = time.perf_counter() - compute_started
            audit_started = time.perf_counter()
            with threadpool_limits(limits=1):
                libraries = threadpool_info()
            info.update(actual_backend="scipy_voigt_neumaier_serial", execution="computed",
                        workers_started=0, workers_used=1, worker_pids=[], parent_pid=os.getpid(),
                        execution_pids=[os.getpid()], inner_threads=1, thread_libraries=libraries,
                        available_logical_cpus=available_cpu_count(), system_logical_cpus=os.cpu_count(),
                        pool_startup_wall_s=0., reused_pool=False)
            audit_s += time.perf_counter() - audit_started
        else:
            owned = cpu_pool is None
            pool = cpu_pool
            if owned:
                startup_started = time.perf_counter()
                pool = PreparedCPUPool(int(workers))
                info["t_startup_s"] = time.perf_counter() - startup_started
                info["startup_in_this_call"] = True
            try:
                compute_started = time.perf_counter()
                output, execution = pool.compute(values, grid, return_metadata=True, **kwargs)
                phases["prepared_to_host"] = time.perf_counter() - compute_started
                info.update(execution)
                first = not execution["reused_pool"]
                if not owned:
                    # This is a once-only receipt for construction outside this
                    # call; it is never subtracted from either measured interval.
                    info["t_startup_s"] = execution["pool_startup_wall_s"] if first else 0.
                info.update(first_call=first, benchmark_eligible=not first,
                    startup_contract="spawned_cpu_workers_ready_v1",
                    startup_origin="owned_pool_this_call" if owned else "supplied_pool_created_before_call")
            finally:
                if owned:
                    teardown_started = time.perf_counter()
                    pool.close()
                    info["teardown_wall_s"] = time.perf_counter() - teardown_started
    else:
        if grid.size > np.iinfo(np.int32).max:
            raise ValueError("The packaged raw OpenCL API requires an int32 grid count")
        with gpu_runtime.acquire_runtime(mode, source_fingerprint=fingerprint) as lease:
            api = lease.api
            if lease.device["type"] != "GPU":
                raise RuntimeError("An explicit GPU backend requires an actual GPU device")
            compute_started = time.perf_counter()
            packed = np.empty(values.shape[0], dtype=RAW_DTYPE)
            for i, name in enumerate(FIELDS):
                packed[name] = values[:, i]
            if mode == "atomic":
                actual_grid, output, timing = api.voigtSim_raw(packed, float(start), float(step), float(end),
                    **kwargs, return_timing=True)
            else:
                actual_grid, output, timing = api.voigtSim_raw_blockdriven(packed, float(start), float(step), float(end),
                    **kwargs, profile_mode="faddeeva", block_size=256, use_metadata_cache=False,
                    use_grid_cache=False, return_timing=True)
            api.queue.finish()
            if not np.array_equal(actual_grid, grid):
                raise RuntimeError("GPU returned coordinates different from the declared actual grid")
            if output.shape != grid.shape or not np.all(np.isfinite(output)):
                raise FloatingPointError("Spectrum shape or finite-value check failed")
            phases["prepared_to_host"] = time.perf_counter() - compute_started
            phases["runtime_control"] = lease.metadata["control_wall_s"]
            audit_s += lease.metadata["module_load_wall_s"]
            info.update(actual_backend=f"opencl_transient_{mode}", execution="computed", device=lease.device,
                        build_options=lease.build_options, pyopencl=lease.module.cl.__version__,
                        api_module=lease.module.__file__, timing=timing, workers_used=1,
                        gpu_runtime=dict(lease.metadata), t_startup_s=lease.metadata["t_startup_s"],
                        startup_in_this_call=lease.metadata["startup_in_this_call"],
                        startup_contract=lease.metadata["startup_contract"],
                        startup_complete=lease.metadata["startup_complete"], first_call=lease.metadata["first_call"],
                        lock_wait_wall_s=lease.metadata["lock_wait_wall_s"],
                        benchmark_eligible=not lease.metadata["first_call"],
                        transient_scope="Scientific input/output buffers; context and program may be cached")
    validation_started = time.perf_counter()
    if output.shape != grid.shape or not np.all(np.isfinite(output)):
        raise FloatingPointError("Spectrum shape or finite-value check failed")
    phases["output_validation"] = time.perf_counter() - validation_started
    audit_started = time.perf_counter()
    output_identity = array_identity(output)
    audit_s += time.perf_counter() - audit_started
    info.update(output=output_identity, t_compute_s=sum(phases.values()), compute_phases_s=phases,
                audit_wall_s=audit_s,
                compute_phase_scope="Prepared-array validation/grid/support, runtime control, packing, candidate construction, transient allocations, transfers, evaluation, host completion and output validation; excludes startup, source/hash audit, lock waiting and owned pool teardown",
                audit_scope="Source identity file reads, input/output array identities, native GPU module import/lookup and CPU thread-library reporting",
                first_call_scope="First successful scientific call for this GPU runtime/backend or CPU pool; serial CPU has no reusable runtime",
                benchmark_eligibility_scope="Timing-boundary eligibility only; explicit protocol warmups, repetitions and numerical checks still required",
                compute_wall_s=time.perf_counter() - started,
                timing_scope="API validation, identities, grid, lazy initialization, compute and completed output; no file serialization")
    return SpectrumResult(grid=grid, values=output, metadata=info)
