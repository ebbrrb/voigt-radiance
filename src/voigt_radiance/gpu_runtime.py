"""Process-local OpenCL context/program cache; no persistent scientific buffers.

Importing this module does not import OpenCL. GPU operations are serialised by
one explicit lock, including cache clearing. The first use of each backend is
still a first scientific call even when another backend created the runtime.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import importlib
import os
from pathlib import Path
import re
import threading
import time

import numpy as np

STARTUP_CONTRACT = "context_program_and_first_allocation_probe_v1"
_ENVIRONMENT = ("GAAS_OCL_DEVICE", "GAAS_OCL_DEVICE_TYPE", "GAAS_OCL_FINITE_MATH_ONLY",
                "GAAS_OCL_EXTRA_BUILD_OPTIONS", "PYOPENCL_BUILD_OPTIONS")


def _process_id():
    return os.getpid()


_owner_pid = _process_id()
_lock = threading.RLock()
_cache = {}
_sequence = 0


def _after_fork():
    global _owner_pid, _lock, _cache, _sequence
    _owner_pid, _lock, _cache, _sequence = _process_id(), threading.RLock(), {}, 0


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _check_process():
    if _owner_pid != _process_id():
        _after_fork()


def clear_cache():
    """Wait for active calls, then discard all context/program references.

    No OpenCL import or initialisation occurs. Future calls create a new runtime;
    allocation and first-call status are reset. Returns the discarded count.
    """
    _check_process()
    with _lock:
        count = len(_cache)
        _cache.clear()
        return count


def _load_api_module():
    return importlib.import_module("voigt_radiance._vendor.opencl.GAASOpenCL")


def _select_device(cl):
    # Preserve the inherited platform-index selector and first-GPU behaviour.
    # The outer user runner selects the intended named GPU before this call.
    kind = os.getenv("GAAS_OCL_DEVICE_TYPE", "GPU")
    if kind != "GPU":
        raise RuntimeError("An explicit GPU backend requires an actual GPU device; GAAS_OCL_DEVICE_TYPE must be GPU")
    text = os.getenv("GAAS_OCL_DEVICE", "0")
    try:
        index = int(text)
    except ValueError as error:
        raise ValueError("GAAS_OCL_DEVICE must be a nonnegative platform index") from error
    platforms = cl.get_platforms()
    if index < 0 or index >= len(platforms):
        raise ValueError("GAAS_OCL_DEVICE is outside the available OpenCL platforms")
    devices = platforms[index].get_devices(device_type=cl.device_type.GPU)
    if not devices:
        raise RuntimeError("The selected OpenCL platform has no GPU")
    device = devices[0]
    if not device.type & cl.device_type.GPU:
        raise RuntimeError("An explicit GPU backend requires an actual GPU device")
    return index, device


def _validate_executed_build(options):
    forbidden = ("-cl-finite-math-only", "-cl-fast-relaxed-math", "-cl-unsafe-math-optimizations",
                 "-cl-mad-enable", "-cl-no-signed-zeros", "-cl-denorms-are-zero",
                 "-cl-single-precision-constant")
    definitions = re.findall(r"-D\s*GAAS_FADDEEVA_FAR_WING_SHORTCUT(?:=([^\s]+))?", options)
    if definitions != ["0"] or any(flag in options for flag in forbidden) or "-UGAAS_FADDEEVA_FAR_WING_SHORTCUT" in options:
        raise RuntimeError("The executed OpenCL build does not match strict complete-Faddeeva options")


def _allocation_probe(api, cl):
    """Force one real eight-byte allocation/first touch; never run a kernel."""
    host = np.zeros(1, dtype=np.float64)
    buffer = cl.Buffer(api.ctx, cl.mem_flags.READ_WRITE, host.nbytes)
    try:
        cl.enqueue_copy(api.queue, buffer, host, is_blocking=True)
        api.queue.finish()
    finally:
        buffer.release()
    return dict(dtype="float64", bytes=int(host.nbytes), blocking_copy=True,
                queue_finished=True, released=True, scientific_kernel_executed=False)


@dataclass
class _Entry:
    api: object
    module: object
    runtime_id: int
    created_for_backend: str
    startup_wall_s: float
    probe: dict
    completed_backends: set = field(default_factory=set)


@dataclass
class RuntimeLease:
    api: object
    module: object
    device: dict
    build_options: str
    metadata: dict


@contextmanager
def acquire_runtime(backend, *, source_fingerprint=()):
    """Lease a strictly configured runtime until completed host output exists.

    The lease and clear_cache are mutually exclusive. Failed construction,
    validation, probe or scientific calls never leave a reusable cache entry.
    """
    global _sequence
    if backend not in {"atomic", "block"}:
        raise ValueError("Runtime backend must be atomic or block")
    _check_process()
    waiting = time.perf_counter()
    _lock.acquire()
    wait_s = time.perf_counter() - waiting
    entry = key = None
    try:
        module_load_started = time.perf_counter()
        module = _load_api_module()
        module_load_s = time.perf_counter() - module_load_started
        # First import may read Python/OpenCL modules from disk. Even an
        # in-memory lookup is accounted consistently as audit, never compute.
        control_start = time.perf_counter()
        environment = tuple((name, os.getenv(name)) for name in _ENVIRONMENT)
        # Revalidate inherited strict build restrictions even on a cache hit.
        arguments = tuple(module.opencl_build_options(str(Path(module.__file__).resolve().parent)))
        platform_index, device = _select_device(module.cl)
        device_key = (int(device.int_ptr), str(device.name), str(device.vendor), str(device.driver_version))
        key = (_owner_pid, platform_index, device_key, environment, arguments, tuple(source_fingerprint))
        entry = _cache.get(key)
        hit = entry is not None
        control_s = time.perf_counter() - control_start
        startup_s = 0.
        if entry is None:
            startup_start = time.perf_counter()
            api = module.Gaas_OCL_API(oclDevice=[device])
            probe = _allocation_probe(api, module.cl)
            startup_s = time.perf_counter() - startup_start
            _sequence += 1
            entry = _Entry(api, module, _sequence, backend, startup_s, probe)
        control_start = time.perf_counter()
        actual_device = entry.api.get_active_device_info()
        if actual_device["type"] != "GPU":
            raise RuntimeError("An explicit GPU backend requires an actual GPU device")
        if int(entry.api.ctx.devices[0].int_ptr) != int(device.int_ptr):
            raise RuntimeError("Cached OpenCL context does not match the selected GPU")
        options = entry.api.prg.get_build_info(entry.api.ctx.devices[0], module.cl.program_build_info.OPTIONS)
        _validate_executed_build(options)
        first = backend not in entry.completed_backends
        _cache[key] = entry
        control_s += time.perf_counter() - control_start
        metadata = dict(runtime_id=entry.runtime_id, process_id=_owner_pid, platform_index=platform_index,
            cache_hit=hit, context_program_cached=True, scientific_buffers_cached=False,
            created_for_backend=entry.created_for_backend, first_call=first,
            startup_in_this_call=not hit, t_startup_s=startup_s,
            startup_contract=STARTUP_CONTRACT, startup_complete=True, startup_probe=dict(entry.probe),
            startup_probe_in_this_call=not hit, control_wall_s=control_s, lock_wait_wall_s=wait_s,
            module_load_wall_s=module_load_s,
            module_load_scope="Lazy native-module import or in-memory lookup; assigned to audit_wall_s, excluded from t_compute_s and t_startup_s",
            startup_scope="context, queue, program build and first eight-byte FP64 allocation/blocking upload/finish/release",
            first_call_limit="Workload-size allocations and first-kernel costs remain in first scientific call; exclude it and perform warmups",
            environment=dict(environment), build_arguments=list(arguments))
        yield RuntimeLease(entry.api, entry.module, actual_device, options, metadata)
        entry.completed_backends.add(backend)
    except BaseException:
        if key is not None:
            _cache.pop(key, None)
        if entry is not None:
            try:
                entry.api.queue.finish()
            except BaseException:
                pass
        raise
    finally:
        _lock.release()
