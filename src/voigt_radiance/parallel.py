"""Spawn-based CPU evaluation on disjoint slices of the actual output axis.

Every worker visits prepared lines in their original order and uses the same
complete SciPy Voigt and Neumaier summation as the serial implementation. The
parent sends features for each call; a reused pool never caches physical input.
Use a ``with PreparedCPUPool(workers)`` block to release worker processes.
Programs calling this module must use the usual ``if __name__ == '__main__'``
guard required by the multiprocessing spawn start method.
"""
from __future__ import annotations

import multiprocessing as mp
from multiprocessing.connection import wait
import os
import threading
import time
import traceback

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from .raw import cpu_spectrum_on_grid, line_halfwidths, validate_features, validate_grid


def _workers(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError("workers must be a positive integer")
    return int(value)


def available_cpu_count():
    """Logical CPUs available to this process where the runtime exposes them."""
    process_count = getattr(os, "process_cpu_count", lambda: None)()
    if process_count is not None:
        return int(process_count)
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return int(os.cpu_count() or 1)


def _cpu_worker(connection):
    try:
        with threadpool_limits(limits=1):
            libraries = threadpool_info()
            if any(item.get("num_threads", 1) != 1 for item in libraries):
                raise RuntimeError("A loaded numerical thread library did not accept the one-thread limit")
            connection.send(("ready", os.getpid(), libraries))
            while True:
                request = connection.recv()
                if request is None:
                    return
                features, axis, kwargs = request
                started = time.perf_counter()
                result = cpu_spectrum_on_grid(features, axis, **kwargs)
                connection.send(("result", os.getpid(), result,
                                 time.perf_counter() - started, threadpool_info()))
    except EOFError:
        return
    except BaseException as exc:
        try:
            connection.send(("error", os.getpid(), type(exc).__name__, str(exc), traceback.format_exc()))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()


class PreparedCPUPool:
    """Reusable, explicitly spawned processes with one partition per worker.

    Unlike an opportunistically scheduled task pool, each active partition has
    its own worker. ``workers_used`` therefore reports real child execution,
    and is less than ``workers`` only for empty input or fewer output points.
    Startup and feature/axis transfers are included in separately named timing
    fields. No shared writable output or reduction across workers is used.
    """

    def __init__(self, workers, *, startup_timeout=120.):
        self.workers = _workers(workers)
        if not np.isfinite(startup_timeout) or startup_timeout <= 0.:
            raise ValueError("startup_timeout must be finite and positive")
        self._connections = []
        self._processes = []
        self._closed = False
        self._owner_pid = os.getpid()
        self._lock = threading.Lock()
        self._calls = 0
        self.worker_pids = []
        self.thread_libraries = {}
        started = time.perf_counter()
        context = mp.get_context("spawn")
        try:
            for index in range(self.workers):
                parent, child = context.Pipe(duplex=True)
                process = context.Process(target=_cpu_worker, args=(child,),
                                          name=f"gaas-cpu-{index}", daemon=True)
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    child.close()
                    raise
                child.close()
                self._connections.append(parent)
                self._processes.append(process)
            deadline = started + float(startup_timeout)
            pending = set(range(self.workers))
            while pending:
                remaining = deadline - time.perf_counter()
                if remaining <= 0.:
                    raise RuntimeError("CPU worker startup timed out; use a guarded __main__ entry point")
                ready = wait([self._connections[index] for index in pending], timeout=remaining)
                if not ready:
                    raise RuntimeError("CPU worker startup timed out; use a guarded __main__ entry point")
                for index in list(pending):
                    if self._connections[index] in ready:
                        response = self._receive(index)
                        if response[0] != "ready" or response[1] != self._processes[index].pid:
                            raise RuntimeError("Unexpected CPU worker startup response")
                        self.thread_libraries[str(response[1])] = response[2]
                        pending.remove(index)
            self.worker_pids = [process.pid for process in self._processes]
            self.startup_wall_s = time.perf_counter() - started
        except BaseException:
            self.close(terminate=True)
            raise

    def _receive(self, index):
        try:
            response = self._connections[index].recv()
        except (EOFError, OSError) as exc:
            process = self._processes[index]
            raise RuntimeError(f"CPU worker {process.pid} disconnected (exit code {process.exitcode})") from exc
        if response[0] == "error":
            raise RuntimeError(f"CPU worker {response[1]} failed: {response[2]}: {response[3]}\n{response[4]}")
        return response

    def compute(self, features, grid, *, wing_mode="relative", wing_halfwidth_mult=50.,
                wing_abs_cm=50., return_metadata=False):
        """Return an array, or ``(array, metadata)`` when explicitly requested."""
        started = time.perf_counter()
        if self._closed or self._owner_pid != os.getpid():
            raise RuntimeError("CPU pool is closed or is being used from another process")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Concurrent calls to one CPU pool are not supported")
        try:
            values, axis = validate_features(features), validate_grid(grid)
            line_halfwidths(values, wing_mode, wing_halfwidth_mult, wing_abs_cm)
            kwargs = dict(wing_mode=wing_mode, wing_halfwidth_mult=wing_halfwidth_mult, wing_abs_cm=wing_abs_cm)
            active = min(self.workers, axis.size) if len(values) else 0
            boundaries = [axis.size * index // active for index in range(active + 1)] if active else []
            partitions = [(boundaries[index], boundaries[index + 1]) for index in range(active)]
            result = np.zeros_like(axis)
            worker_times, libraries, used_pids = {}, {}, []
            try:
                for index, (begin, end) in enumerate(partitions):
                    if not self._processes[index].is_alive():
                        raise RuntimeError(f"CPU worker {self._processes[index].pid} is no longer alive")
                    self._connections[index].send((values, axis[begin:end], kwargs))
                pending = set(range(active))
                while pending:
                    ready = wait([self._connections[index] for index in pending])
                    for index in list(pending):
                        if self._connections[index] not in ready:
                            continue
                        response = self._receive(index)
                        if response[0] != "result" or response[1] != self._processes[index].pid:
                            raise RuntimeError("Unexpected CPU worker result")
                        _, pid, partial, duration, thread_libraries = response
                        begin, end = partitions[index]
                        if partial.shape != (end - begin,) or not np.all(np.isfinite(partial)):
                            raise FloatingPointError("CPU worker returned an invalid spectrum")
                        result[begin:end] = partial
                        worker_times[str(pid)] = duration
                        libraries[str(pid)] = thread_libraries
                        used_pids.append(pid)
                        pending.remove(index)
            except BaseException:
                self.close(terminate=True)
                raise
            metadata = dict(
                actual_backend="scipy_voigt_neumaier_spawn" if active else "none",
                execution="computed" if active else "empty_input" if not len(values) else "empty_grid",
                workers_requested=self.workers, workers_started=len(self.worker_pids),
                workers_used=len(used_pids), worker_pids=sorted(used_pids),
                pool_worker_pids=list(self.worker_pids), parent_pid=os.getpid(),
                available_logical_cpus=available_cpu_count(), system_logical_cpus=os.cpu_count(),
                partitions=[dict(start=begin, end_exclusive=end, worker_pid=self.worker_pids[index])
                            for index, (begin, end) in enumerate(partitions)],
                inner_threads=1, thread_libraries=libraries, multiprocessing_start_method="spawn",
                pool_startup_wall_s=self.startup_wall_s, reused_pool=self._calls > 0,
                worker_compute_wall_s=worker_times, parallel_call_wall_s=time.perf_counter() - started,
                parallel_timing_scope="validation, input transfer, completed worker evaluation and output transfer; pool startup excluded",
                partition_contract="disjoint actual-axis index slices; original line order and Neumaier per output point",
            )
            self._calls += 1
            return (result, metadata) if return_metadata else result
        finally:
            self._lock.release()

    def close(self, *, terminate=False):
        """Release all workers; safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        for connection, process in zip(self._connections, self._processes):
            if terminate:
                if process.is_alive():
                    process.terminate()
            else:
                try:
                    connection.send(None)
                except (BrokenPipeError, EOFError, OSError):
                    pass
            connection.close()
        for process in self._processes:
            process.join(timeout=5.)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5.)

    def __enter__(self):
        if self._closed:
            raise RuntimeError("CPU pool is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback_value):
        self.close(terminate=exc_type is not None)


def cpu_spectrum_parallel(features, grid, *, workers=2, pool=None, return_metadata=False,
                          wing_mode="relative", wing_halfwidth_mult=50., wing_abs_cm=50.):
    """Evaluate using a supplied reusable pool or a pool owned by this call.

    Even ``workers=1`` explicitly spawns one worker. Use
    ``raw.cpu_spectrum_on_grid`` for the in-process serial baseline.
    """
    count = _workers(workers)
    values, axis = validate_features(features), validate_grid(grid)
    line_halfwidths(values, wing_mode, wing_halfwidth_mult, wing_abs_cm)
    kwargs = dict(return_metadata=return_metadata, wing_mode=wing_mode,
                  wing_halfwidth_mult=wing_halfwidth_mult, wing_abs_cm=wing_abs_cm)
    if pool is not None:
        if not isinstance(pool, PreparedCPUPool) or pool.workers != count:
            raise ValueError("pool must be a PreparedCPUPool with the requested worker count")
        return pool.compute(values, axis, **kwargs)
    with PreparedCPUPool(count) as owned:
        return owned.compute(values, axis, **kwargs)
