"""Actual spawned CPU checks, including literal support at partition edges."""
from pathlib import Path
import math
import os
import sys

import numpy as np
import pytest
from scipy.special import wofz

ROOT = Path(__file__).resolve().parents[1]

from voigt_radiance.parallel import PreparedCPUPool, cpu_spectrum_parallel
from voigt_radiance.raw import compute_prepared, cpu_spectrum_on_grid


def features():
    # Original order is deliberately unsorted; one narrow, strong line and
    # broad, weak lines exercise membership and summation across partitions.
    return np.array([[1.e8, 1002., .125, .0625],
                     [1.e-8, 1001., .25, .125],
                     [.3, 1000.5, .0625, .25],
                     [.7, 1001.75, .125, 0.],
                     [.2, 1002.75, .25, .125],
                     [0., 1001.25, .25, .125],
                     [.4, 1003.5, .125, .25]])


def pointwise_reference(lines, axis, *, wing_mode, wing_halfwidth_mult, wing_abs_cm):
    # Independent literal masks and the normalized complex-error-function
    # formula. No searchsorted, partition slicing, or production sum is used.
    output = []
    for point in axis:
        terms = []
        for area, center, gd, gl in lines:
            relative = wing_halfwidth_mult * max(gd, gl)
            radius = relative if wing_mode == "relative" else wing_abs_cm
            if wing_mode == "hybrid":
                radius = max(relative, wing_abs_cm)
            if center - radius < point <= center + radius:
                sigma = gd / math.sqrt(2. * math.log(2.))
                z = complex(point - center, gl) / (sigma * math.sqrt(2.))
                terms.append(area * wofz(z).real / (sigma * math.sqrt(2. * math.pi)))
        output.append(math.fsum(terms))
    return np.array(output)


@pytest.fixture(scope="module", params=[1, 2, 4])
def pool(request):
    with PreparedCPUPool(request.param) as workers:
        yield workers


@pytest.mark.parametrize("mode", ["relative", "absolute", "hybrid"])
def test_parallel_membership_and_order_on_nonuniform_grid(pool, mode):
    axis = np.unique(np.r_[np.arange(999.5, 1004.5, .125),
                           np.nextafter(1000., -np.inf), np.nextafter(1000., np.inf),
                           np.nextafter(1002.5, -np.inf), np.nextafter(1002.5, np.inf)])
    kwargs = dict(wing_mode=mode, wing_halfwidth_mult=2., wing_abs_cm=.5)
    actual, info = pool.compute(features(), axis, return_metadata=True, **kwargs)
    serial = cpu_spectrum_on_grid(features(), axis, **kwargs)
    reference = pointwise_reference(features(), axis, **kwargs)
    np.testing.assert_array_equal(actual, serial)
    np.testing.assert_allclose(actual, reference, rtol=8.e-15, atol=2.e-16)
    assert info["workers_used"] == pool.workers
    assert len(set(info["worker_pids"])) == pool.workers
    assert os.getpid() not in info["worker_pids"]
    assert set(info["worker_pids"]) == set(pool.worker_pids)
    assert info["multiprocessing_start_method"] == "spawn"
    assert info["inner_threads"] == 1
    assert info["available_logical_cpus"] >= 1
    for libraries in info["thread_libraries"].values():
        assert libraries
        assert all(library["num_threads"] == 1 for library in libraries)
    boundaries = info["partitions"]
    assert boundaries[0]["start"] == 0
    assert boundaries[-1]["end_exclusive"] == len(axis)
    assert all(left["end_exclusive"] == right["start"]
               for left, right in zip(boundaries, boundaries[1:]))


def test_exact_left_open_right_closed_boundaries(pool):
    line = np.array([[1., 4., .25, .125]])
    axis = np.array([3.5, np.nextafter(3.5, np.inf), 4., 4.5, np.nextafter(4.5, np.inf)])
    actual = pool.compute(line, axis, wing_mode="absolute", wing_abs_cm=.5)
    assert actual[0] == 0. and actual[-1] == 0.
    assert np.all(actual[1:4] > 0.)
    np.testing.assert_array_equal(actual, cpu_spectrum_on_grid(line, axis, wing_mode="absolute", wing_abs_cm=.5))


def test_reused_pool_refreshes_features_axis_and_wings(pool):
    lines = features()
    axis = np.array([1000., 1000.125, 1001., 1001.5, 1002.25, 1003.])
    _, first_info = pool.compute(lines, axis, wing_mode="absolute", wing_abs_cm=.5, return_metadata=True)
    lines[:, 0] *= 1.75
    lines[:, 1] += .25
    lines[:, 2] *= .5
    changed_axis = np.array([999.9, 1000.15, 1000.8, 1002., 1002.25, 1003.5, 1004.])
    actual, info = cpu_spectrum_parallel(lines, changed_axis, workers=pool.workers, pool=pool,
                                        return_metadata=True, wing_mode="relative", wing_halfwidth_mult=3.)
    expected = cpu_spectrum_on_grid(lines, changed_axis, wing_mode="relative", wing_halfwidth_mult=3.)
    np.testing.assert_array_equal(actual, expected)
    assert info["reused_pool"] is True
    assert info["pool_worker_pids"] == first_info["pool_worker_pids"]
    assert info["pool_startup_wall_s"] == pool.startup_wall_s


def test_more_workers_than_points_and_empty_inputs(pool):
    output, info = pool.compute(features(), [1002.], return_metadata=True)
    assert output.shape == (1,)
    assert info["workers_used"] == 1
    for lines, axis, execution in [(np.empty((0, 4)), [1001., 1002.], "empty_input"),
                                    (features(), [], "empty_grid")]:
        output, info = pool.compute(lines, axis, return_metadata=True)
        np.testing.assert_array_equal(output, np.zeros(len(axis)))
        assert info["execution"] == execution
        assert info["workers_used"] == 0 and info["worker_pids"] == []


def test_compute_prepared_preserves_serial_api_and_accepts_pool(pool):
    kwargs = dict(start=999.5, end=1004., step=.125, backend="cpu", wing_mode="hybrid", wing_halfwidth_mult=2., wing_abs_cm=.5)
    serial = compute_prepared(features(), **kwargs)
    parallel = compute_prepared(features(), workers=pool.workers, cpu_pool=pool, **kwargs)
    np.testing.assert_array_equal(serial.grid, parallel.grid)
    np.testing.assert_array_equal(serial.values, parallel.values)
    assert serial.metadata["actual_backend"] == "scipy_voigt_neumaier_serial"
    assert serial.metadata["workers_started"] == 0
    assert serial.metadata["execution_pids"] == [os.getpid()]
    assert all(item["num_threads"] == 1 for item in serial.metadata["thread_libraries"])
    assert parallel.metadata["actual_backend"] == "scipy_voigt_neumaier_spawn"
    assert parallel.metadata["workers_used"] == pool.workers


def test_owned_pool_closes_and_reports_startup():
    result, info = cpu_spectrum_parallel(features(), [1000., 1001., 1002.], workers=2, return_metadata=True)
    np.testing.assert_array_equal(result, cpu_spectrum_on_grid(features(), [1000., 1001., 1002.]))
    assert info["pool_startup_wall_s"] > 0.
    assert info["parallel_call_wall_s"] > 0.
    assert info["reused_pool"] is False


@pytest.mark.parametrize("workers", [0, -1, True, 1.5, "2"])
def test_bad_worker_counts_are_rejected(workers):
    with pytest.raises(ValueError, match="positive integer"):
        cpu_spectrum_parallel(features(), [1000.], workers=workers)


def test_invalid_input_does_not_start_workers(monkeypatch):
    import voigt_radiance.parallel as parallel
    monkeypatch.setattr(parallel, "PreparedCPUPool", lambda *args, **kwargs: pytest.fail("unexpected spawn"))
    with pytest.raises(ValueError, match="strictly increasing"):
        parallel.cpu_spectrum_parallel(features(), [1001., 1000.])
    with pytest.raises(ValueError, match="Gaussian HWHM"):
        parallel.cpu_spectrum_parallel([[1., 1000., 0., .1]], [1000.])
    with pytest.raises(ValueError, match="wing_mode"):
        parallel.cpu_spectrum_parallel(features(), [1000.], wing_mode="unknown")


def test_pool_mismatch_and_closed_pool_fail_explicitly():
    with PreparedCPUPool(1) as workers:
        with pytest.raises(ValueError, match="requested worker count"):
            cpu_spectrum_parallel(features(), [1000.], workers=2, pool=workers)
        with pytest.raises(ValueError, match="cpu_pool"):
            compute_prepared(features(), start=1000., end=1001., step=.1, backend="atomic", cpu_pool=workers)
    with pytest.raises(RuntimeError, match="closed"):
        workers.compute(features(), [1000.])


def test_dead_worker_fails_without_silent_serial_fallback():
    with PreparedCPUPool(1) as workers:
        process = workers._processes[0]
        process.terminate()
        process.join(timeout=10.)
        assert not process.is_alive()
        with pytest.raises(RuntimeError, match="no longer alive"):
            workers.compute(features(), [1000.])
