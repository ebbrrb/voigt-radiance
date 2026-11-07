"""Canonical float64 spectral grids and literal line-window boundaries."""

from __future__ import annotations

import math

import numpy as np


GRID_CONTRACT_VERSION = "affine-f64-half-open-v2"
WINDOW_CONTRACT_VERSION = "affine-f64-searchsorted-right-v2"


def _coordinate(start: float, step: float, index):
    # Keep multiply and add separate, as in the returned NumPy grid.
    return start + np.asarray(index, dtype=np.float64) * step


def canonical_wavenumber_grid(wvnStart: float, wvnEnd: float, wvnStep: float) -> np.ndarray:
    """Return every increasing affine float64 coordinate in ``[start, end)``.

    Coordinates use two rounded operations, ``start + float64(i) * step``.
    A nonintegral span includes its final point below ``end``; a positive span
    shorter than one step contains ``start``. The end is tested against actual
    coordinates, without a tolerance or changing the requested step.
    """

    start, end, step = float(wvnStart), float(wvnEnd), float(wvnStep)
    if not np.isfinite(start) or not np.isfinite(end) or not np.isfinite(step):
        raise ValueError("Grid bounds and step must be finite.")
    if step <= 0.0:
        raise ValueError("Grid step must be positive.")
    if end <= start:
        raise ValueError("Grid end must be greater than start.")
    with np.errstate(over="ignore", invalid="ignore"):
        ratio = (np.float64(end) - start) / step
    if not np.isfinite(ratio) or ratio >= 2**53:
        raise ValueError("Grid span/step exceeds exact float64 index capacity.")
    count = max(1, int(math.ceil(ratio)))
    # ceil is an estimate: a rounded affine coordinate can lie exactly on the
    # requested end even when the division lies either side of an integer.
    if not (_coordinate(start, step, count - 1) < end <= _coordinate(start, step, count)):
        lo, hi = 0, max(2, count + 1)
        while _coordinate(start, step, hi) < end:
            hi *= 2
        while lo < hi:
            mid = (lo + hi) // 2
            if _coordinate(start, step, mid) < end:
                lo = mid + 1
            else:
                hi = mid
        count = lo
    grid = _coordinate(start, step, np.arange(count, dtype=np.float64))
    if not np.all(np.isfinite(grid)) or np.any(grid[1:] <= grid[:-1]):
        raise ValueError("Grid step must produce finite, strictly increasing float64 coordinates.")
    return grid


def _searchsorted_right_affine(boundaries, start, step, count):
    """Search the implicit grid, checking estimated indices on real coordinates."""

    values = np.asarray(boundaries, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        estimate = np.floor((values - start) / step) + 1.0
    index = np.asarray(np.clip(estimate, 0, count), dtype=np.int64)
    left_ok = (index == 0) | (_coordinate(start, step, np.maximum(index - 1, 0)) <= values)
    right_ok = (index == count) | (values < _coordinate(start, step, np.minimum(index, count - 1)))
    repair = ~(left_ok & right_ok)
    if np.any(repair):
        # No epsilon snapping: when the division estimate is wrong, binary
        # search the same rounded coordinates that the spectrum evaluates.
        target = values[repair]
        lo = np.zeros(target.shape, dtype=np.int64)
        hi = np.full(target.shape, count, dtype=np.int64)
        while np.any(lo < hi):
            mid = lo + (hi - lo) // 2
            goes_right = _coordinate(start, step, mid) <= target
            active = lo < hi
            lo = np.where(active & goes_right, mid + 1, lo)
            hi = np.where(active & ~goes_right, mid, hi)
        index[repair] = lo
    return index


def line_window_indices(
    centers: np.ndarray,
    halfwidths: np.ndarray,
    wvnStart: float,
    wvnStep: float,
    wvnCount: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return inclusive indices for ``center-radius < grid <= center+radius``.

    Each boundary is formed in float64. Results exactly follow searchsorted
    with ``side='right'`` on the affine grid; no coordinate tolerance changes
    support. Empty/outside windows use clipped insertion indices: lo is in
    [0, count], hi in [-1, count-1], and valid is ``hi >= lo``.
    """

    start, step, count = float(wvnStart), float(wvnStep), int(wvnCount)
    if not np.isfinite(start) or not np.isfinite(step):
        raise ValueError("Window grid start and step must be finite.")
    if step <= 0.0:
        raise ValueError("Window grid step must be positive.")
    if count < 1 or count >= 2**53:
        raise ValueError("Window grid count must be positive and below 2**53.")
    if not np.isfinite(_coordinate(start, step, count - 1)):
        raise ValueError("Window grid coordinates must be finite.")

    center = np.asarray(centers, dtype=np.float64)
    halfwidth = np.asarray(halfwidths, dtype=np.float64)
    if center.shape != halfwidth.shape:
        raise ValueError("centers and halfwidths must have identical shapes.")
    if not np.all(np.isfinite(center)) or not np.all(np.isfinite(halfwidth)):
        raise ValueError("Line centers and halfwidths must be finite.")
    if np.any(halfwidth < 0.0):
        raise ValueError("Line halfwidths must be non-negative.")
    with np.errstate(over="ignore"):
        lower, upper = center - halfwidth, center + halfwidth
    line_lo = _searchsorted_right_affine(lower, start, step, count)
    line_hi = _searchsorted_right_affine(upper, start, step, count) - 1
    return line_lo, line_hi, line_hi >= line_lo
