"""Explicit spectral-coordinate conversion and direct CPU target-axis spectra.

Coordinate names are exactly ``cm-1`` (wavenumber), ``um`` (vacuum wavelength),
and ``Hz`` (frequency). A change of coordinates never implies interpolation.
Optical depth, transmittance and absorption coefficient are scalar fields;
only spectral densities acquire an absolute coordinate Jacobian.
"""
from __future__ import annotations

import platform
import time
import numpy as np
import scipy

from ._vendor.opencl.grid_utils import canonical_wavenumber_grid
from .radiance import LIGHT_SPEED


UNITS = ("cm-1", "um", "Hz")


def _unit(unit):
    if unit not in UNITS:
        raise ValueError("Coordinate unit must be one of 'cm-1', 'um', or 'Hz'")
    return unit


def _axis(axis):
    original = np.asarray(axis)
    if original.dtype.kind not in "fiu" or original.ndim != 1:
        raise ValueError("Coordinates must be a one-dimensional real numeric array")
    values = np.asarray(original, dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values <= 0.):
        raise ValueError("Spectral coordinates must be finite and strictly positive")
    return values


def convert_coordinates(axis, from_unit="cm-1", to_unit="cm-1"):
    """Convert positive coordinates without sorting, resampling or interpolation.

    Increasing wavenumbers become decreasing wavelengths. The output preserves
    the point order of the input; use convert_spectrum(..., sort=True) to sort
    coordinates and associated values together. Coordinates use vacuum c.
    """
    source, target = _unit(from_unit), _unit(to_unit)
    values = _axis(axis)
    if source == target:
        return values.copy()
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        if source == "cm-1":
            result = 1.e4 / values if target == "um" else values * (100. * LIGHT_SPEED)
        elif source == "um":
            result = 1.e4 / values if target == "cm-1" else (1.e6 * LIGHT_SPEED) / values
        else:
            result = values / (100. * LIGHT_SPEED) if target == "cm-1" else (1.e6 * LIGHT_SPEED) / values
    if not np.all(np.isfinite(result)) or np.any(result <= 0.):
        raise ValueError("Converted coordinates exceed the positive float64 range")
    return result


def regular_axis(start, end, step, unit="cm-1"):
    """Construct increasing affine float64 coordinates in [start, end).

    All three numbers use the selected unit. The positive step is not altered
    to land on the endpoint: end is excluded by comparing actual float64
    coordinates, including nonintegral spans. This is exactly the raw package
    grid constructor for cm-1. A regular um grid is generally irregular in
    cm-1, so direct evaluation on it uses compute_on_axis (CPU).
    """
    _unit(unit)
    for value in (start, end, step):
        original = np.asarray(value)
        if original.dtype.kind not in "fiu" or original.ndim != 0:
            raise ValueError("Grid bounds and step must be real numeric scalars")
    axis = canonical_wavenumber_grid(start, end, step)
    return _axis(axis)


def density_jacobian(axis, from_unit="cm-1", to_unit="cm-1"):
    """Return |d(source coordinate)/d(target coordinate)| at source axis.

    Multiplying a density per source unit by this factor gives the density
    per target unit at the same physical frequency. This factor must not be
    applied to tau, transmittance or kappa, even though kappa has spatial units.
    """
    source, target = _unit(from_unit), _unit(to_unit)
    values = _axis(axis)
    if source == target:
        return np.ones_like(values)
    # Work in log space so intermediate coordinate squares do not overflow.
    wavenumber = convert_coordinates(values, source, "cm-1")
    log_wave = np.log(wavenumber)
    def log_derivative(unit):
        if unit == "cm-1":
            return np.zeros_like(log_wave)
        if unit == "Hz":
            return np.full_like(log_wave, np.log(100. * LIGHT_SPEED))
        return np.log(1.e4) - 2. * log_wave
    with np.errstate(over="ignore", under="ignore"):
        factor = np.exp(log_derivative(source) - log_derivative(target))
    if not np.all(np.isfinite(factor)) or np.any(factor <= 0.):
        raise ValueError("Spectral-density Jacobian exceeds the positive float64 range")
    return factor


def convert_spectrum(axis, values, *, from_unit="cm-1", to_unit="cm-1", density=False, sort=True):
    """Return (converted_axis, converted_values) at identical physical points.

    The input axis and values must be matching one-dimensional real arrays.
    ``density=False`` preserves scalar values exactly. ``density=True`` changes
    densities from per from_unit to per to_unit with the absolute Jacobian.
    Sorting is stable and increasing in the output coordinate; disabling it
    preserves input point order. Neither mode interpolates the spectrum.
    """
    source_axis = _axis(axis)
    original = np.asarray(values)
    if original.dtype.kind not in "fiu" or original.shape != source_axis.shape:
        raise ValueError("Spectrum values must be a real array matching the coordinate axis")
    samples = np.asarray(original, dtype=np.float64).copy()
    if not np.all(np.isfinite(samples)):
        raise ValueError("Spectrum values must be finite")
    if not isinstance(density, (bool, np.bool_)) or not isinstance(sort, (bool, np.bool_)):
        raise ValueError("density and sort must be booleans")
    converted = convert_coordinates(source_axis, from_unit, to_unit)
    if density:
        with np.errstate(over="ignore", under="ignore"):
            samples *= density_jacobian(source_axis, from_unit, to_unit)
        if not np.all(np.isfinite(samples)):
            raise FloatingPointError("Converted spectral density exceeds float64 range")
    order = np.argsort(converted, kind="stable") if sort else np.arange(converted.size)
    return converted[order], samples[order]


def compute_on_axis(features, axis, *, unit="cm-1", workers=1, wing_mode="relative",
                    wing_halfwidth_mult=50., wing_abs_cm=50.):
    """Evaluate prepared optical depth directly on an explicit CPU target axis.

    Axis values use ``unit`` and can be irregular, reordered or repeated. They
    are converted to sorted unique physical wavenumbers for CPU evaluation,
    then restored to the requested order. There is no interpolation and no
    Jacobian for optical depth. Features and finite support remain in cm^-1.
    CPU output retains original line order and the raw Neumaier summation.
    The returned SpectrumResult.grid is the requested axis in the recorded unit.
    """
    from .raw import SpectrumResult, validate_features, cpu_spectrum_on_grid, line_halfwidths
    from .resources import array_identity, source_identity

    started = time.perf_counter()
    requested = _axis(axis).copy()
    unit = _unit(unit)
    if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("workers must be a positive integer")
    values = validate_features(features)
    physical = convert_coordinates(requested, unit, "cm-1")
    unique, inverse = np.unique(physical, return_inverse=True)
    kwargs = dict(wing_mode=wing_mode, wing_halfwidth_mult=wing_halfwidth_mult, wing_abs_cm=wing_abs_cm)
    radii = line_halfwidths(values, **kwargs)
    sources = source_identity()
    parallel_info = {}
    if values.shape[0] == 0 or unique.size == 0:
        output = np.zeros(requested.shape, dtype=np.float64)
        backend, execution, used = "none", "empty_input", 0
    else:
        if workers == 1:
            computed = cpu_spectrum_on_grid(values, unique, **kwargs)
        else:
            from .parallel import cpu_spectrum_parallel
            computed, parallel_info = cpu_spectrum_parallel(
                values, unique, workers=int(workers), return_metadata=True, **kwargs)
        output = computed[inverse]
        backend = "scipy_voigt_neumaier_serial" if workers == 1 else "scipy_voigt_neumaier_spawn"
        execution, used = "computed", int(parallel_info.get("workers_used", 1))
    metadata = dict(requested_backend="cpu", actual_backend=backend, execution=execution,
                    workers_requested=int(workers), workers_used=used, inner_threads=1,
                    coordinate_unit=unit, grid_contract="explicit-target-axis-preserved-order",
                    interpolation="none; direct CPU evaluation at converted target points",
                    support="center-radius < wavenumber_cm <= center+radius", wing=kwargs,
                    source_identity=sources, features=array_identity(values), grid=array_identity(requested),
                    unique_wavenumber_grid=array_identity(unique), line_halfwidths=array_identity(radii),
                    output=array_identity(output), certified=False, ML=False, shortcut=False,
                    finite_math_only=False, python=platform.python_version(), numpy=np.__version__,
                    scipy=scipy.__version__, compute_wall_s=time.perf_counter() - started,
                    timing_scope="API validation, identities, coordinate conversion, CPU compute and completed output; no file serialization",
                    scope="Prepared integrated-optical-depth Voigt only; explicit CPU coordinate grid; no physical-source or instrument preparation")
    metadata.update(parallel_info)
    return SpectrumResult(grid=requested, values=output, metadata=metadata)
