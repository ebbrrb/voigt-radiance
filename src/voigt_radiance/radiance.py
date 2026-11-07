"""Isothermal LTE, non-scattering slab radiance in SI units per cm^-1.

These functions convert an already supplied optical depth. They do not prepare
spectroscopic parameters or qualify the physical accuracy of that optical depth.
"""
from __future__ import annotations

import numpy as np
from itertools import zip_longest


# Exact SI defining constants; the factor 100 converts cm^-1 to m^-1.
PLANCK_CONSTANT = 6.62607015e-34
LIGHT_SPEED = 299792458.0
BOLTZMANN_CONSTANT = 1.380649e-23
RADIANCE_UNIT = "W m^-2 sr^-1 (cm^-1)^-1"


def _real_array(value, name):
    original = np.asarray(value)
    if original.dtype.kind not in "fiu" or original.ndim > 1:
        raise ValueError(f"{name} must be a real scalar or one-dimensional array")
    result = np.asarray(original, dtype=np.float64)
    if not np.all(np.isfinite(result)) or np.any(result < 0.):
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


def _temperature(value, name, *, allow_zero=True):
    result = _real_array(value, name)
    if result.ndim != 0 or (not allow_zero and result == 0.):
        qualifier = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be one finite {qualifier} scalar")
    return float(result)


def planck_wavenumber(wavenumber_cm, temperature_k):
    """Return blackbody spectral radiance in W m^-2 sr^-1 per cm^-1.

    Wavenumber is a nonnegative scalar or 1-D array in cm^-1. Temperature is
    one nonnegative Kelvin scalar. Zero wavenumber and zero temperature return
    the exact limiting value zero. Logarithmic evaluation avoids intermediate
    overflow and remains finite deep in the Wien tail; underflow to zero is
    allowed, but an unrepresentably large radiance raises FloatingPointError.
    """
    axis = _real_array(wavenumber_cm, "wavenumber_cm")
    temperature = _temperature(temperature_k, "temperature_k")
    output = np.zeros_like(axis, dtype=np.float64)
    if temperature == 0. or not np.any(axis > 0.):
        return output
    positive = axis > 0.
    log_wave = np.log(axis[positive])
    log_x = (np.log(100. * PLANCK_CONSTANT * LIGHT_SPEED / BOLTZMANN_CONSTANT)
             + log_wave - np.log(temperature))
    # log(expm1(x)) tends to log(x) as x tends to zero. Avoid evaluating
    # exp(log_x) in that limit when x itself may underflow.
    log_denominator = np.empty_like(log_x)
    small = log_x < np.log(1.e-5)
    x_small = np.exp(log_x[small])
    log_denominator[small] = log_x[small] + np.log1p(
        x_small / 2. + x_small * x_small / 6. + x_small ** 3 / 24.)
    middle = (~small) & (log_x <= np.log(50.))
    log_denominator[middle] = np.log(np.expm1(np.exp(log_x[middle])))
    large = (~small) & (~middle)
    with np.errstate(over="ignore", under="ignore"):
        x_large = np.exp(log_x[large])
        log_denominator[large] = x_large + np.log1p(-np.exp(-x_large))
    log_radiance = (np.log(2. * PLANCK_CONSTANT * LIGHT_SPEED ** 2 * 1.e8)
                    + 3. * log_wave - log_denominator)
    if np.any(log_radiance > np.log(np.finfo(np.float64).max)):
        raise FloatingPointError("Planck radiance exceeds float64 range")
    with np.errstate(under="ignore"):
        output[positive] = np.exp(log_radiance)
    if not np.all(np.isfinite(output)):
        raise FloatingPointError("Planck radiance is not finite")
    return output


def transmittance(optical_depth):
    """Return exp(-tau) for finite, nonnegative dimensionless optical depth."""
    tau = _real_array(optical_depth, "optical_depth")
    with np.errstate(under="ignore"):
        return np.exp(-tau)


def absorption_coefficient(optical_depth, path_length_cm):
    """Return kappa=tau/L in cm^-1; the path length must be strictly positive.

    A transparent zero-path slab can still be represented by tau=0 for radiance
    and transmittance, but does not define an absorption coefficient via tau/L.
    """
    tau = _real_array(optical_depth, "optical_depth")
    length = _temperature(path_length_cm, "path_length_cm", allow_zero=False)
    with np.errstate(over="ignore", under="ignore"):
        result = tau / length
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("Absorption coefficient exceeds float64 range")
    return result


def layer_radiance(wavenumber_cm, optical_depth, temperature_k, *,
                   background_temperature_k=None, background_radiance=None):
    """Solve one uniform isothermal LTE slab without scattering.

    Return I_bg*exp(-tau) + B(T)*[-expm1(-tau)], in RADIANCE_UNIT. The
    wavenumber and optical-depth inputs must have identical shapes; no implicit
    tau broadcasting is performed. Gas temperature must be strictly positive.
    Specify at most one background: a nonnegative blackbody temperature, or
    finite nonnegative spectral radiance (a scalar or the same shape as tau).
    Omitting both means a zero background. The stable emissivity expression
    retains emission when tau is much smaller than machine epsilon.
    """
    axis = _real_array(wavenumber_cm, "wavenumber_cm")
    tau = _real_array(optical_depth, "optical_depth")
    if axis.shape != tau.shape:
        raise ValueError("wavenumber_cm and optical_depth must have identical shapes")
    temperature = _temperature(temperature_k, "temperature_k", allow_zero=False)
    if background_temperature_k is not None and background_radiance is not None:
        raise ValueError("Specify only one of background_temperature_k and background_radiance")
    if background_temperature_k is not None:
        background = planck_wavenumber(axis, background_temperature_k)
    elif background_radiance is not None:
        background = _real_array(background_radiance, "background_radiance")
        if background.ndim != 0 and background.shape != tau.shape:
            raise ValueError("background_radiance must be a scalar or match optical_depth shape")
    else:
        background = 0.
    blackbody = planck_wavenumber(axis, temperature)
    with np.errstate(under="ignore", over="ignore"):
        result = background * transmittance(tau) + blackbody * (-np.expm1(-tau))
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("Layer radiance exceeds float64 range")
    return result


def multilayer_radiance(wavenumber_cm, optical_depth_layers, temperature_layers_k, *,
                       background_temperature_k=None, background_radiance=None):
    """Compose an ordered LTE, non-scattering line of sight on one shared axis.

    Layer 1 is adjacent to the background; the last layer is adjacent to the
    observer. Each optical-depth item must match the axis shape exactly and
    each temperature must be one positive Kelvin scalar. Both layer arguments
    may be generators: only the current layer and accumulated radiance are
    retained, with no N-by-M optical-depth copy. Source-file chunks belonging
    to the same physical layer must be summed before calling this function.
    An empty sequence returns an owned array of the specified background.
    Output has RADIANCE_UNIT; no scattering, continuum or physical preparation
    is introduced by this conversion.
    """
    axis = _real_array(wavenumber_cm, "wavenumber_cm")
    if background_temperature_k is not None and background_radiance is not None:
        raise ValueError("Specify only one of background_temperature_k and background_radiance")
    if background_temperature_k is not None:
        intensity = planck_wavenumber(axis, background_temperature_k)
    elif background_radiance is not None:
        background = _real_array(background_radiance, "background_radiance")
        if background.ndim != 0 and background.shape != axis.shape:
            raise ValueError("background_radiance must be a scalar or match wavenumber_cm shape")
        intensity = np.array(np.broadcast_to(background, axis.shape), copy=True)
    else:
        intensity = np.zeros_like(axis)
    missing = object()
    try:
        layers = zip_longest(iter(optical_depth_layers), iter(temperature_layers_k), fillvalue=missing)
    except TypeError as error:
        raise ValueError("Optical depths and temperatures must be iterable layer sequences") from error
    for tau, temperature in layers:
        if tau is missing or temperature is missing:
            raise ValueError("Optical-depth and temperature layer counts must be equal")
        intensity = layer_radiance(axis, tau, temperature, background_radiance=intensity)
    return intensity
