"""Physical limits, independent unit formulas, and direct target-axis checks."""
from decimal import Decimal, localcontext
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import voigt_profile

ROOT = Path(__file__).resolve().parents[1]
from voigt_radiance import coordinates as coord
from voigt_radiance import radiance as rad
from voigt_radiance.raw import compute_prepared
from voigt_radiance._vendor.opencl.grid_utils import canonical_wavenumber_grid


def decimal_planck(wavenumber, temperature):
    """Independent direct formula at 75 decimal digits, including unit factor."""
    with localcontext() as ctx:
        ctx.prec = 75
        h, c, k = Decimal("6.62607015e-34"), Decimal("299792458"), Decimal("1.380649e-23")
        sigma = Decimal(str(wavenumber)) * 100
        x = h * c * sigma / (k * Decimal(str(temperature)))
        return float(100 * 2 * h * c * c * sigma ** 3 / (x.exp() - 1))


@pytest.mark.parametrize("wavenumber,temperature", [(1., 1.), (1000., 296.), (10000., 5000.),
                                                       (1.e-5, 1.e10), (1.e10, 1.e10)])
def test_planck_matches_independent_decimal_si_formula(wavenumber, temperature):
    np.testing.assert_allclose(rad.planck_wavenumber(wavenumber, temperature),
                               decimal_planck(wavenumber, temperature), rtol=3.e-13, atol=0.)


def test_planck_integral_matches_stefan_boltzmann_radiance():
    # Integrating density per cm^-1 must yield sigma*T^4/pi, not 100 times it.
    temperature = 300.
    integrated = quad(lambda x: float(rad.planck_wavenumber(x, temperature)), 0., 20000.,
                      epsabs=1.e-8, epsrel=1.e-11)[0]
    sigma = 2 * np.pi ** 5 * rad.BOLTZMANN_CONSTANT ** 4 / (
        15 * rad.PLANCK_CONSTANT ** 3 * rad.LIGHT_SPEED ** 2)
    np.testing.assert_allclose(integrated, sigma * temperature ** 4 / np.pi, rtol=5.e-12)


def test_planck_zero_and_extreme_limits_are_finite():
    np.testing.assert_array_equal(rad.planck_wavenumber([0., 1., 1000.], 0.), [0., 0., 0.])
    assert rad.planck_wavenumber(0., 300.) == 0.
    assert rad.planck_wavenumber(1.e300, 1.e-300) == 0.
    tiny_axis, hot = 1.e-100, 1.e20
    rayleigh = 2 * rad.LIGHT_SPEED * rad.BOLTZMANN_CONSTANT * hot * tiny_axis ** 2 * 1.e6
    np.testing.assert_allclose(rad.planck_wavenumber(tiny_axis, hot), rayleigh, rtol=3.e-13, atol=0.)
    with pytest.raises(FloatingPointError):
        rad.planck_wavenumber(1.e100, 1.e200)


def test_slab_transparent_thick_equilibrium_and_tiny_tau():
    axis = np.array([100., 1000., 2000., 4000.])
    background = np.array([1., 2., 3., 4.])
    np.testing.assert_array_equal(rad.layer_radiance(axis, np.zeros(4), 300.,
                                                   background_radiance=background), background)
    blackbody = rad.planck_wavenumber(axis, 300.)
    np.testing.assert_array_equal(rad.layer_radiance(axis, np.full(4, 1.e4), 300.), blackbody)
    tau = np.array([0., 1.e-20, .7, 1000.])
    np.testing.assert_allclose(rad.layer_radiance(axis, tau, 300., background_temperature_k=300.),
                               blackbody, rtol=3.e-16, atol=0.)
    tiny = rad.layer_radiance(axis, np.full(4, 1.e-20), 300.)
    assert np.all(tiny > 0.)
    np.testing.assert_allclose(tiny, blackbody * 1.e-20, rtol=3.e-16, atol=0.)


def test_slab_background_forms_and_absorption_coefficient():
    axis, tau = np.array([1000., 2000.]), np.array([.1, 2.])
    thermal = rad.layer_radiance(axis, tau, 600., background_temperature_k=300.)
    explicit = rad.layer_radiance(axis, tau, 600., background_radiance=rad.planck_wavenumber(axis, 300.))
    np.testing.assert_array_equal(thermal, explicit)
    np.testing.assert_array_equal(rad.layer_radiance(axis, np.zeros(2), 300., background_radiance=3.), [3., 3.])
    np.testing.assert_array_equal(rad.absorption_coefficient(tau, 2.), tau / 2.)
    np.testing.assert_allclose(rad.transmittance(tau), np.exp(-tau), rtol=0., atol=0.)


@pytest.mark.parametrize("bad", [-1., np.nan, np.inf, True, "1", 1j, [[1.]]])
def test_radiance_rejects_invalid_tau(bad):
    with pytest.raises(ValueError):
        rad.transmittance(bad)


@pytest.mark.parametrize("bad", [0., -1., np.inf, np.nan, [1.], True])
def test_absorption_coefficient_requires_positive_scalar_path(bad):
    with pytest.raises(ValueError):
        rad.absorption_coefficient([0., 1.], bad)


def test_radiance_rejects_ambiguous_background_and_mismatched_arrays():
    with pytest.raises(ValueError, match="only one"):
        rad.layer_radiance([1000.], [1.], 300., background_temperature_k=0., background_radiance=0.)
    with pytest.raises(ValueError, match="identical shapes"):
        rad.layer_radiance([1000., 2000.], 1., 300.)
    with pytest.raises(ValueError, match="match"):
        rad.layer_radiance([1000., 2000.], [1., 1.], 300., background_radiance=[0.])
    with pytest.raises(ValueError):
        rad.layer_radiance([1000.], [1.], 0.)
    with pytest.raises(ValueError):
        rad.planck_wavenumber([1000.], [300.])


@pytest.mark.parametrize("unit", coord.UNITS)
def test_regular_axis_uses_literal_raw_half_open_contract(unit):
    for start, end, step in [(1., 2., .25), (1., 1.95, .4), (1., 1.01, .1)]:
        actual = coord.regular_axis(start, end, step, unit)
        np.testing.assert_array_equal(actual, canonical_wavenumber_grid(start, end, step))
        assert np.all(actual < end)
    np.testing.assert_array_equal(coord.regular_axis(1., 2., .25, unit), [1., 1.25, 1.5, 1.75])


@pytest.mark.parametrize("source", coord.UNITS)
@pytest.mark.parametrize("target", coord.UNITS)
def test_coordinate_roundtrip_and_density_roundtrip(source, target):
    wave = np.array([500., 1000., 2000.])
    source_axis = coord.convert_coordinates(wave, "cm-1", source)
    target_axis = coord.convert_coordinates(source_axis, source, target)
    np.testing.assert_allclose(coord.convert_coordinates(target_axis, target, source), source_axis, rtol=3.e-16)
    values = np.array([1., 5., 7.])
    x, y = coord.convert_spectrum(source_axis, values, from_unit=source, to_unit=target,
                                  density=True, sort=False)
    _, back = coord.convert_spectrum(x, y, from_unit=target, to_unit=source, density=True, sort=False)
    np.testing.assert_allclose(back, values, rtol=2.e-14)


def test_scalar_fields_are_only_reordered_and_density_has_absolute_jacobian():
    wave = np.array([1000., 2000., 4000.])
    values = np.array([1., 2., 3.])
    axis, scalar = coord.convert_spectrum(wave, values, to_unit="um")
    np.testing.assert_array_equal(axis, [2.5, 5., 10.])
    np.testing.assert_array_equal(scalar, values[::-1])
    _, density = coord.convert_spectrum(wave, values, to_unit="um", density=True)
    np.testing.assert_allclose(density, (values * wave ** 2 / 1.e4)[::-1], rtol=5.e-15)
    _, per_hz = coord.convert_spectrum(wave, values, to_unit="Hz", density=True)
    np.testing.assert_allclose(per_hz, values / (100. * rad.LIGHT_SPEED), rtol=5.e-15)


def test_blackbody_wavelength_density_matches_independent_si_formula():
    wave = np.array([500., 1000., 5000.])
    wavelength, converted = coord.convert_spectrum(wave, rad.planck_wavenumber(wave, 1000.),
                                                  to_unit="um", density=True)
    metre = wavelength * 1.e-6
    expected = 2 * rad.PLANCK_CONSTANT * rad.LIGHT_SPEED ** 2 / metre ** 5 / np.expm1(
        rad.PLANCK_CONSTANT * rad.LIGHT_SPEED / (metre * rad.BOLTZMANN_CONSTANT * 1000.)) * 1.e-6
    np.testing.assert_allclose(converted, expected, rtol=3.e-14)


@pytest.mark.parametrize("bad", [[0.], [-1.], [np.nan], [np.inf], [1j], [True], [[1.]], 1.])
def test_coordinates_reject_invalid_axes(bad):
    with pytest.raises(ValueError):
        coord.convert_coordinates(bad, "cm-1", "um")


def test_coordinate_arguments_reject_ambiguous_units_and_shape():
    with pytest.raises(ValueError):
        coord.regular_axis(0., 1., .1)
    with pytest.raises(ValueError):
        coord.regular_axis(1., 1., .1)
    with pytest.raises(ValueError):
        coord.regular_axis(1., 2., 0.)
    with pytest.raises(ValueError):
        coord.convert_coordinates([1.], to_unit="nm")
    with pytest.raises(ValueError):
        coord.convert_spectrum([1., 2.], [1.])
    with pytest.raises(ValueError):
        coord.convert_spectrum([1.], [np.inf])
    with pytest.raises(ValueError):
        coord.convert_spectrum([1.], [1.], density="yes")


def test_cpu_explicit_wavelength_axis_is_direct_and_preserves_repeats_and_order():
    features = np.array([[.5, 2000., .05, .1], [.1, 2001., .08, .12]])
    wavelength = np.array([5.002, 5., 4.999, 5.])
    result = coord.compute_on_axis(features, wavelength, unit="um", wing_mode="absolute", wing_abs_cm=2.)
    wave = 1.e4 / wavelength
    expected = np.zeros_like(wave)
    for area, centre, gd, gl in features:
        support = (wave > centre - 2.) & (wave <= centre + 2.)
        expected[support] += area * voigt_profile(wave[support] - centre, gd / np.sqrt(2 * np.log(2.)), gl)
    np.testing.assert_array_equal(result.grid, wavelength)
    np.testing.assert_allclose(result.values, expected, rtol=2.e-16, atol=0.)
    assert result.values[1] == result.values[3]
    assert result.metadata["coordinate_unit"] == "um"
    assert result.metadata["interpolation"].startswith("none")


def test_prepared_to_transmittance_radiance_and_frequency_density_pipeline():
    features = np.array([[.2, 2000., .05, .1]])
    prepared = compute_prepared(features, start=1999., end=2001., step=.125, backend="cpu",
                                wing_mode="absolute", wing_abs_cm=1.)
    direct = coord.compute_on_axis(features, prepared.grid, wing_mode="absolute", wing_abs_cm=1.)
    np.testing.assert_array_equal(direct.values, prepared.values)
    assert prepared.values[0] == 0.  # Literal left-open support is unchanged.
    transmitted = rad.transmittance(prepared.values)
    emitted = rad.layer_radiance(prepared.grid, prepared.values, 500., background_temperature_k=300.)
    hz, scalar = coord.convert_spectrum(prepared.grid, transmitted, to_unit="Hz")
    hz_radiance, density = coord.convert_spectrum(prepared.grid, emitted, to_unit="Hz", density=True)
    np.testing.assert_array_equal(hz, hz_radiance)
    np.testing.assert_array_equal(scalar, transmitted)
    np.testing.assert_allclose(density * (100. * rad.LIGHT_SPEED), emitted, rtol=5.e-15)
    assert np.all(emitted >= rad.planck_wavenumber(prepared.grid, 300.))
    assert np.all(emitted <= rad.planck_wavenumber(prepared.grid, 500.))
