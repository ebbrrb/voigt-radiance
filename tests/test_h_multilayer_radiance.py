"""V5 tolerances frozen before execution; analytic checks, not external V6."""
from decimal import Decimal, localcontext
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
from voigt_radiance.radiance import multilayer_radiance, layer_radiance, planck_wavenumber
from voigt_radiance.coordinates import convert_spectrum


def decimal_closed(axis, taus, temperatures, background):
    # Independent 75-digit closed sum: background attenuated by all layers,
    # plus each source attenuated by only layers nearer to the observer.
    with localcontext() as context:
        context.prec = 75
        h, c, k = map(Decimal, ("6.62607015e-34", "299792458", "1.380649e-23"))
        result = []
        for point, wave in enumerate(axis):
            optical = [Decimal(str(tau[point])) for tau in taus]
            total = Decimal(str(background[point])) * (-sum(optical)).exp()
            for index, temperature in enumerate(temperatures):
                s = 100 * Decimal(str(wave))
                b = 100 * 2*h*c*c*s**3 / ((h*c*s/(k*Decimal(str(temperature)))).exp()-1)
                total += b * (1-(-optical[index]).exp()) * (-sum(optical[index+1:], Decimal(0))).exp()
            result.append(float(total))
        return np.array(result)


def test_independent_closed_sum_and_generators():
    axis = np.array([100., 1000., 2200., 4000.])
    tau = [np.array([1.e-14, .2, 5., .01]), np.array([.4, 1.e-8, .03, 80.]),
           np.array([.1, .7, 1.e-12, .4])]
    temperatures = [900., 500., 296.]
    bg = np.array([.03, .04, .01, .02])
    actual = multilayer_radiance(axis, (v for v in tau), (v for v in temperatures), background_radiance=bg)
    np.testing.assert_allclose(actual, decimal_closed(axis, tau, temperatures, bg), rtol=3.e-13, atol=1.e-17)


def test_isothermal_merge_and_transparent_layers():
    axis = np.linspace(1500., 2500., 31)
    taus = [np.linspace(0., 2., 31), np.zeros(31), np.linspace(1., 0., 31)]
    actual = multilayer_radiance(axis, taus, [700., 700., 700.], background_temperature_k=280.)
    expected = layer_radiance(axis, sum(taus), 700., background_temperature_k=280.)
    np.testing.assert_allclose(actual, expected, rtol=4.e-15, atol=1.e-16)


@pytest.mark.parametrize("background", [0., .07])
def test_thin_layers_with_and_without_background(background):
    axis, tau = np.array([2000.]), 1.e-8
    actual = multilayer_radiance(axis, [np.array([tau]), np.array([tau])], [900., 400.], background_radiance=background)
    first_order = background + sum(float(planck_wavenumber(axis, t)[0])-background for t in [900., 400.])*tau
    # Bound second-order effects relative to the change, not the background.
    assert abs(actual[0]-first_order) <= 4.e-8 * max(abs(first_order-background), 1.e-20)


def test_thick_observer_layer_and_order():
    axis = np.array([1800., 2200.])
    taus = [np.full(2, .5), np.full(2, 1000.)]
    result = multilayer_radiance(axis, taus, [900., 296.], background_temperature_k=1000.)
    np.testing.assert_array_equal(result, planck_wavenumber(axis, 296.))
    reversed_result = multilayer_radiance(axis, reversed(taus), [296., 900.], background_temperature_k=1000.)
    assert np.all(reversed_result > result)


def test_empty_returns_owned_background_and_scalar_axis():
    axis = np.array([1000., 2000.])
    background = np.array([.1, .2])
    actual = multilayer_radiance(axis, [], [], background_radiance=background)
    np.testing.assert_array_equal(actual, background)
    assert not np.shares_memory(actual, background)
    np.testing.assert_array_equal(multilayer_radiance(axis, iter(()), iter(()), background_radiance=.1), [.1, .1])
    assert multilayer_radiance(2000., [], [], background_radiance=.2).shape == ()


@pytest.mark.parametrize("taus,temperatures", [([np.ones(2)], []), ([], [296.]),
    ([np.ones(1)], [296.]), ([np.array([-.1, 0.])], [296.]),
    ([np.array([0., np.nan])], [296.]), ([np.ones(2)], [0.]), ([np.ones(2)], [[296.]])])
def test_invalid_layers_rejected(taus, temperatures):
    with pytest.raises(ValueError):
        multilayer_radiance(np.array([1000., 2000.]), taus, temperatures)


def test_background_validation_even_with_no_layers():
    for kwargs in [dict(background_radiance=[.1]), dict(background_radiance=-1.),
                   dict(background_temperature_k=-1.),
                   dict(background_temperature_k=296., background_radiance=0.)]:
        with pytest.raises(ValueError):
            multilayer_radiance([1000., 2000.], [], [], **kwargs)


def test_one_pass_iterators_and_no_matrix_materialization():
    scratch = np.empty(2)
    def layers():
        scratch[:] = [.1, .2]
        yield scratch
        scratch[:] = [.3, .4]
        yield scratch
    actual = multilayer_radiance([1000., 2000.], layers(), iter([296., 296.]))
    np.testing.assert_allclose(actual, layer_radiance([1000., 2000.], [.4, .6], 296.), rtol=3.e-15)


def test_same_band_coordinate_integrals_converge():
    axis = np.linspace(1000., 4000., 60001)
    intensity = multilayer_radiance(axis, [np.full(axis.size, .2), np.full(axis.size, .7)], [900., 296.])
    expected = np.trapezoid(intensity, axis)
    for unit in ("um", "Hz"):
        transformed_axis, transformed = convert_spectrum(axis, intensity, from_unit="cm-1", to_unit=unit, density=True, sort=True)
        np.testing.assert_allclose(np.trapezoid(transformed, transformed_axis), expected, rtol=3.e-9)


