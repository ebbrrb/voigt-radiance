"""Installed-style output checks: actual units, scalar alignment and failures."""
import json
from pathlib import Path
import sys
import numpy as np
import pytest

from voigt_radiance.cli import main
from voigt_radiance.radiance import LIGHT_SPEED


def test_cli_reparameterizes_all_columns_and_density(tmp_path):
    cm, um, hz = [tmp_path / (u + " spectrum.csv") for u in ("cm", "um", "hz")]
    for output, unit in ((cm, "cm-1"), (um, "um"), (hz, "Hz")):
        main(["--toy", "--backend", "cpu", "--output-unit", unit, "--path-length-cm", "2", "--output", str(output)])
    a, b, c = [np.loadtxt(p, delimiter=",", skiprows=1) for p in (cm, um, hz)]
    np.testing.assert_allclose(b[:, 0], 1.e4 / a[::-1, 0], rtol=2e-15)
    np.testing.assert_array_equal(b[:, 1:3], a[::-1, 1:3])
    np.testing.assert_allclose(b[:, 3], a[::-1, 3] * a[::-1, 0]**2 / 1.e4, rtol=1e-14)
    np.testing.assert_array_equal(c[:, 1:3], a[:, 1:3])
    np.testing.assert_allclose(c[:, 3], a[:, 3] / (100*LIGHT_SPEED), rtol=1e-14)
    np.testing.assert_array_equal(a[:, 4], a[:, 1] / 2)
    metadata = json.loads(um.with_suffix(".csv.metadata.json").read_text())
    assert metadata["output"]["interpolation"] == "none"
    assert metadata["computation"]["execution"] == "computed"


def test_uniform_wavelength_direct_cpu(tmp_path):
    output = tmp_path / "wave.csv"
    main(["--toy", "--backend", "cpu", "--axis-unit", "um", "--start", "4.65", "--end", "4.654", "--step", "0.0001", "--output", str(output)])
    data = np.loadtxt(output, delimiter=",", skiprows=1)
    assert np.all(np.diff(data[:, 0]) > 0)
    assert data[-1, 0] < 4.654
    info = json.loads(output.with_suffix(".csv.metadata.json").read_text())
    assert info["computation"]["interpolation"].startswith("none")


def test_explicit_gpu_does_not_silently_use_cpu(tmp_path):
    output = tmp_path / "should not exist.csv"
    with pytest.raises(SystemExit) as exc:
        main(["--toy", "--backend", "atomic", "--axis-unit", "um", "--start", "4.65", "--end", "4.654", "--step", "0.0001", "--output", str(output)])
    assert exc.value.code == 2
    assert not output.exists()
