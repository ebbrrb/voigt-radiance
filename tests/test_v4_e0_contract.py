"""CPU-only checks of the v4 routing, physical examples and numerical gate."""
import importlib.util
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from voigt_radiance import compute_par
from voigt_radiance import raw
from voigt_radiance.cli import parser
from voigt_radiance.resources import source_identity


@pytest.mark.parametrize("backend,expected", [
    (None, "atomic"), ("gpu-atomic", "atomic"), ("atomic", "atomic"),
    ("gpu-block", "block"), ("block", "block"),
])
def test_gpu_names_dispatch_to_native_methods_without_gpu(backend, expected, monkeypatch):
    class Dispatched(Exception):
        pass
    seen = []
    class API:
        def get_active_device_info(self):
            return {"type": "GPU"}
        def voigtSim_raw(self, *args, **kwargs):
            seen.append("atomic")
            raise Dispatched
        def voigtSim_raw_blockdriven(self, *args, **kwargs):
            seen.append("block")
            assert kwargs["profile_mode"] == "faddeeva" and kwargs["block_size"] == 256
            raise Dispatched
    @contextmanager
    def acquire(*args, **kwargs):
        yield SimpleNamespace(api=API(), device={"type": "GPU"})
    monkeypatch.setattr(raw.gpu_runtime, "acquire_runtime", acquire)
    request = {} if backend is None else {"backend": backend}
    with pytest.raises(Dispatched):
        raw.compute_prepared([[1., 2300., .1, .1]], start=2300., end=2301., step=.1, **request)
    assert seen == [expected]


@pytest.mark.parametrize("name", ["block_split", "gpu-split", "split"])
def test_removed_backend_fails_before_opencl_import(name, monkeypatch):
    monkeypatch.setattr(raw.gpu_runtime, "acquire_runtime", lambda *args, **kwargs: pytest.fail("OpenCL runtime"))
    with pytest.raises(ValueError, match="backend must be"):
        raw.compute_prepared(np.empty((0, 4)), start=2300., end=2301., step=.1, backend=name)
    with pytest.raises(SystemExit):
        parser().parse_args(["--backend", name])


def test_public_gpu_rejects_opencl_cpu_device(monkeypatch):
    api = SimpleNamespace(get_active_device_info=lambda: {"type": "CPU"})
    @contextmanager
    def acquire(*args, **kwargs):
        yield SimpleNamespace(api=api, device={"type": "CPU"})
    monkeypatch.setattr(raw.gpu_runtime, "acquire_runtime", acquire)
    with pytest.raises(RuntimeError, match="actual GPU device"):
        raw.compute_prepared([[1., 2300., .1, .1]], start=2300., end=2301., step=.1)


def test_cli_default_and_packaged_native_resources():
    assert parser().parse_args([]).backend == "gpu-atomic"
    identity = source_identity()
    assert "Gaas.c" in identity["installed"]
    assert not any("raw_block_split" in name for name in identity["installed"])
    assert not any("raw_block_split" in path.name for path in
                   Path(raw.__file__).parent.joinpath("_vendor", "opencl").iterdir())


@pytest.mark.parametrize("molecule,center,mass", [(2, 2325., 43.99), (6, 4250.5, 16.04)])
def test_co2_ch4_physical_cpu_with_synthetic_par(tmp_path, molecule, center, mass):
    # Artificial PAR bytes and declared partition values, never a database sample.
    record = (f"{molecule:2d}1{center:12.6f}{1.e-20:10.3E}{1.:10.3E}"
              f"{.07:5.3f}{.09:5.3f}{100.:10.4f}{.7:4.2f}{0.:8.5f}")
    path = tmp_path / "synthetic.par"
    path.write_bytes((record.ljust(160) + "\n").encode("ascii"))
    provider = SimpleNamespace(values=lambda *args: (1., mass, .99),
                               identity=lambda: {"provider": "declared synthetic fixture"})
    result = compute_par(path, molecule_id=molecule, temperature_k=296., pressure_atm=1.,
        mole_fraction=.1, path_length_cm=10., start=center-1., end=center+1., step=.01,
        backend="cpu", partition_provider=provider, wing_mode="absolute", wing_abs_cm=25.)
    assert result.metadata["physical_preparation"]["selected_rows"] == 1
    assert result.metadata["actual_backend"] == "scipy_voigt_neumaier_serial"
    assert np.all(np.isfinite(result.values)) and np.max(result.values) > 0.


def test_synthetic_gate_cpu_and_no_implicit_gpu(monkeypatch):
    tool = Path(__file__).resolve().parents[1] / "tools" / "e0_acceptance.py"
    spec = importlib.util.spec_from_file_location("e0_acceptance", tool)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    monkeypatch.setattr(raw.gpu_runtime, "acquire_runtime", lambda *args, **kwargs: pytest.fail("OpenCL runtime"))
    for case_id, features, options in gate.fixtures():
        result = raw.compute_prepared(features, backend="cpu", wing_mode="absolute", wing_abs_cm=25., **options)
        reference = gate.independent_reference(features, result.grid)
        assert gate.peak_error(result.values, reference) <= gate.THRESHOLD, case_id
    with pytest.raises(AssertionError):
        gate.peak_error(np.array([np.nan]), np.array([1.]))


def test_failed_runtime_gate_still_records_execution_using_cpu_stub(tmp_path, monkeypatch):
    tool = Path(__file__).resolve().parents[1] / "tools" / "e0_acceptance.py"
    spec = importlib.util.spec_from_file_location("e0_execution_flag_test", tool)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    cpu_compute = gate.compute_prepared
    monkeypatch.setattr(gate, "fixtures", lambda: [("synthetic", np.array([[1., 2300., .1, .1]]),
        dict(start=2300., end=2301., step=.5))])
    monkeypatch.setattr(gate, "source_checkout", lambda: {"commit": "synthetic", "status_porcelain": ""})
    monkeypatch.setattr(gate.subprocess, "run", lambda *args, **kwargs:
        SimpleNamespace(returncode=0, stdout="synthetic test", stderr=""))
    def cpu_stub(features, *, backend, **kwargs):
        result = cpu_compute(features, backend="cpu", **kwargs)
        if backend != "cpu":
            result.metadata.update(execution="computed", device={"type": "GPU"},
                actual_backend="opencl_transient_atomic", gpu_runtime={})
        return result
    monkeypatch.setattr(gate, "compute_prepared", cpu_stub)
    record = gate.run_acceptance(tmp_path / "report", gpu=True)
    assert record["status"] == "failed" and record["gpu_fixture_gate_passed"] is False
    assert "context/program reuse" in record["error"]["message"]
    assert record["gpu_executed"] is True and record["e0_complete"] is False
