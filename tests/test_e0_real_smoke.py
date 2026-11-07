"""Safety/gate software tests with artificial PAR bytes and CPU-only stubs.

These tests do not run a real-data smoke or import/execute OpenCL.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from voigt_radiance import load_parsed_par, bind_partition_provider
from voigt_radiance.raw import SpectrumResult
from test_e0_parsed_memory import SyntheticProvider, synthetic_record


TOOLS = Path(__file__).resolve().parents[1] / "tools"
# Tool imports are source-only: e0_acceptance imports no OpenCL and never runs
# its main function here. The test session's OpenCL import guard remains active.
sys.path.insert(0, str(TOOLS))
import e0_real_smoke as smoke


def arguments(tmp_path, *, run=True, **overrides):
    argv = ["--par", str(tmp_path / "artificial_CO2.par"), "--molecule-id", "2", "--first-row", "0",
            "--temperature-k", "900", "--pressure-atm", "1", "--mole-fraction", ".1",
            "--path-length-cm", "10", "--auto-window", "--expected-device-name", "synthetic test device",
            "--output", str(tmp_path / "synthetic_mock_report")]
    if run:
        argv.append("--run")
    args = smoke.parser().parse_args(argv)
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def selected_environment(monkeypatch):
    monkeypatch.setenv("GAAS_OCL_DEVICE", "0")
    monkeypatch.setenv("GAAS_OCL_DEVICE_TYPE", "GPU")


def synthetic_tool_context(monkeypatch):
    selected_environment(monkeypatch)
    monkeypatch.setattr(smoke, "versions", lambda: {"scope": "synthetic test only"})
    monkeypatch.setattr(smoke, "source_checkout", lambda: {"commit": "synthetic", "status_porcelain": ""})
    monkeypatch.setattr(smoke, "source_identity", lambda: {"scope": "synthetic test only"})
    monkeypatch.setattr(smoke, "bind_partition_provider", lambda **kwargs: bind_partition_provider(SyntheticProvider()))
    monkeypatch.setattr(smoke.subprocess, "run", lambda *args, **kwargs: type("FakeFreeze", (), {"stdout": "synthetic test only\n", "stderr": "", "returncode": 0})())


def test_no_run_flag_rejects_before_source_or_gpu(tmp_path, monkeypatch):
    args = arguments(tmp_path, run=False)
    def forbidden(*args, **kwargs):
        raise AssertionError("must reject before touching source")
    monkeypatch.setattr(smoke, "load_parsed_par", forbidden)
    monkeypatch.setattr(smoke, "compute_prepared", forbidden)
    with pytest.raises(ValueError, match="No execution requested"):
        smoke.run_smoke(args)
    assert not args.output.exists()


@pytest.mark.parametrize("key,value", [("max_records", 4097), ("max_bytes", 4096*162+1),
    ("max_selected_lines", 4097), ("max_grid_points", 10002), ("max_bytes", 160),
    ("temperature_k", 0.), ("pressure_atm", 0.), ("mole_fraction", 0.), ("path_length_cm", 0.), ("first_row", -1)])
def test_smoke_limits_fail_before_any_read(tmp_path, monkeypatch, key, value):
    selected_environment(monkeypatch)
    args = arguments(tmp_path, **{key: value})
    with pytest.raises(ValueError):
        smoke.validate_request(args)


def test_explicit_launcher_device_selection_required(tmp_path, monkeypatch):
    monkeypatch.delenv("GAAS_OCL_DEVICE", raising=False)
    monkeypatch.delenv("GAAS_OCL_DEVICE_TYPE", raising=False)
    with pytest.raises(ValueError, match="outer device-selecting launcher"):
        smoke.validate_request(arguments(tmp_path))


def test_grid_is_small_actual_grid_and_seed_has_original_id(tmp_path):
    args = arguments(tmp_path)
    args.par.write_bytes(synthetic_record(2300., intensity=0.) + synthetic_record(2300.1, shift=.01))
    table = load_parsed_par(args.par, molecule_id=2)
    request, grid, description = smoke.smoke_grid(table, args)
    assert grid.size == 101 and description["seed"]["line_id"] == 1
    assert description["scope"].startswith("small fragment smoke")
    assert grid[0] == request["start"] and grid[-1] < request["end"]
    assert description["seed"]["shifted_center"] == 2300.1 + .01 * .9
    args.step = 1.e-12
    with pytest.raises(ValueError, match="before allocation"):
        smoke.smoke_grid(table, args)


def test_zero_seed_is_incomplete_not_a_pass(tmp_path):
    args = arguments(tmp_path)
    args.par.write_bytes(synthetic_record(2300., intensity=0.))
    table = load_parsed_par(args.par, molecule_id=2)
    with pytest.raises(smoke.IncompleteSmoke, match="No positive finite seed"):
        smoke.smoke_grid(table, args)


@pytest.mark.parametrize("reason", ["no_molecule", "no_overlap", "max_selected_lines"])
def test_incomplete_fragments_never_reach_gpu(tmp_path, monkeypatch, reason):
    synthetic_tool_context(monkeypatch)
    args = arguments(tmp_path)
    data = synthetic_record(2300., molecule=6 if reason == "no_molecule" else 2)
    if reason == "no_overlap":
        args.auto_window, args.start, args.end = False, 4000., 4001.
    if reason == "max_selected_lines":
        args.max_selected_lines = 1
        data += synthetic_record(2300.1)
    args.par.write_bytes(data)
    def forbid_gpu(*args, **kwargs):
        raise AssertionError("incomplete fragment must stop before computation")
    monkeypatch.setattr(smoke, "compute_prepared", forbid_gpu)
    result = smoke.run_smoke(args)
    assert result["status"] == "incomplete" and result["gpu_executed"] is False
    assert result["gpu_smoke_gate_passed"] is False and result["e0_complete"] is False
    assert (args.output / "report.json").is_file()


@pytest.mark.parametrize("checkout", [
    {"commit": "synthetic", "status_porcelain": "M synthetic.py"},
    {"commit": None, "status_porcelain": ""},
    {"commit": "synthetic", "status_porcelain": None},
])
def test_unverified_candidate_fails_before_reading_source(tmp_path, monkeypatch, checkout):
    synthetic_tool_context(monkeypatch)
    monkeypatch.setattr(smoke, "source_checkout", lambda: checkout)
    args = arguments(tmp_path)
    result = smoke.run_smoke(args)
    assert result["status"] == "failed" and result["real_data_run"] is False
    assert "verifiably clean commit" in result["error"]["message"]


@pytest.mark.parametrize("fault", [None, "wrong_device", "changed_source", "bad_values"])
def test_report_gate_using_cpu_output_stubs_only(tmp_path, monkeypatch, fault):
    synthetic_tool_context(monkeypatch)
    args = arguments(tmp_path)
    args.par.write_bytes(synthetic_record(2300.) + synthetic_record(2300.1, isotope=2))
    cpu_compute = smoke.compute_prepared
    calls = []
    def cpu_only_stub(features, *, backend, **kwargs):
        result = cpu_compute(features, backend="cpu", **kwargs)
        calls.append(backend)
        if backend != "cpu":
            metadata = dict(result.metadata, execution="computed", actual_backend="opencl_transient_" + backend.removeprefix("gpu-"),
                            device=dict(type="GPU", name="wrong synthetic device" if fault == "wrong_device" else "synthetic test device"))
            values = result.values + 1. if fault == "bad_values" else result.values
            return SpectrumResult(result.grid, values, metadata)
        return result
    monkeypatch.setattr(smoke, "compute_prepared", cpu_only_stub)
    if fault == "changed_source":
        identities = iter([{"synthetic": 1}, {"synthetic": 2}])
        monkeypatch.setattr(smoke, "source_identity", lambda: next(identities))
    result = smoke.run_smoke(args)
    assert result["e0_complete"] is False and result["database_complete"] is False
    if fault is None:
        assert result["status"] == "real_smoke_passed_e0_pending"
        assert calls == ["cpu", "gpu-atomic", "gpu-block"]
        assert len(result["checks"]) == 3 and all(check["passed"] for check in result["checks"])
        with np.load(args.output / "CO2_prepared_input.npz") as saved:
            np.testing.assert_array_equal(saved["line_ids"], [0, 1])
        report = json.loads((args.output / "report.json").read_text(encoding="utf-8"))
        assert report["source"]["read_range"]["bytes_read"] == 322
    else:
        assert result["status"] == "failed" and result["gpu_smoke_gate_passed"] is False
