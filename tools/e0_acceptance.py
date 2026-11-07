"""E0 synthetic numerical checks. GPU execution requires the explicit --gpu flag.

This is an acceptance check, not a benchmark. It does not load a real line list,
freeze a release, or certify the separate CO2/CH4 physical smoke tests.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
from scipy.special import wofz

import voigt_radiance
from voigt_radiance import compute_prepared
from voigt_radiance.resources import array_identity, file_identity, source_identity

THRESHOLD = 1.e-12


def fixtures():
    """Deterministic synthetic lines, including support edges and dense overlap."""
    boundary = np.array([
        [1., 2325., .125, .0625], [.01, 2300., .25, 0.],
        [0., 2330., .125, .125], [1.e-10, 2350., .0625, .5],
        [.2, 2299.875, .5, .03125], [.3, 2350.125, .03125, 1.],
    ], dtype=np.float64)
    rng = np.random.default_rng(20261107)
    count = 1200
    dense = np.column_stack([
        10. ** rng.uniform(-12., 0., count), rng.uniform(4249., 4252., count),
        10. ** rng.uniform(-3., -.3, count), 10. ** rng.uniform(-4., 0., count),
    ])
    return (
        ("support_edges", boundary, dict(start=2300., end=2350.125, step=.125)),
        ("dense_unsorted", dense, dict(start=4250., end=4251.00390625, step=1./256.)),
    )


def independent_reference(features, grid):
    """Literal support masks, explicit wofz formula and math.fsum per point."""
    values = []
    for point in grid:
        terms = []
        for area, center, gd, gl in features:
            if center - 25. < point <= center + 25.:
                sigma = gd / math.sqrt(2. * math.log(2.))
                z = complex(point - center, gl) / (sigma * math.sqrt(2.))
                terms.append(area * wofz(z).real / (sigma * math.sqrt(2. * math.pi)))
        values.append(math.fsum(terms))
    return np.asarray(values, dtype=np.float64)


def peak_error(actual, reference):
    if actual.shape != reference.shape or not np.all(np.isfinite(actual)):
        raise AssertionError("Output must be finite and have the reference shape")
    scale = float(np.max(np.abs(reference)))
    if not np.isfinite(scale) or scale <= 0.:
        raise AssertionError("Acceptance fixture must have a finite, nonzero reference")
    return float(np.max(np.abs(actual - reference)) / scale)


def versions():
    result = {"python": sys.version, "platform": platform.platform(),
              "package_version": voigt_radiance.__version__,
              "package_import": str(Path(voigt_radiance.__file__).resolve())}
    for name in ("voigt-radiance", "numpy", "scipy", "threadpoolctl", "pyopencl", "hitran-api", "pytest"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def source_checkout():
    root = Path(__file__).resolve().parents[1]
    def read(*args):
        run = subprocess.run(["git", "-C", str(root), *args], text=True, capture_output=True)
        return run.stdout.strip() if run.returncode == 0 else None
    try:
        return {"path": str(root), "commit": read("rev-parse", "HEAD"),
                "status_porcelain": read("status", "--porcelain"),
                "pre_removal_commit": read("rev-parse", "pre-split-removal")}
    except OSError:
        return {"path": str(root), "commit": None, "status_porcelain": None}


def save_result(output, case_id, method, result):
    path = output / (case_id + "_" + method + ".npz")
    np.savez(path, grid=result.grid, tau=result.values)
    metadata_path = path.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(result.metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"spectrum": file_identity(path), "metadata": file_identity(metadata_path),
            "output": array_identity(result.values)}


def run_acceptance(output, *, gpu=False):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    record = dict(schema=1, scope="synthetic numerical acceptance only; not a benchmark",
                  threshold=THRESHOLD, support="center-25 < grid <= center+25 cm^-1",
                  gpu_requested=bool(gpu), gpu_executed=False, e0_complete=False,
                  real_data_run=False, cpu_synthetic_passed=False, gpu_fixture_gate_passed=None,
                  versions=versions(), checkout=source_checkout(), sources=source_identity(),
                  acceptance_script=file_identity(__file__), fixture_inputs=[],
                  device_environment={key: os.getenv(key) for key in (
                      "GAAS_OCL_DEVICE", "GAAS_OCL_DEVICE_TYPE", "GAAS_OCL_FINITE_MATH_ONLY",
                      "GAAS_OCL_EXTRA_BUILD_OPTIONS", "PYOPENCL_BUILD_OPTIONS")}, checks=[],
                  pending=["User CO2 and CH4 real-PAR smoke tests", "Review and freeze a final release commit/tag",
                           "Independent review of actual-device startup/cache evidence and final timing protocol"])
    if not gpu:
        record["pending"].insert(0, "User --gpu fixture gate on an actual GPU")
    try:
        if gpu:
            if not record["checkout"].get("commit") or record["checkout"].get("status_porcelain") != "":
                raise RuntimeError("GPU acceptance requires a clean committed source candidate")
            from voigt_radiance.gpu_runtime import clear_cache
            clear_cache()
        seen_backends, runtime_id = set(), None
        for case_id, features, grid in fixtures():
            options = dict(**grid, wing_mode="absolute", wing_abs_cm=25.)
            cpu = compute_prepared(features, backend="cpu", **options)
            oracle = independent_reference(features, cpu.grid)
            input_path = output / (case_id + "_input_oracle.npz")
            np.savez(input_path, features=features, grid=cpu.grid, tau=oracle)
            record["fixture_inputs"].append(dict(case_id=case_id, file=file_identity(input_path)))
            error = peak_error(cpu.values, oracle)
            row = dict(case_id=case_id, method="cpu", ref_id="independent_wofz_fsum",
                       metric="E_peak", value=error, passed=error <= THRESHOLD,
                       files=save_result(output, case_id, "cpu", cpu))
            record["checks"].append(row)
            if not row["passed"]:
                raise AssertionError(f"{case_id}: CPU E_peak={error} exceeds {THRESHOLD}")
            if gpu:
                for backend in ("gpu-atomic", "gpu-block"):
                    result = compute_prepared(features, backend=backend, **options)
                    device = result.metadata.get("device", {})
                    if result.metadata.get("execution") != "computed" or device.get("type") != "GPU":
                        raise AssertionError("GPU gate requires a completed actual GPU execution")
                    record["gpu_executed"] = True
                    expected_backend = "opencl_transient_" + backend.removeprefix("gpu-")
                    if result.metadata.get("actual_backend") != expected_backend:
                        raise AssertionError(f"Requested {backend}, but actual backend was {result.metadata.get('actual_backend')}")
                    runtime = result.metadata.get("gpu_runtime", {})
                    first = backend not in seen_backends
                    if runtime.get("cache_hit") is not (runtime_id is not None):
                        raise AssertionError("Unexpected context/program reuse across GPU calls")
                    if runtime_id is None:
                        runtime_id = runtime.get("runtime_id")
                    if runtime_id is None or runtime.get("runtime_id") != runtime_id:
                        raise AssertionError("Synthetic calls did not reuse one runtime")
                    if runtime.get("first_call") is not first or result.metadata.get("benchmark_eligible") is not (not first):
                        raise AssertionError("First scientific call was not separated from timing eligibility")
                    probe = runtime.get("startup_probe", {})
                    if (runtime.get("startup_complete") is not True
                            or runtime.get("startup_contract") != "context_program_and_first_allocation_probe_v1"
                            or runtime.get("startup_in_this_call") is not (not runtime["cache_hit"])
                            or runtime.get("startup_probe_in_this_call") is not (not runtime["cache_hit"])
                            or probe.get("blocking_copy") is not True
                            or probe.get("scientific_kernel_executed") is not False or probe.get("bytes") != 8
                            or probe.get("dtype") != "float64" or probe.get("queue_finished") is not True
                            or probe.get("released") is not True or runtime.get("scientific_buffers_cached") is not False):
                        raise AssertionError("Declared startup probe or transient-buffer contract was not satisfied")
                    for key in ("t_compute_s", "t_startup_s", "audit_wall_s", "compute_wall_s"):
                        value = result.metadata.get(key)
                        if value is None or not math.isfinite(value) or value < 0.:
                            raise AssertionError(f"Missing or invalid measured timing field: {key}")
                    if runtime["cache_hit"] and result.metadata["t_startup_s"] != 0.:
                        raise AssertionError("Startup was charged again on a cache hit")
                    seen_backends.add(backend)
                    error = peak_error(result.values, cpu.values)
                    passed = np.array_equal(result.grid, cpu.grid) and error <= THRESHOLD
                    row = dict(case_id=case_id, method=backend, ref_id="cpu_neumaier", metric="E_peak",
                               value=error, passed=bool(passed), device=device,
                               actual_backend=result.metadata["actual_backend"],
                               runtime=runtime, runtime_contract_passed=True,
                               build_options=result.metadata["build_options"],
                               files=save_result(output, case_id, backend, result))
                    record["checks"].append(row)
                    if not passed:
                        raise AssertionError(f"{case_id}: {backend} E_peak={error} exceeds {THRESHOLD}")
        if gpu:
            record["checkout_after"] = source_checkout()
            if (record["checkout_after"].get("commit") != record["checkout"].get("commit")
                    or record["checkout_after"].get("status_porcelain") != ""):
                raise RuntimeError("Source candidate changed during GPU acceptance")
        record["cpu_synthetic_passed"] = True
        record["gpu_fixture_gate_passed"] = True if gpu else None
        record["status"] = "gpu_fixture_passed_e0_pending" if gpu else "cpu_passed_gpu_not_run"
    except Exception as error:
        record["status"] = "failed"
        record["error"] = {"type": type(error).__name__, "message": str(error)}
        if gpu:
            record["gpu_fixture_gate_passed"] = False
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    (output / "pip-freeze.txt").write_text(freeze.stdout, encoding="utf-8")
    record["pip_freeze_exit_code"] = freeze.returncode
    if freeze.returncode:
        record["pip_freeze_error"] = freeze.stderr
    (output / "report.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="Explicitly run atomic and native block on an actual GPU")
    parser.add_argument("--output", type=Path, required=True, help="New report directory; existing directories are not overwritten")
    args = parser.parse_args(argv)
    record = run_acceptance(args.output, gpu=args.gpu)
    print(json.dumps({"status": record["status"], "gpu_executed": record["gpu_executed"],
                      "e0_complete": False, "report": str(args.output.resolve() / "report.json")}))
    return 1 if record["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
