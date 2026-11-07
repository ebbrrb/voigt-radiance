"""User-run bounded real CO2/CH4 PAR smoke; never a database/top-N benchmark.

Use the outer NVIDIA-selecting launcher. Nothing runs without --run and an
explicit --par path. AI software tests use only artificial PAR records.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from voigt_radiance import load_parsed_par, prepare_parsed, bind_partition_provider, compute_prepared
from voigt_radiance.resources import array_identity, file_identity, source_identity
from voigt_radiance._vendor.opencl.grid_utils import canonical_wavenumber_grid
from e0_acceptance import THRESHOLD, independent_reference, peak_error, versions, source_checkout, save_result


MAX_RECORDS_HARD = 4096
MAX_BYTES_HARD = MAX_RECORDS_HARD * 162
MAX_POINTS_HARD = 10001
MAX_ORACLE_PAIRS = 5_000_000


class IncompleteSmoke(RuntimeError):
    """The bounded fragment cannot supply a valid nonzero smoke comparison."""


def validate_request(args):
    """Validate small-run limits before opening a source or initializing a GPU."""
    if not args.run:
        raise ValueError("No execution requested: supply --run only when ready to read the explicit real PAR path and run both GPU backends")
    for name, ceiling in (("max_records", MAX_RECORDS_HARD), ("max_bytes", MAX_BYTES_HARD),
                          ("max_selected_lines", MAX_RECORDS_HARD), ("max_grid_points", MAX_POINTS_HARD)):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= ceiling:
            raise ValueError(f"{name} must be in [1, {ceiling}] for a small smoke test")
    if args.first_row < 0 or args.record_bytes not in (160, 161, 162):
        raise ValueError("Use a nonnegative first_row and a 160/161/162-byte fixed record stride")
    if args.max_bytes < args.record_bytes:
        raise ValueError("max_bytes cannot hold even one declared source record")
    for name in ("temperature_k", "pressure_atm", "path_length_cm", "step", "window_halfwidth"):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError(f"{name} must be finite and positive for a nonzero smoke")
    if not np.isfinite(args.mole_fraction) or not 0 < args.mole_fraction <= 1:
        raise ValueError("mole_fraction must be in (0, 1] for a nonzero smoke")
    if args.auto_window:
        if args.start is not None or args.end is not None:
            raise ValueError("Choose --auto-window or explicit --start/--end, not both")
    elif args.start is None or args.end is None:
        raise ValueError("Provide --auto-window or both --start and --end (inclusive)")
    if not args.expected_device_name.strip():
        raise ValueError("expected_device_name must be explicit")
    if not os.environ.get("GAAS_OCL_DEVICE") or os.environ.get("GAAS_OCL_DEVICE_TYPE") != "GPU":
        raise ValueError("Use the outer device-selecting launcher: explicit GAAS_OCL_DEVICE and GAAS_OCL_DEVICE_TYPE=GPU are required")


def smoke_grid(table, args):
    seed = None
    if args.auto_window:
        shifted = table.columns["vo"] + table.columns["pshift"] * args.pressure_atm * (1. - args.mole_fraction)
        possible = np.flatnonzero((table.columns["s_ref_ht"] > 0.) & (table.columns["vo"] > 0.) &
                                 np.isfinite(shifted) & (shifted > args.window_halfwidth))
        if possible.size == 0:
            raise IncompleteSmoke("No positive finite seed line in the bounded fragment; increase/change the explicitly reviewed range, not the database scan")
        index = int(possible[0])
        center = float(shifted[index])
        start, last = center - args.window_halfwidth, center + args.window_halfwidth
        seed = dict(line_id=int(table.line_ids[index]), unshifted_center=float(table.columns["vo"][index]),
                    shifted_center=center, selection="first positive-S_ref line within bounded fragment; window anchor only, not top-N")
    else:
        start, last = float(args.start), float(args.end)
    if not np.isfinite(start) or not np.isfinite(last) or start < 0 or last <= start:
        raise ValueError("Smoke grid bounds must be finite, nonnegative and increasing")
    intervals = (last - start) / args.step
    if not np.isfinite(intervals) or intervals > args.max_grid_points - 1:
        raise ValueError("Requested grid exceeds max_grid_points before allocation")
    rounded = int(round(intervals))
    if rounded < 1 or not np.isclose(intervals, rounded, atol=1.e-7, rtol=0.):
        raise ValueError("Inclusive smoke window width must be an integer multiple of step")
    count = rounded + 1
    end_exclusive = start + count * args.step
    grid = canonical_wavenumber_grid(start, end_exclusive, args.step)
    if grid.size != count:
        raise ValueError("Actual grid count differs from the declared inclusive smoke grid")
    request = dict(start=start, end=end_exclusive, step=float(args.step))
    description = dict(request=request, requested_last=last, actual_first=float(grid[0]), actual_last=float(grid[-1]),
                       n_points=int(grid.size), grid=array_identity(grid), seed=seed,
                       scope="small fragment smoke window; not an E2, E3 or E4 experiment window")
    return request, grid, description


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_smoke(args):
    validate_request(args)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    case = {2: "CO2", 6: "CH4"}[args.molecule_id]
    record = dict(schema=1, scope="bounded real PAR fragment; not benchmark", case_id=case,
        timestamp_utc=datetime.now(timezone.utc).isoformat(), e0_complete=False, real_data_run=False,
        gpu_requested=True, gpu_executed=False, cpu_smoke_passed=False, gpu_smoke_gate_passed=False,
        database_complete=False, top_n_selection=False, threshold=THRESHOLD, checks=[],
        request={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        support="center-25 < grid <= center+25 cm^-1", expected_device_name=args.expected_device_name,
        device_environment={key: os.getenv(key) for key in ("GAAS_OCL_DEVICE", "GAAS_OCL_DEVICE_TYPE", "GAAS_OCL_FINITE_MATH_ONLY", "GAAS_OCL_EXTRA_BUILD_OPTIONS", "PYOPENCL_BUILD_OPTIONS")},
        pending=["Separate real GPU fixture gate", "Other molecule real smoke", "Independent evidence review and final artifact/freeze gate"])
    try:
        record.update(versions=versions(), checkout=source_checkout(), sources=source_identity(),
                      smoke_script=file_identity(__file__), oracle_script=file_identity(Path(__file__).with_name("e0_acceptance.py")))
        if not record["checkout"].get("commit") or record["checkout"].get("status_porcelain") != "":
            raise ValueError("Source checkout must be a verifiably clean commit before real-data execution")
        if args.expected_source_bytes is not None and args.par.stat().st_size != args.expected_source_bytes:
            raise ValueError("Source size differs from the historical metadata hint; review the explicit offset before proceeding")
        read_started = time.perf_counter()
        record["real_data_run"] = True
        table = load_parsed_par(args.par, molecule_id=args.molecule_id, first_row=args.first_row,
            record_bytes=args.record_bytes, max_records=args.max_records, max_bytes=args.max_bytes,
            require_complete=False)
        record["fragment_read_parse_wall_s"] = time.perf_counter() - read_started
        record["source"] = table.provenance
        record["parsed_input_identity"] = table.identity
        parsed_path = output / (case + "_parsed_input.npz")
        np.savez(parsed_path, line_ids=table.line_ids, **table.columns)
        record["parsed_input_file"] = file_identity(parsed_path)
        if not len(table):
            raise IncompleteSmoke("No matching molecule rows within the explicit range/budgets; no further source scanning was attempted")
        if len(table) != table.provenance["rows_scanned"]:
            raise IncompleteSmoke("The bounded fragment contains other molecule IDs; verify this source/offset before treating it as the requested molecule smoke")
        grid_request, grid, grid_description = smoke_grid(table, args)
        record["grid"] = grid_description
        state = dict(temperature_k=args.temperature_k, pressure_atm=args.pressure_atm,
                     mole_fraction=args.mole_fraction, path_length_cm=args.path_length_cm)
        record["physical_conditions"] = dict(**state, molecule_id=args.molecule_id, tips_version=2021,
            isotope_mode="all_sum", wing_mode="absolute", wing_abs_cm=25.,
            selection="all conservative-support overlaps within bounded source fragment; no truncation or top-N")
        bind_start = time.perf_counter()
        provider = bind_partition_provider(tips_version=2021)
        record["provider_binding_wall_s"] = time.perf_counter() - bind_start
        prepared = prepare_parsed(table, **state, start=grid_request["start"], end=grid_request["end"],
            partition_provider=provider, wing_mode="absolute", wing_abs_cm=25.)
        record["physical_preparation"] = prepared.metadata
        count = prepared.features.shape[0]
        if count == 0:
            raise IncompleteSmoke("No window-overlapping lines within the explicit fragment/budgets; this is incomplete, not a numerical pass")
        if count > args.max_selected_lines:
            raise IncompleteSmoke("Selected lines exceed max_selected_lines; no silent prefix truncation was performed")
        if count * grid.size > MAX_ORACLE_PAIRS:
            raise IncompleteSmoke("Small-smoke oracle pair budget exceeded; reduce the explicitly selected fragment or window")
        active = np.searchsorted(grid, prepared.features[:, 1] + 25., side="right") > np.searchsorted(grid, prepared.features[:, 1] - 25., side="right")
        if not np.any(active & (prepared.features[:, 0] > 0.)):
            raise IncompleteSmoke("No positive line overlaps any actual grid coordinate in the bounded fragment")
        input_path = output / (case + "_prepared_input.npz")
        np.savez(input_path, features=prepared.features, line_ids=prepared.line_ids, grid=grid)
        record["prepared_input_file"] = file_identity(input_path)
        record["features_identity"] = array_identity(prepared.features)
        record["selected_line_ids_identity"] = array_identity(prepared.line_ids)
        options = dict(**grid_request, wing_mode="absolute", wing_abs_cm=25.)
        cpu = compute_prepared(prepared.features, backend="cpu", **options)
        oracle = independent_reference(prepared.features, grid)
        if not np.all(np.isfinite(oracle)) or np.max(np.abs(oracle)) <= 0.:
            raise IncompleteSmoke("Reference is nonfinite or zero; this is not a passing physical smoke")
        oracle_path = output / (case + "_oracle.npz")
        np.savez(oracle_path, grid=grid, tau=oracle, line_ids=prepared.line_ids)
        record["oracle_file"] = file_identity(oracle_path)
        error = peak_error(cpu.values, oracle)
        cpu_pass = bool(np.array_equal(cpu.grid, grid) and np.max(np.abs(cpu.values)) > 0. and error <= THRESHOLD)
        record["checks"].append(dict(case_id=case, method="cpu", ref_id="independent_wofz_fsum", metric="E_peak",
            value=error, passed=cpu_pass, device=None, actual_backend=cpu.metadata["actual_backend"],
            features=cpu.metadata["features"], line_ids=record["selected_line_ids_identity"], files=save_result(output, case, "cpu", cpu)))
        if not cpu_pass:
            raise AssertionError(f"CPU/oracle E_peak={error} or coordinate/nonzero gate failed")
        record["cpu_smoke_passed"] = True
        for backend in ("gpu-atomic", "gpu-block"):
            result = compute_prepared(prepared.features, backend=backend, **options)
            device = result.metadata.get("device", {})
            if result.metadata.get("execution") == "computed" and device.get("type") == "GPU":
                record["gpu_executed"] = True
            error = peak_error(result.values, cpu.values)
            expected_backend = "opencl_transient_" + backend.removeprefix("gpu-")
            passed = bool(np.array_equal(result.grid, cpu.grid) and np.max(np.abs(result.values)) > 0. and
                error <= THRESHOLD and result.metadata.get("execution") == "computed" and
                device.get("type") == "GPU" and device.get("name") == args.expected_device_name and
                result.metadata.get("actual_backend") == expected_backend and
                result.metadata.get("features") == record["features_identity"])
            record["checks"].append(dict(case_id=case, method=backend, ref_id="cpu_neumaier", metric="E_peak",
                value=error, passed=passed, device=device, actual_backend=result.metadata.get("actual_backend"),
                build_options=result.metadata.get("build_options"), features=result.metadata.get("features"),
                line_ids=record["selected_line_ids_identity"], files=save_result(output, case, backend, result)))
            if not passed:
                raise AssertionError(f"{backend}: device/backend/input/grid/nonzero or E_peak <= {THRESHOLD} gate failed (E_peak={error})")
        final_checkout = source_checkout()
        final_sources = source_identity()
        record["checkout_after"] = final_checkout
        record["sources_unchanged"] = final_sources == record["sources"]
        if final_checkout != record["checkout"] or not record["sources_unchanged"]:
            raise RuntimeError("Candidate source identity changed during the smoke; preserve outputs but do not count a pass")
        record.update(status="real_smoke_passed_e0_pending", gpu_smoke_gate_passed=True)
    except IncompleteSmoke as error:
        record.update(status="incomplete", error=dict(type=type(error).__name__, message=str(error)))
    except Exception as error:
        record.update(status="failed", error=dict(type=type(error).__name__, message=str(error)))
    finally:
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
        (output / "pip-freeze.txt").write_text(freeze.stdout, encoding="utf-8")
        record["pip_freeze_exit_code"] = freeze.returncode
        if freeze.returncode:
            record["pip_freeze_error"] = freeze.stderr
        _write_json(output / "report.json", record)
    return record


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--run", action="store_true", help="Explicitly read the real path and execute CPU and both GPU backends")
    result.add_argument("--par", type=Path, required=True)
    result.add_argument("--molecule-id", type=int, choices=(2, 6), required=True)
    result.add_argument("--first-row", type=int, required=True, help="Zero-based source row from reviewed historical metadata")
    result.add_argument("--record-bytes", type=int, default=161)
    result.add_argument("--max-records", type=int, default=1024)
    result.add_argument("--max-bytes", type=int, default=164864)
    result.add_argument("--max-selected-lines", type=int, default=1024)
    result.add_argument("--max-grid-points", type=int, default=10001)
    result.add_argument("--expected-source-bytes", type=int)
    result.add_argument("--source-offset-note", default="user-supplied source offset; not re-discovered by scanning")
    result.add_argument("--auto-window", action="store_true")
    result.add_argument("--window-halfwidth", type=float, default=.5)
    result.add_argument("--start", type=float, help="Explicit first smoke grid coordinate")
    result.add_argument("--end", type=float, help="Explicit last smoke grid coordinate (inclusive)")
    result.add_argument("--step", type=float, default=.01)
    for name in ("temperature-k", "pressure-atm", "mole-fraction", "path-length-cm"):
        result.add_argument("--" + name, type=float, required=True)
    result.add_argument("--expected-device-name", required=True)
    result.add_argument("--output", type=Path, required=True, help="New output directory; never overwrite a prior run")
    return result


def main(argv=None):
    arguments = parser()
    args = arguments.parse_args(argv)
    try:
        validate_request(args)
    except ValueError as error:
        arguments.error(str(error))
    record = run_smoke(args)
    print(json.dumps(dict(status=record["status"], e0_complete=False,
                         report=str(args.output.resolve() / "report.json"))))
    return 0 if record["status"] == "real_smoke_passed_e0_pending" else 1


if __name__ == "__main__":
    raise SystemExit(main())
