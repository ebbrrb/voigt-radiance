"""Installed prepared-spectrum command; explicit methods and unit metadata."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

from . import __version__
from .coordinates import UNITS, regular_axis, compute_on_axis, convert_coordinates, convert_spectrum
from .radiance import transmittance, layer_radiance, absorption_coefficient
from .raw import compute_prepared, validate_features, FIELDS, BACKEND_CHOICES
from .resources import toy_features, file_identity, array_identity


def parser():
    result = argparse.ArgumentParser(description="Prepared full-Voigt optical depth, transmission and single-layer LTE radiance")
    result.add_argument("--version", action="version", version=__version__)
    source = result.add_mutually_exclusive_group()
    source.add_argument("--toy", action="store_true", help="Use packaged synthetic prepared lines (also the default)")
    source.add_argument("--input", type=Path, help="Prepared JSON with features, or CSV with the four named raw fields")
    source.add_argument("--par", type=Path, help="Local 160-byte HITRAN/HITEMP PAR; requires physical state options and the physical extra")
    result.add_argument("--molecule-id", type=int, help="HITRAN molecule number for --par")
    result.add_argument("--pressure-atm", type=float, help="Total pressure for physical preparation")
    result.add_argument("--mole-fraction", type=float, help="Absorber fraction; remainder is air")
    result.add_argument("--physical-path-length-cm", type=float, help="Path used to form physical optical depth")
    result.add_argument("--isotope-mode", choices=("single", "all_sum"), default="all_sum")
    result.add_argument("--target-isotope", type=int, default=1)
    result.add_argument("--tips-version", type=int, default=2021)
    result.add_argument("--backend", choices=BACKEND_CHOICES, default="gpu-atomic",
                        help="Default: gpu-atomic; CPU-only use requires --backend cpu")
    result.add_argument("--workers", type=int, default=1)
    result.add_argument("--axis-unit", choices=UNITS, default="cm-1", help="Unit of the uniform requested start/end/step; um and Hz requests use direct CPU")
    result.add_argument("--output-unit", choices=UNITS, help="Reparameterize the computed points into this unit and sort ascending; no interpolation")
    for name in ("start", "end", "step"):
        result.add_argument("--" + name, type=float)
    result.add_argument("--wing-mode", choices=("relative", "absolute", "hybrid"), default="relative")
    result.add_argument("--wing-halfwidth-mult", type=float, default=50.)
    result.add_argument("--wing-abs-cm", type=float, default=50.)
    result.add_argument("--temperature-k", type=float, default=296., help="Gas temperature for radiance only; prepared lines are not rescaled")
    background = result.add_mutually_exclusive_group()
    background.add_argument("--background-temperature-k", type=float)
    background.add_argument("--background-radiance", type=float, help="Constant incident radiance per cm^-1")
    background.add_argument("--background-file", type=Path, help="JSON containing wavenumber_cm and radiance_per_cm1 arrays on the exact computed physical grid")
    result.add_argument("--path-length-cm", type=float, help="Positive L for kappa=tau/L only; does not rescale the prepared tau")
    result.add_argument("--output", type=Path, default=Path("spectrum.csv"))
    return result


def _input(args):
    if args.input is None:
        features, config = toy_features()
        return features, config, {"type": "packaged_synthetic_toy", "scope": config["scope"]}
    if args.input.suffix.lower() == ".json":
        config = json.loads(args.input.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or "features" not in config:
            raise ValueError("Input JSON must contain a features array")
        features = config["features"]
    elif args.input.suffix.lower() == ".csv":
        records = np.genfromtxt(args.input, delimiter=",", names=True, dtype=np.float64, encoding="utf-8")
        if records.dtype.names != FIELDS:
            raise ValueError("CSV header must be " + ",".join(FIELDS))
        features, config = np.atleast_1d(records), {}
    else:
        raise ValueError("Prepared input must be .json or .csv")
    return validate_features(features), config, {"type": "user_prepared_input", **file_identity(args.input)}


def run(args):
    started = time.perf_counter()
    features, config, input_info = (None, {}, {}) if args.par is not None else _input(args)
    defaults = config.get("grid", {}) if args.axis_unit == "cm-1" else {}
    bounds = {name: getattr(args, name) if getattr(args, name) is not None else defaults.get(name)
              for name in ("start", "end", "step")}
    if any(value is None for value in bounds.values()):
        raise ValueError("Provide --start, --end and --step in --axis-unit (toy/JSON defaults are cm-1 only)")
    requested_axis = regular_axis(**bounds, unit=args.axis_unit)
    wing = dict(wing_mode=args.wing_mode, wing_halfwidth_mult=args.wing_halfwidth_mult, wing_abs_cm=args.wing_abs_cm)
    if args.par is not None:
        if args.axis_unit != "cm-1":
            raise ValueError("PAR CLI uses a cm-1 computation grid; --output-unit converts the same physical points")
        physical = {name: getattr(args, name) for name in ("molecule_id", "pressure_atm", "mole_fraction", "physical_path_length_cm")}
        if any(value is None for value in physical.values()):
            raise ValueError("--par requires --molecule-id --pressure-atm --mole-fraction --physical-path-length-cm")
        from .physical import compute_par
        spectrum = compute_par(args.par, **bounds, molecule_id=args.molecule_id,
            temperature_k=args.temperature_k, pressure_atm=args.pressure_atm,
            mole_fraction=args.mole_fraction, path_length_cm=args.physical_path_length_cm,
            isotope_mode=args.isotope_mode, target_isotope=args.target_isotope,
            tips_version=args.tips_version, backend=args.backend, workers=args.workers, **wing)
        input_info = {"type": "local_PAR_physical_input", **spectrum.metadata["physical_preparation"]["source"]}
    elif args.axis_unit == "cm-1":
        spectrum = compute_prepared(features, **bounds, backend=args.backend, workers=args.workers, **wing)
    else:
        if args.backend != "cpu":
            raise ValueError("Uniform um/Hz target grids require --backend cpu; for GPU use a cm-1 grid and --output-unit um or Hz (no interpolation)")
        spectrum = compute_on_axis(features, requested_axis, unit=args.axis_unit, workers=args.workers, **wing)
    physical_axis = convert_coordinates(spectrum.grid, args.axis_unit, "cm-1")
    bg = args.background_radiance
    background_identity = None
    if args.background_file is not None:
        doc = json.loads(args.background_file.read_text(encoding="utf-8"))
        if not np.array_equal(np.asarray(doc["wavenumber_cm"], dtype=np.float64), physical_axis):
            raise ValueError("Background wavenumber_cm must match the actual physical grid exactly, including point order")
        bg = doc["radiance_per_cm1"]
        background_identity = file_identity(args.background_file)
    tau = spectrum.values
    fields = {"optical_depth": tau, "transmittance": transmittance(tau),
              "radiance": layer_radiance(physical_axis, tau, args.temperature_k,
                  background_temperature_k=args.background_temperature_k, background_radiance=bg)}
    if args.path_length_cm is not None:
        fields["absorption_coefficient_cm-1"] = absorption_coefficient(tau, args.path_length_cm)
    output_unit = args.output_unit or args.axis_unit
    columns = []
    axis_out = None
    for name, values in fields.items():
        axis_out, converted = convert_spectrum(spectrum.grid, values, from_unit=args.axis_unit,
            to_unit=output_unit, density=False, sort=True)
        if name == "radiance":
            # Radiance above is always per physical cm^-1, regardless of the request unit.
            radiance_axis, converted = convert_spectrum(physical_axis, values,
                from_unit="cm-1", to_unit=output_unit, density=True, sort=True)
            if not np.allclose(radiance_axis, axis_out, rtol=8*np.finfo(float).eps, atol=0.):
                raise RuntimeError("Radiance and scalar output coordinate conversion disagree")
        columns.append(converted)
    metadata = dict(schema=1, package_version=__version__, input=input_info, computation=spectrum.metadata,
        coordinate_request={**bounds, "unit": args.axis_unit, "interval": "[start,end)", "actual_axis": array_identity(spectrum.grid)},
        output={"unit": output_unit, "sort": "increasing", "interpolation": "none",
                "axis": array_identity(axis_out), "radiance_unit": f"W m^-2 sr^-1 per {output_unit}",
                "scalar_fields": "tau, transmittance and kappa do not acquire a spectral Jacobian"},
        slab={"temperature_k": args.temperature_k, "background_temperature_k": args.background_temperature_k,
              "background_radiance_per_cm1": args.background_radiance, "background_file": background_identity,
              "path_length_cm_for_kappa_only": args.path_length_cm, "model": "uniform isothermal LTE; no scattering"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.output, np.column_stack([axis_out, *columns]), delimiter=",", fmt="%.17g",
               header=",".join(["coordinate_" + output_unit, *fields]), comments="")
    metadata["output"]["file"] = file_identity(args.output)
    metadata["cli_wall_before_metadata_write_s"] = time.perf_counter() - started
    metadata_path = args.output.with_suffix(args.output.suffix + ".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"output": str(args.output.resolve()), "metadata": str(metadata_path.resolve()),
            "points": int(axis_out.size), "backend": spectrum.metadata["actual_backend"]}


def main(argv=None):
    arguments = parser().parse_args(argv)
    try:
        result = run(arguments)
    except Exception as exc:
        print(f"voigt-radiance: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    print(json.dumps(result))


if __name__ == "__main__":
    main()
