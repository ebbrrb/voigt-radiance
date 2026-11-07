"""Shared user-run HITEMP example. The PAR file is supplied locally by the user."""
import argparse
import json
from pathlib import Path

import numpy as np

from voigt_radiance import __version__, compute_par
from voigt_radiance.raw import BACKEND_CHOICES
from voigt_radiance.resources import file_identity


def main(molecule, molecule_id, start, end, *, temperature_k, mole_fraction, path_length_cm, argv=None):
    parser = argparse.ArgumentParser(description=f"{molecule} HITEMP quick start; uses your local PAR and explicit TIPS-2021")
    parser.add_argument("par", type=Path, help="User-prepared small PAR excerpt with recorded provenance; the entire file is scanned")
    parser.add_argument("--backend", choices=BACKEND_CHOICES, default="gpu-atomic")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True, help="New .npz output file")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    metadata = output.with_suffix(".metadata.json")
    if output.suffix != ".npz":
        parser.error("--output must end in .npz")
    if output.exists() or metadata.exists():
        parser.error("Choose new output names; existing results are not overwritten")
    print("This example scans the entire supplied PAR. Use a small, documented excerpt for E0; it is not an E4 top-N selection.")
    result = compute_par(args.par, molecule_id=molecule_id, temperature_k=temperature_k,
        pressure_atm=1., mole_fraction=mole_fraction, path_length_cm=path_length_cm,
        start=start, end=end, step=.01, wing_mode="absolute", wing_abs_cm=25.,
        isotope_mode="all_sum", tips_version=2021, backend=args.backend, workers=args.workers)
    if result.metadata.get("execution") != "computed":
        raise ValueError("Physical smoke requires an actual computation, not an empty-input result")
    if args.backend != "cpu" and result.metadata.get("device", {}).get("type") != "GPU":
        raise ValueError("Requested GPU smoke did not execute on an actual GPU")
    if not result.metadata["physical_preparation"]["selected_rows"] or not np.any(result.values > 0.):
        raise ValueError("No nonzero spectrum: check molecule, file, and support-overlapping line coverage")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, grid=result.grid, tau=result.values, transmittance=np.exp(-result.values))
    record = dict(package_version=__version__, molecule=molecule, computation=result.metadata,
                  output=file_identity(output), scope="single physical smoke run; no accuracy or performance claim")
    metadata.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"molecule": molecule, "points": result.grid.size,
                      "selected_lines": result.metadata["physical_preparation"]["selected_rows"],
                      "actual_backend": result.metadata["actual_backend"], "output": str(output),
                      "metadata": str(metadata)}))

