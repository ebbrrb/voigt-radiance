"""Synthetic example: no external database or measured spectrum."""
import json
from importlib.resources import files
from voigt_radiance import compute_prepared

def main():
    fixture = json.loads(files("voigt_radiance").joinpath("data/toy.json").read_text())
    result = compute_prepared(fixture["features"], backend="cpu", **fixture["grid"])
    print({"points": result.grid.size, "scope": fixture["scope"]})

if __name__ == "__main__":
    main()
