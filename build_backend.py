"""Build only from the included verified computational resources."""
from pathlib import Path
import hashlib
import json
from setuptools import build_meta as backend
ROOT = Path(__file__).resolve().parent
def verify():
    root = ROOT / "src/voigt_radiance/_vendor"
    manifest = json.loads((root / "source_identity.json").read_text(encoding="utf-8"))
    for item in manifest["files"]:
        data = (root / item.get("directory", "opencl") / item["name"]).read_bytes()
        actual = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        if actual != item["packaged"]:
            raise RuntimeError("Computational resource differs: " + item["name"])
def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    verify()
    return backend.build_wheel(wheel_directory, config_settings, metadata_directory)
def build_sdist(sdist_directory, config_settings=None):
    verify()
    return backend.build_sdist(sdist_directory, config_settings)
def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    verify()
    return backend.prepare_metadata_for_build_wheel(metadata_directory, config_settings)
get_requires_for_build_wheel = backend.get_requires_for_build_wheel
get_requires_for_build_sdist = backend.get_requires_for_build_sdist
