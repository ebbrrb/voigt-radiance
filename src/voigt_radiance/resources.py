"""Installed-resource access and byte identities; no checkout path discovery."""
from importlib import resources
from pathlib import Path
import hashlib
import json
import numpy as np


def file_identity(path):
    source = Path(path).resolve()
    data = source.read_bytes()
    return dict(path=str(source), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def array_identity(values):
    value = np.ascontiguousarray(values)
    return dict(dtype=value.dtype.descr if value.dtype.names else value.dtype.str,
                shape=list(value.shape), bytes=value.nbytes,
                sha256=hashlib.sha256(value.tobytes()).hexdigest())


def source_identity():
    root = resources.files("voigt_radiance")
    provenance = json.loads(root.joinpath("_vendor/source_identity.json").read_text(encoding="utf-8"))
    installed = {}
    for record in provenance["files"]:
        resource = root.joinpath("_vendor", record.get("directory", "opencl"), record["name"])
        data = resource.read_bytes()
        actual = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        if actual != record["packaged"]:
            raise RuntimeError(f"Installed computation resource changed: {record['name']}")
        installed[record["name"]] = dict(resource=str(resource), **actual)
    for name in ("__init__.py", "raw.py", "gpu_runtime.py", "parsed.py", "cli.py", "resources.py", "parallel.py", "radiance.py", "coordinates.py", "physical.py"):
        item = root.joinpath(name)
        if item.is_file():
            data = item.read_bytes()
            installed[name] = dict(resource=str(item), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    return dict(provenance=provenance, installed=installed)


def toy_features():
    data = json.loads(resources.files("voigt_radiance").joinpath("data/toy.json").read_text(encoding="utf-8"))
    return np.asarray(data["features"], dtype=np.float64), data
