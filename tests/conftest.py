"""All shipped pytest tests are CPU-only; GPU acceptance is an explicit tool."""
import importlib.abc
import sys


class _CPUOnlyImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "pyopencl" or fullname.startswith("pyopencl.") or fullname.endswith(".GAASOpenCL"):
            raise RuntimeError("CPU-only test suite forbids OpenCL imports; use tools/e0_acceptance.py --gpu explicitly")
        return None


_guard = _CPUOnlyImports()
sys.meta_path.insert(0, _guard)


def pytest_sessionstart(session):
    if any(name == "pyopencl" or name.startswith("pyopencl.") for name in sys.modules):
        raise RuntimeError("OpenCL was already imported before the CPU-only test session")


def pytest_unconfigure(config):
    if _guard in sys.meta_path:
        sys.meta_path.remove(_guard)
