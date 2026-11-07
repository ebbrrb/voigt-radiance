"""Prepared-Voigt application candidate; importing this package does not load OpenCL."""
__version__ = "0.1.0"

from .raw import SpectrumResult, compute_prepared
from .radiance import multilayer_radiance
from .physical import prepare_par, compute_par, PhysicalPreparation

__all__ = ["SpectrumResult", "compute_prepared", "multilayer_radiance", "prepare_par", "compute_par", "PhysicalPreparation", "__version__"]
