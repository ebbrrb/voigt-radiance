# voigt-radiance

Compute finite-support Voigt spectra and LTE radiance on a CPU or an
FP64-capable OpenCL GPU. Version 0.2.0 provides native line-parallel atomic
and point-parallel block accumulation, a SciPy CPU reference, physical
preparation of HITRAN-format transitions, and ordered multilayer radiance.

## Installation

Install from the extracted source tree with Python 3.10 or newer.

```sh
python -m pip install .
```

Add `.[gpu]` for PyOpenCL, `.[physical]` for HAPI/TIPS and `.[test]` for
pytest. The GPU driver must support double precision. The default backend is
`gpu-atomic`. Select `cpu` explicitly for CPU-only use. GPU calls report errors
if the requested device is unavailable.

## Run a synthetic spectrum

```sh
python examples/synthetic_voigt.py
python -m voigt_radiance --toy --backend cpu --output toy.csv
```

The fixture contains ten artificial transitions. The CLI writes a float64
spectrum and a JSON metadata sidecar. Use a fresh output filename for each run.

## Prepare physical transitions

Obtain the line data under the applicable
[HITRAN](https://hitran.org/lbl/) or [HITEMP](https://hitran.org/hitemp/)
access terms. Install the physical extra and supply a local, fixed-width PAR
excerpt with transitions covering the example window, including their wings.

```sh
python examples/co2_hitemp.py CO2_small_excerpt.par --backend cpu --output co2_cpu.npz
python examples/ch4_hitemp.py CH4_small_excerpt.par --backend cpu --output ch4_cpu.npz
```

The examples read and hash the entire supplied file. Each produces optical
depth and transmittance with a record of the input, selected-line count, units
and actual execution. Prepared inputs use the field order
`integratedArea, transWavenum, gammaD, gamma0`. Centres and Gaussian and Lorentz
half-widths are expressed in cm⁻¹. The area is integrated optical depth in cm⁻¹.

## Numerical conventions

- `start, end, step` define an increasing wavenumber grid with an excluded
  upper endpoint. A transition contributes at points satisfying
  `center - radius < point <= center + radius`.
- `cpu` evaluates the complete Voigt function with SciPy and compensated
  summation. `gpu-atomic` uses line-parallel accumulation. `gpu-block` assigns
  grid points to blocks and evaluates the full Faddeeva profile.
- `prepare_par` and `compute_par` support TIPS-based line intensities,
  air/self broadening and pressure shifts. For repeated calculations, parse
  once with `load_parsed_par`, bind a partition provider and call
  `prepare_parsed` or `compute_parsed`.
- `multilayer_radiance` accepts layers ordered from background to observer.
  The caller sums the optical-depth contributions within each layer first.

## Validation and build

```sh
python -m pip install ".[test,physical]"
python -m pytest tests -q
python -m pip install build
python -m build
```

The automated test suite uses artificial inputs and runs on CPU. Optional
device-specific checks are documented in `tools/e0_acceptance.py --help`.
The build verifies the hashes of the bundled native and physical resources.

The numerical implementation in `src/voigt_radiance/` is byte-for-byte
identical to scientific freeze `8176ec28fc2c8fddf62012a29690e04e55e20d94`.
The original wheel and source distribution carry the metadata captured at
that freeze. Their SHA-256 digests appear in [SHA256SUMS](SHA256SUMS).

## Credits and terms

The package builds on the [GAAS simulator](https://github.com/CharlieCallahan/GPU_Accelerated_Absorption_Sim)
by Charles S. Callahan and contributors. The upstream publication is
[Callahan et al., JQSRT 333, 109307](https://doi.org/10.1016/j.jqsrt.2024.109307).
The native kernels include the MIT Faddeeva implementation and a complex
square-root routine derived from FreeBSD. See [LICENSE](LICENSE) and the
[third-party notices](THIRD_PARTY_NOTICES.txt).
