# voigt-radiance 0.2.0 candidate

Finite-support Voigt spectra, HITRAN/HITEMP physical preparation and single-layer
or ordered multilayer LTE radiance on CPU or OpenCL GPU. The package retains the
GAAS licence and Faddeeva notices. It is a local, unfrozen candidate: GPU E0
acceptance, real CO2/CH4 smoke tests and final release review are still required.
No public release URL or DOI has been assigned.

## Installation and backends

From this source directory:

```powershell
python -m pip install ".[test,physical]"
python -m pip install ".[gpu]"
```

The `physical` extra supplies HAPI; `gpu` supplies PyOpenCL. GPU execution also
requires an FP64-capable OpenCL GPU driver. Python import does not initialise
OpenCL. Runtime resources are loaded from the installed package.

| Backend | Behaviour |
|---|---|
| `cpu` | SciPy complete Voigt profile with Neumaier summation; optional spawned CPU workers |
| `gpu-atomic` | GAAS line-parallel native kernel with FP64 atomic accumulation; default |
| `gpu-block` | Native point-parallel kernel, 256 points per block, full Faddeeva profile |

`atomic` and `block` remain accepted aliases for the two GPU backends. **Version
0.2.0 changes the public default from 0.1.0's `cpu` to `gpu-atomic`.** CPU-only
calls must explicitly request `backend="cpu"` or `--backend cpu`. GPU failures
never fall back to CPU. Empty input is labelled `empty_input` and does not prove
that GPU execution works. There is no automatic backend selection.

## CO2 and CH4 quick starts

Obtain your own line lists from [HITEMP](https://hitran.org/hitemp/) or
[HITRAN](https://hitran.org/lbl/) under their access conditions; data are not
redistributed here. For an E0 smoke test supply a **small, user-prepared PAR
excerpt with recorded provenance** and lines whose shifted support overlaps the
chosen window. `prepare_par` scans, parses and hashes the **entire supplied
file**, even for a narrow requested window. Passing the complete CO2 database is
therefore a database-scale operation. These examples do not choose E4 top-N
lines and do not establish completeness of an excerpt.

```powershell
python examples/co2_hitemp.py "CO2_small_excerpt.par" --backend cpu --output "co2_cpu.npz"
python examples/ch4_hitemp.py "CH4_small_excerpt.par" --backend cpu --output "ch4_cpu.npz"
```

For a GPU smoke run, replace `cpu` with `gpu-atomic` or `gpu-block` and choose a
new output name. The CO2 example uses 2320-2330 cm^-1, 900 K, 1 atm, X=0.1 and
L=10 cm. CH4 uses 4250-4251 cm^-1, 296 K, 1 atm, X=0.01 and L=100 cm. Both use
0.01 cm^-1 spacing, absolute halfwidth 25 cm^-1, all isotopes, and TIPS-2021.
These are quick-start conditions, not the E3 measured-spectrum or E4 grid setup.

Each example writes grid, optical depth and transmittance arrays plus a JSON
sidecar with source identity, selected-line count, actual execution and device,
software metadata and units. It rejects an empty or zero spectrum. A real-data
smoke result is pending until the user runs it; synthetic PAR unit tests do not
replace it. Existing output files are not overwritten.

A CPU-only synthetic example is also available:

```powershell
python examples/synthetic_voigt.py
voigt-radiance --toy --backend cpu --workers 2 --output-unit um --output "toy.csv"
```

`python -m voigt_radiance` accepts the same CLI arguments. CLI output is a
float64 round-trip CSV with a `.csv.metadata.json` sidecar.

## E0 acceptance

```powershell
python -m pytest tests -q
python tools/e0_acceptance.py --output "e0-results/cpu"
```

The test suite and default acceptance command use synthetic inputs and CPU
only. The numerical checks compare against an independent literal-support,
SciPy `wofz` and `math.fsum` reference. To run the separate actual-GPU gate,
the user explicitly invokes:

```powershell
python tools/e0_acceptance.py --gpu --output "e0-results/gpu"
```

The gate requires each GPU output to satisfy
`E_peak = max(abs(tau - tau_cpu)) / max(abs(tau_cpu)) <= 1e-12`, saves full input,
reference and output arrays, and records actual device, build options, package
location/version, source identities and `pip freeze`. Choose a new output
directory for every run. Failure is reported with a nonzero exit status.
Passing this fixture gate does not freeze E0: real CO2/CH4 smoke runs, review and
a final commit/tag remain separate requirements.

The supplied CI workflow installs a wheel and runs CPU checks on Windows and
Ubuntu. Its separate PoCL lane exercises the same native kernels explicitly on
an OpenCL CPU device; it is not actual-GPU acceptance. No claim is made that the
new workflow has already run on GitHub.

## Physical and numerical scope

Prepared input fields are `integratedArea,transWavenum,gammaD,gamma0` in that
order. Area is integrated optical depth in cm^-1; centres and Gaussian/Lorentz
HWHMs are in cm^-1. Areas and Lorentz widths are nonnegative; Gaussian widths
are positive. The finite support is `center-radius < grid <= center+radius`.
Absolute, relative and hybrid support remain available; dissertation E0-E8
calls must explicitly use `wing_mode="absolute", wing_abs_cm=25.`.
No weak-line omission, fast-math or far-wing approximation is enabled.

`prepare_par` and `compute_par` read strict 160-byte PAR records. Physical
preparation uses explicit TIPS versions and isotope masses, air+self broadening
and pressure-shift-aware selection. Natural abundance already contained in
line intensity is not multiplied twice. Custom isotope fractions use
fraction/database-abundance scaling. Missing self-broadening temperature
exponents use the standard PAR n_air fallback. Line mixing, continuum, non-LTE
and instrument line shapes are outside this package's scope.

Prepared features already encode sample optical depth. For prepared CLI input,
`--temperature-k` affects radiance only, and `--path-length-cm` forms kappa=tau/L;
neither re-prepares line strengths, widths, mole fraction or optical depth.
`multilayer_radiance` combines completed optical-depth layers in
background-to-observer order. Each layer's source chunks must first be summed.

## Coordinates and timing limits

`start,end,step` define the increasing affine float64 grid in `[start,end)`.
The end is excluded without snapping. For an inclusive upper sample the caller
must choose a suitable end beyond it, as in the examples. `--output-unit um` or
`Hz` converts the same physical points without interpolation; radiance uses the
spectral-density Jacobian. Uniform wavelength or frequency target grids require
`--backend cpu`. All fields are sorted together in converted output.

The public GPU call currently creates an OpenCL context, queue and program on
every invocation. `compute_wall_s` includes validation, hashing and this setup;
`physical_end_to_end_wall_s` also includes file reading/parsing/hashing. These
fields are **not** the dissertation's startup-excluding `t_compute` and `t_e2e`.
No GPU context cache has been introduced. A benchmark must separately measure
and disclose reinitialisation costs or implement and validate caching before
E0 freeze. Do not relabel the current timers as compliant benchmark results.

`parallel.PreparedCPUPool` can reuse spawned CPU workers; protect the main
entrypoint on Windows. Worker numerical-library threads are limited to one.
Native block candidate storage has int32 indexing and can become large; E4/E6
need a documented common chunk policy for both GPU backends.

## Build, provenance and availability

Run `python -m build` to produce wheel and source archives. Included numerical
resources are checked against `_vendor/source_identity.json`; the remaining
native OpenCL and physical source bytes retain their 0.1.0 identities. Building
does not copy from the research checkout. `.gitattributes` disables newline
conversion so the resource manifest survives a checkout.

The exact 0.1.0 baseline is preserved by `pre-split-removal`; removed experimental
code remains available in that history. See `CHANGELOG.md` and
`RELEASE_PREPARATION.json` for the candidate changes. The MIT licence and
`_vendor/THIRD_PARTY_NOTICES.txt` remain intact. `CITATION.cff` is still a draft:
creator metadata and public repository/DOI require author confirmation.

No HITRAN/HITEMP line records or measured-spectrum arrays are bundled.
