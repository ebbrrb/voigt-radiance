# voigt-radiance

A local source candidate for finite-support Voigt spectra, physical preparation and multilayer LTE radiance. The name and packaging are independent of the original GAAS authors; inherited code and notices are attributed below.
It evaluates prepared, finite-support full-Voigt lines on serial CPU, spawned
CPU processes, or an explicit OpenCL GPU (atomic, block or block_split). It also
provides local PAR physical preparation, transmission, absorption coefficient,
and single-layer or ordered multilayer isothermal LTE radiance.

Install a built wheel with `python -m pip install voigt_radiance-0.1.0-py3-none-any.whl`.
Install `pyopencl` as well for GPU execution; an OpenCL GPU driver is required.
No checkout directory, PYTHONPATH, or writable site-packages is needed at runtime.

One-command synthetic example, including transmission, radiance and wavelength output:

```powershell
voigt-radiance --toy --backend cpu --workers 2 --temperature-k 296 --background-temperature-k 280 --path-length-cm 10 --output-unit um --output "toy spectrum.csv"
```

`python -m voigt_radiance` accepts the same arguments. Each run writes a float64
round-trip CSV and a `.csv.metadata.json` sidecar containing actual coordinates,
source/input/output hashes, support, method, device/build or CPU process details.
Explicit GPU errors terminate with a nonzero status; they never silently fall
back to CPU. Empty line input is labelled `empty_input`, not a GPU execution.

## Inputs and physical scope

The four fields are `integratedArea,transWavenum,gammaD,gamma0` in that order.
Areas are **integrated optical-depth areas**, in cm^-1; line center and both
HWHMs are in cm^-1. `gammaD` must be positive; area and `gamma0` nonnegative.
JSON input has a `features` array and optional cm^-1 `grid` with `start,end,step`;
CSV input uses the exact four-field header and requires grid arguments.
The packaged toy is synthetic and conveys no database or experimental provenance.

The literal support is `center-radius < actual_wavenumber <= center+radius`.
Relative radius is the multiplier times max(Gaussian HWHM, Lorentz HWHM);
absolute uses `--wing-abs-cm`; hybrid uses their maximum. No renormalization,
weak-line omission, extra far-wing approximation, ML or certified shortcut is used.
CPU uses SciPy's complete Voigt profile and Neumaier accumulation in input line
order. Processes own disjoint output intervals and retain the same per-point order.

Prepared features already encode the sample's optical depth. `--temperature-k`
affects **radiance only**, and `--path-length-cm` only computes `kappa=tau/L`.
Neither option prepares or rescales line strengths, broadening, concentration or
optical depth. A transparent slab is tau=0; kappa from tau/L still requires L>0.
For physical input install the `physical` extra (`hitran-api`). `prepare_par`
and `compute_par` read local strict 160-byte HITRAN/HITEMP records, query an
explicit TIPS version (2021 by default), use isotope-specific masses and
partition ratios, and apply the air pressure shift before support-aware line
selection. They reuse the current research HAPI preparation sources, not the
older single-isotope application copy. The database's natural abundance is
already in line intensity and is not multiplied again. Explicit custom isotope
fractions use fraction/database-abundance scaling. The broadener is air+self,
with n_air as the standard PAR fallback for missing n_self. Temperature scaling
and Doppler widths use the unshifted center. No continuum or line mixing is
included. Input hashes identify local files and do not authenticate provenance.

```powershell
voigt-radiance --par "CO.par" --molecule-id 5 --temperature-k 900 --pressure-atm 1 --mole-fraction 0.03 --physical-path-length-cm 10 --start 2100 --end 2101 --step 0.001 --wing-mode absolute --wing-abs-cm 25 --backend block_split --output-unit um --output "physical spectrum.csv"
```

The PAR CLI computes on a cm^-1 grid and can convert its output points to um/Hz.
Obtain source files from [HITRAN](https://hitran.org/lbl/) or
[HITEMP](https://hitran.org/hitemp/) under their account/data-access conditions.
No raw database is bundled. The source distribution's
`tools/local_line_source.py` streams a local SHA-256 or downloads an explicitly
supplied public HTTPS HITRAN URL without replacing existing files. Account
downloads use the portal; no account credentials are stored by this helper.
A locally computed hash and matching row count do not authenticate a source.

```powershell
python tools/local_line_source.py "CO.par" --checksum-source "local identity only"
```

FTS/ILS, persistent GPU execution and older application entrypoints remain
outside this package's delivery scope.

Radiance is `I_bg exp(-tau) + B(T) [-expm1(-tau)]` in W m^-2 sr^-1 per cm^-1.
Background is zero by default, a blackbody temperature, a constant radiance,
or a JSON file with `wavenumber_cm` and `radiance_per_cm1` arrays. A background
file must use the actual computed physical coordinates and point order exactly.
The calculation assumes one uniform isothermal LTE layer without scattering;
it does not validate the physical accuracy of the supplied optical depth.

`multilayer_radiance(axis, tau_layers, temperature_layers_k, ...)` composes a
shared axis in background-to-observer order. Both inputs may be one-pass
generators; no N-by-M optical-depth copy is made. Each physical layer's source
chunks must be accumulated into one tau first. Empty layers return the
background. The current revision's `compose_completed_layers` adapter enforces
complete source sequences and reports radiance composition separately from the
existing source-to-transmission timer.

```python
from voigt_radiance import multilayer_radiance
intensity = multilayer_radiance(axis_cm1, (tau for tau in layer_optical_depths),
                              iter([900., 600., 296.]),
                              background_temperature_k=280.)
```

## Coordinates

`--start --end --step` construct the increasing affine float64 grid in `[start,end)`.
The end is excluded using actual rounded coordinates, with no endpoint snapping.
`--axis-unit` accepts `cm-1`, `um` (vacuum), and `Hz`. CPU evaluates uniform or
explicit target axes directly, including uniform wavelength axes whose physical
wavenumbers are nonuniform. GPU evaluates the canonical uniform cm^-1 axis.

`--output-unit um` or `Hz` converts the **same physical points** and sorts all
columns together. It performs no interpolation: a uniform cm^-1 GPU spectrum
becomes a nonuniform wavelength spectrum. Uniform um/Hz target requests use CPU;
the CLI rejects such requests for GPU explicitly. Scalar tau/transmission/kappa
are unchanged by reparameterization; spectral radiance uses the absolute density
Jacobian. Uniform-coordinate steps are never silently substituted for one another.

```powershell
voigt-radiance --toy --backend block --output-unit Hz --output "gpu spectrum.csv"
voigt-radiance --toy --axis-unit um --start 4.65 --end 4.654 --step 0.00001 --workers 2 --output "uniform wavelength.csv"
```

## Python interface and process timing

Use `compute_prepared` for canonical cm^-1 grids and `coordinates.compute_on_axis`
for direct CPU target points. `radiance.layer_radiance` and
`coordinates.convert_spectrum` are available independently. For spawned workers,
protect application entrypoints with `if __name__ == '__main__':` on Windows.
`parallel.PreparedCPUPool` is a context manager for pool reuse. One-shot API time
includes startup/transfer; reused-pool timing reports startup separately. Worker
numerical-library threads are restricted to one. Small jobs may become slower.

## Build and provenance

From this directory run `python -m build`. The backend copies seven qualified
OpenCL files from the research checkout, preserving kernel arithmetic; it adapts
only the Python loader's unused plotting import and fixed build options/include
path handling. `_vendor/source_identity.json` records source and packaged hashes.
The source distribution contains those files and can build a wheel without the
research checkout. It also binds current research grid/window/line preparation
sources and extracts their strict PAR parser. Installed resources are verified
against this manifest. Compact split retains the 128 MiB partial and 512 MiB
explicit buffer limits and includes its `.cl` resource in wheel and sdist.

Third-party notices are in `_vendor/THIRD_PARTY_NOTICES.txt`; original kernel
licence headers remain intact. This candidate has not been publicly released.
A project-wide public release licence and full-application release are separate
deliverables; successful installation here does not imply either is complete.

The acceptance report records the tested platform, versions, capabilities and
limits. Do not extrapolate toy/GPU installation checks to the dissertation's
full validation matrices or to physical/experimental accuracy.


## Standalone source candidate (2026-11-01)

This reviewable source directory retains the frozen version 0.1.0 numerical code.
It has not been published and has no assigned public URL or DOI. Install from
this directory with `python -m pip install ".[test,physical]"`; GPU use additionally
requires the `gpu` extra and an appropriate device driver. Run the portable
synthetic regression subset with `python -m pytest tests -q` and the example with
`python examples/synthetic_voigt.py`. Tests generate their own synthetic inputs.

Checkout-only research-parity and application-driver tests are omitted from this
portable subset; the dissertation's local acceptance records cover those separately.
This archive contains no HITRAN/HITEMP data, real-spectrum arrays or measurement
archives. Obtain real databases independently under their provider's terms.
See `RELEASE_PREPARATION.json` for packaging provenance and test adaptations.


## Local candidate, 2 November 2026

The distribution is `voigt-radiance`, the import is `voigt_radiance`, and the
console command is `voigt-radiance`. Command-line options and numerical defaults
are unchanged. Existing `GAAS_OCL_*` device/build controls are retained because
they are part of the inherited implementation. No old `gaas-h` console command
or `gaas_h_delivery` import package is installed by this distribution.

This candidate is local only: no public repository, tag or DOI exists. Software
creator metadata in `CITATION.cff` awaits the author's confirmation before any
publication. Its draft metadata must not be treated as a completed citation.
The supplied workflow is prepared for a future repository; it has not run on
GitHub. A successful synthetic PoCL job would not verify real-PAR Linux inputs.

Run all shipped standalone CPU tests with `python -m pytest tests -q`.
The local dissertation checkout separately retains two research-parity tests,
application-driver tests and its complete research test inventory; these are
not extra independent tests to add to the shipped-suite result.
