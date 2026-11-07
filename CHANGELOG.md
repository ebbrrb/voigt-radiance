# Local candidate changes

## 0.2.0 (unfrozen candidate, 2026-11-07)

- Remove the experimental split backend from the public API, CLI, bundled
  implementation, source manifest and CI. The exact 0.1.0 baseline remains at
  `pre-split-removal`.
- Name the remaining GPU backends `gpu-atomic` and `gpu-block`, retaining
  `atomic` and `block` aliases. Change the public default from `cpu` to
  `gpu-atomic`; CPU callers must now request it explicitly.
- Keep all remaining native OpenCL and physical computation resource bytes,
  arithmetic and precision options unchanged. Do not add context caching.
- Add CO2/CH4 HITEMP examples that require user-supplied local data, CPU-only
  contract checks and an opt-in actual-GPU fixture gate with full saved outputs.
- Correct the PoCL CI lane to test native kernels on an explicit OpenCL CPU
  without weakening the public API's actual-GPU requirement.
- Leave GPU/real-data acceptance, benchmark timing compliance and final release
  freeze pending. No public repository or DOI is assigned.

## 0.1.0 (2026-11-02)

Author-selected name voigt-radiance; import and console names updated.
Inherited notices and GAAS_OCL controls retained. Local candidate only.
