# Changelog

## 0.2.0

- Added named `gpu-atomic` and `gpu-block` backends. The default is
  `gpu-atomic`. Existing `atomic` and `block` aliases still work.
- Added a process-local GPU context/program cache, `clear_cache()`, and separate
  startup, compute and inclusive public-call timings.
- Added immutable parsed-line input, original source row identifiers and
  reusable partition-function providers for in-memory physical preparation.
- Added user-supplied CO₂ and CH₄ input examples, native-device validation
  tools, and CPU-only regression tests.
- Removed the experimental split backend.

The public source tree adds distribution documentation and corrects collection
of sibling test modules in the installed-wheel CI runner. The numerical
package is identical to the frozen 0.2.0 implementation.
