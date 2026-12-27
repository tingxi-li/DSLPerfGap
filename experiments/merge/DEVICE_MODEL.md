# Matching model interventions on future GPUs

Use [the existing kernel and first model templates](DEVICES.md) and
[the kernel extension](DEVICE_REVIEW.md). Two additional model templates
keep the detailed first-site and full contrasts. Every column beginning
with gh200_ or rtx6000_ada_ is intentionally empty. This analysis adds
no runs or claims on those devices.

* [Additional models](results/tables/device_later_models.csv) contain
  the 314 planned settings in J–M, including inactive controls. Keys
  include the full setting from [the input frame](later_contexts.py),
  how clocks were taken, model identity, and SHA-256 digests of the
  recorded sources of requests. The listed source identifies a manifest
  or a deterministic generator. This key does not hash device-specific
  buffers, address alignment, generated code or model state. Validate
  each of those separately. Compare the same PR and first invocation.
  Preserve the distinction between a failed gate, unstable comparison,
  inactive change and a small effect.
* [Eight-call series](results/tables/device_sequences.csv) preserve
  all 324 contrast rows including order and duplicate-old checks.
  The identity includes the selected pair, input manifest for the
  model and the complete schedule of balanced rotations and arms. A
  contrast expressed as a fraction of the old baseline stays in those
  units, including order interaction and route comparisons. Freeze
  the same stratum labels and pair choices as on the A100. A fresh
  calibration of a mixture threshold on another device is a separate
  analysis. Keep both, and do not move these selected cases into a new
  workload discovery denominator.
* The planned-input keys permit comparison on common eligible
  measurements. Clock locking, numerical equivalence, launch geometry,
  choice of autotuned configurations and actual dispatch must be checked
  anew on each device. Report changes in availability and admission
  separately from differences on a shared workload. The current native
  kernels include architecture-specific choices and require porting.
