# Independent history arm

This is a fixed, **purposive** sample for mechanism replication and a fresh
test of the policies in COHORT.md. Upstream numbers were public when selecting
coverage. Some published examples already show slowdowns, e.g. FlagGems
[#6432](https://github.com/flagos-ai/FlagGems/pull/6432) for small FP32.
A100 results on these Git versions were unavailable to us at design time.
Commit hashes and design digests document local chronology only.

* From the first-parent history of [FlagGems](https://github.com/flagos-ai/FlagGems)
  through 49c2abff9d579b2cc5ef2c1c9bdad34caab06b0d, manually inspect titles,
  diffs and PRs mentioning efficiency or performance. Favor generic inference
  operators with an importable module, a comparator and a small interface.
  Include backend refactors, memory optimization and opt-in paths, also
  report a narrower subset without those four special cases in fg_design.py.
  No random sampling, corpus completeness or deployment frequency assumption.
* history.csv includes 38 merged PRs. Four exclusions before trying CUDA
  are recorded in fg_design.SKIP. The remaining 34 are attempts. The first
  parent is the old revision, the merge is the new one. Use their own original
  Python module and runtime imported through a namespace, with NVIDIA selected,
  torch dispatch interception, package-wide C++ registration and unrelated
  vendor overrides bypassed. Do not edit upstream kernels. #1972 calls the
  new optional optimized API against the previous normal API. #3564 uses the
  normal API in both revisions. Check all public outputs including in-place
  buffers and recurrent state. No conversion of incompatible outputs to make
  them pass. #2179 uses identical nonsymmetric initial state in both APIs.
* Freeze 13 rows per PR. Row zero is a development probe, rows 1–12 cover
  synthetic alternatives. Shape matches are partial and do not mean tests
  actually run by a maintainer. "dimensions" means the PR contains a matching
  shape, possibly just a test or a performance comparison against a third
  implementation. We only code the development match here. Do not treat all
  other rows as absent from the PR. "grid" means a configuration or memory
  measurement, "proxy" means our choice. Never pool these PRs with the
  released cohort to estimate a population rate.
* A correctness-only preflight may diagnose and repair our adapter errors.
  Retain failures, record changes, keep input designs and upstream versions
  fixed. Preflight is allowed to compile and warm caches. If the import, CUDA
  path, or call is unusable on all attempted inputs, keep the failure in the
  funnel and skip repeated identical failures. If the changes do not share a
  valid development case or grid, exclude from the primary rate. Continue
  measuring supported pairs to report partial evidence separately.
* Independently regenerate inputs from a shared seed per block. Require the
  old/new pair **and both** versus a PyTorch oracle to agree in 10 blocks.
  Exact shape and dtype, integers and FP8 bits exact, finite elementwise check
  |x-y| <= tol * (1+|y|), using 1e-4 FP32, .01 FP16 and .02 BF16. Check all
  elements, retain maximum discrepancies and exact equality separately.
  Avoid ambiguous ties and product overflow. Unique sort inputs are shifted
  permutations. These are input-specific checks, not functional proofs.
* The event timer, clock settings, 3 warmups, randomized 31 paired blocks,
  3 processes, 1.10 admission, 1.20 confirmed-harm rule, sensitivity checks,
  no-replacement budget policies and caveats follow COHORT.md. Setup, checking
  and cleanup count in marginal testing cost. Compilation/tuning can persist
  between processes. Treat strategies as fixed before these data, compare at
  identical additional input counts and evaluate wall-time ordering separately.
* Multiple PRs may share kernel families or runtime history. Report clustering,
  failures, and small samples rather than assume independent project draws.
