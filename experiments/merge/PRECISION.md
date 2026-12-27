# Matched-value correction to CACHE_DTYPE.md

The first smoke test at 03:37 UTC failed the BF16 → FP16 → BF16 query
identity assertion before any timed calls. See attempts/cache_precision.*
and provenance/dtype0. The premise of lossless conversion is false near
zero. This amendment precedes all measurements of this additional panel.

* Retain the original tensors, also form a pair at the exact same values.
  Starting from each original BF16 tensor, round to FP16, then back to
  BF16. Verify equality of the resulting pair in FP16. Any input changed
  by these conversions must have magnitude below 2^−17 and change by
  at most half of the FP16 subnormal step (2^−25). Reject nonfinite values.
  Include both paged layouts and check against their oriented copies.
  Count only query, key_cache and value_cache as independent draws. Other
  arrays are permutations or subsets. Report full buffer counts including
  unreferenced pages. The maximum and relative L2 changes in the FP64
  dense outputs refer to the actual logical inputs only.
* Run the untimed accuracy test three times on each setting. Use the
  original BF16 tensors to reproduce earlier checks. Use the projected
  BF16 tensors and FP16 tensors for the matched-value comparison, including
  exact equality of the two FP32 references. Columns common_* and common2*
  refer to this pair. Unprefixed scores are for the original BF16 values
  or the timed FP16 values respectively. The dense reference itself is
  assessed against an FP64 calculation for each set of values.
* Retain the original BF16 timings, and time only the FP16 panel as
  specified. Do not treat the two timing runs as changing dtype only.
  The main target is sensitivity of the within-precision regression
  classification to a stricter agreement criterion. All other design
  choices including the seeds, schedules and thresholds remain unchanged.
