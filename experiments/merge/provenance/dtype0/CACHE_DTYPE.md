# Matched precision check for the mixed attention intervention

Added after the three CACHE.md BF16 mixed-input runs. All tests passed
the declared .005 relative L2 criterion. Requiring .002 for the dense
comparison left none of the 16 write-and-read settings eligible across
all three processes. Keep that result and all original comparisons.

* Regenerate the fixed Gaussian BF16 inputs with the exact same seeds,
  disjoint page tables and query slices. Compare the errors on both Git
  paths with the originally logged errors. Repeat both paths in FP16 using
  the BF16 **values**. Assert exact conversion of all query, key, value and
  cache values, including the pre-existing layouts. Keep scale and integer
  parameters unchanged. Do not resample unmatched FP16 Gaussians.
* Compare with the original FP32 dense reference and a second FP64 dense
  reference over the same tensors. Record the discrepancy when casting
  only the reference to each output dtype. Check the gap between this
  conversion and actual outputs and the difference between old and new.
  This is descriptive. The difference of two relative errors does not
  estimate a specific component of arithmetic error.
* Reuse the unmodified CACHE.md 16-input benchmark, 31 paired graph
  repetitions, two preparations and three fresh processes in FP16 with the
  same attention/update paths, upper-bound control and V restoration.
  Do not re-time BF16. Recheck the signed change, launch control and
  V-layout contrasts using a .002 reference criterion in FP16. Exclude
  any contrast whose arms fail reference or parent agreement in any process.
  Write-only checks use exact slot verification. Preserve full precision
  and both thresholds for comparison. Process 0 is the screen, 1 and 2
  supply the intervals. Do not silently substitute these observations for
  the BF16 results or extrapolate to the underlying PR's prevalence.
  The measurement histories and graph ordering may differ between the
  runs. No claim that dtype is the only change in device execution.
