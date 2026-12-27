# Recompute the operator and language-model examples

From a repository root with these records, or from the extracted
compact evidence archive, run

~~~bash
python3 -I -S experiments/merge/check_core.py
~~~

This eighth independent reader uses the Python 3.12 standard library.
It checks the examples on pages two and three of the
[short note](../../work/merge-findings.pdf) for the three changes below.
Each of the four groups of logs has three A100 runs.

- GroupNorm, Liger-Kernel #1112. Check the runtime tile widths, 60
  shapes, two cache preparations and 21 comparisons per shape and
  preparation, including the multiplicative interaction. Compute the
  median time over three process medians and the two held processes'
  lower and upper bounds independently. This check includes all 2,520
  entries of *group_factorial*. It omits the separate public examples
  and does not reproduce the historical build.
- Paged attention, vLLM #16828. Recompute 768 entries in
  *kv_mixed_summary* from the paired three-request measurements,
  with both schedules and all recorded parent or intervention
  denominators. Check the original 96 reference errors on the combined
  path. Use the mean of the two held medians for time and ratios.
- SwiGLU #29512 and attention #16828 in Qwen2.5-3B. Verify the selected
  layer, the 36-site installation plans and the isolated, one-site
  and all-site treatment labels for **all twelve settings** of these
  two comparisons in *transfer_settings*. Compute the median within
  each document batch, then across the six batches. Use the
  distribution over all 46,656 ordered bootstrap resamples within each
  process. Require both held processes and both parent captures for the
  full forward. In particular, the one-site attention result with one
  token at length 2,048 does not clear +1%, while all-site replacement
  is slower by more than 1%. The isolated attention update uses only
  its single recorded parent denominator.

The reader verifies treatment records and recorded numerical outcomes.
It does not recompute tensor values, model accuracy, cache behavior or
deployment frequencies. The other rows of *transfer_settings* are
supplied for context and are not checked by this script.
