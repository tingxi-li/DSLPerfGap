# K3c. Matched FP32 diagnostics for model-level transfer

The [K3b](SCORE_PATH.md) preflight showed last-logit differences outside
the frozen BF16 tolerance for some Pythia and Qwen requests. Keep all
K3b outcomes and its original exclusion rule. Evaluate FP32 separately
for every BF16 setting. The first design already includes full prefill
at 1025 for Pythia 70M and Qwen2.5. Retain those two FP32 cells exactly
once. This [extension](score_fp_design.py) covers the other 36 cells.
It is a diagnostic chosen after preflight, with no new PRs or independent
models. It cannot validate a BF16 arm that failed the checks.

Reuse the same checkpoints, sequence of document IDs for each setting,
position of the split, endpoint assignments, capture correction in
[SCORE_MASK](SCORE_MASK.md), randomization method, numeric limits and
analysis. Give the 36 new settings their own process seeds. Verify the
hashes of the prefix-inclusive token list and the input IDs for the
timed suffix across precisions for all nine requests. Recompute each
prefix in its corresponding dtype. The shared runner disables TF32.

Compare every logit contrast against its applicable parent and stock
control within each precision. Use the same nine-request gate on each
side, tabulate paired eligibility and directional labels, restrict
timing comparisons across precisions to jointly eligible pairs. Publish
the full FP32 series separately, identifying the two original cells.
Changing precision affects several operations in the model, the stored
prefix, and the implementation selected by SDPA. Differences between
these runs describe sensitivity to this configuration. They do not
isolate the contribution of an individual rounding operation.
