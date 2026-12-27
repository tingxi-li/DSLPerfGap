# Distribution with fixed output semantics

Exploratory mechanisms on selected changes. Results must stay separate from
PR-level rates. We know the prior pilot and upstream descriptions. No timing
from the FlagGems or SGLang pairs below has been used to choose these tests.

## Logical reduction

[FlagGems #12859](https://github.com/flagos-ai/FlagGems/pull/12859) has
tile-level early termination for ANY in its general path. Hold layout, output
size and dtype fixed while moving one true value per column. Use 2048 columns
and vary the reduced length, including the row-kernel limit 8192. Cross
contiguous row reduction and groups of 32, 128 or 256 contiguous columns.
Include all-zero, dense, one hit at each end, middle, uniform positions, and
two arrangements with exactly 1/8 of the columns late.

* Packed and dispersed have the same multiset of per-column first-hit times,
  global density, and identical result in every column. For inner width 128
  or 256 a program handles 128 columns. Put late hits in the last eighth
  of columns or every eighth column. Predict iterations from the last hit
  in each tile. Never interpret this analytic quantity as a measured counter.
* On the same checkout remove only the loop break. Separately remove both
  the break and the resolved-column load mask. The latter controls for the
  remaining opportunity to save memory reads. Retain the original paths as
  the primary contrast. The short last-axis row path ignores positions.
* [FlagGems #12858](https://github.com/flagos-ai/FlagGems/pull/12858)
  computes ALL without that loop break. Use logically complementary data
  as an additional control. These PRs are siblings, not independent projects.
  Use FP16 and exact boolean checks. Three fresh processes, 31 interleaved
  graph blocks after 256 MiB prep or an immediate touch. Retain A/A.

## Rank-local embedding

Use the merged benchmark from
[SGLang #30948](https://github.com/sgl-project/sglang/pull/30948) to compare
a compiled mask, embedding and fill against a fused Triton implementation
on a single rank. Verify the mask helper is unchanged from the first parent.
Measure the CI subset and the complete one-factor-at-a-time benchmark, using
the same Inductor dynamic mask and Triton CUDA graph timer. Check exactness.
Report per-input results even if any multi-input gate fails.

For TinyLlama and Qwen2.5-0.5B, use pretrained input tables in FP16 and
actual Multi-News input IDs. Emulate TP=8 locally, separately measure every
rank, and verify the sum of rank contributions against the unsharded lookup.
Repeat with a bijection of vocabulary IDs and corresponding table rows. This
keeps the entire lookup result, equality pattern, token order and frequency
multiset exactly fixed while changing ownership and addresses. Report rank
imbalance separately from latency. No parallel execution, all-reduce, serving
or model latency claim based on these rank-local tests.

## Lookup in context

Use FlagGems #4579 and #1046 as separate advanced-index and index-select
changes on the same two models. #1046 is a guard change. We time the whole
entry point including required permutations. Use a diagnostic of candidate
selection on #4579 to avoid claiming a new path when falling back. Trace
the actual one lookup and full forward on native prompts. Verify exact
lookup and logits from all paths. For isolated controls compare real IDs,
permutations (including sorted and shuffled), relabeled IDs and corresponding
table, IID uniform, equal-frequency unique sets and a one-ID extreme. Vary
one dimension at a time. Keep synthetic IDs out of end-to-end quality claims.

Three folds of six requests, 31 paired graph intervals per local regime and
11 per forward, evicted and repeat-touch sensitivities, A/A and held-out
criteria follow SITES.md. Requests can recur across settings or models.
