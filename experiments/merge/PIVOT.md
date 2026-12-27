# Does one difficult row matter to an entire batch?

Exploratory follow-up to [FlashInfer #2752](https://github.com/flashinfer-ai/flashinfer/pull/2752).
The bridge and some GovReport outcomes were visible. No new PR, and no
change to the earlier gate. Fixed stack and files from AIR.md. Use
the original Git dispatchers for **all** timings.

## Keep the output fixed and change two probability values

The [original loop](https://github.com/flashinfer-ai/flashinfer/blob/4781b428d7fb2b50fed56cc9e0adfd6c99ded7b5/include/flashinfer/sampling.cuh#L1705-L1795)
assigns one block per row and searches with two pivots. The [new algorithm](https://github.com/flashinfer-ai/flashinfer/blob/b418bc3fa381e9351a4f48d33a8618240b071c6f/include/flashinfer/air_top_p.cuh#L497-L530)
uses radix histograms. Its number of launched passes is fixed for FP32.
Their execution time can still depend on the distribution.

* Let e = 2⁻²⁰. Each row has first probability H = 1/2+e, runner-up
  1/2−2⁻ᵏ, third mass 2⁻ᵏ−2e, and a tail of total mass e occupying all
  remaining entries with two adjacent powers of two. All probabilities
  are positive and exactly representable, summing to one in real arithmetic.
  Use a fixed random permutation within a run, including for the reference.
  Change k from 2 to 2, 4, 8, 12, 16 or 18 at fixed H. Only the second
  and third values change. At p=.5 the output must always be a point mass at
  the same position. Retain p=1 as a no-search control. Its output changes.
* The original loop always has at least H above the higher pivot, so its
  lower bound L advances from zero by L ← (2H+L)/3. The upper bound stays
  H. The stopping condition uses extrema collected **before** the update.
  The predicted pass count is one plus the number of updates to meet or
  exceed the runner-up. For k=2,4,8,12,16,18 the counts are 2,3,6,8,11,12.
  Check the predictions against a separate untimed copy with one counter
  per row. Compare its output exactly to the original on every use.
  A counter here is a program variable. No GPU performance counters.
* Compare B=1 and B=99, V=32000 or 152064. For B=99 change only the
  first row, only the last or all rows. The unchanged comparator always
  uses k=2. At p=1 test k=2 and k=18 on just the first row. This gives
  52 cells in total. A tail effect predicts that the parent cost of the
  first-row and last-row variants increases with k. No assumption about
  the sign for the new algorithm or about reversal at the batch level.
* Use two independent equal-sized allocations assigned randomly per cell.
  Compare old, duplicate old and new separately on the unchanged and
  perturbed arrays within the same randomized blocks. Collect 31 paired
  blocks after a 256 MiB touch or an immediate repetition, three processes.
  Report within-algorithm effects relative to its own easy input and
  between-algorithm effects for each. Check the intended point mass or
  normalized p=1 answer and pair fidelity. Compare input-conditional
  outputs for exactness at p=.5. Use the AIR.md acceptance criteria.
  Record A/A on both arrays. Summarize each held process separately with
  a paired 95% bootstrap and require both lower endpoints above 1.20 for
  a clear slowdown. For the A/A sensitivity use ±5% or <2 µs per input.
  These crafted rows isolate a mechanism. No workload prevalence claim.

## Change of corpus and document independence

* FOLDS.md identified sharing of source documents within the GovReport
  batches. Replicate the full AIR.md deployment panel using Qasper from the
  same pinned [LongBench archive](https://huggingface.co/datasets/THUDM/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672).
  In sample ID order, deduplicate exact article texts. Of 148 distinct
  contexts 145 yield 16 disjoint windows of 129 tokens under both
  tokenizers. Take the first 144. Assign groups of eight papers cyclically
  to three folds of six batches. Choose evenly spaced nonoverlapping windows
  per paper, shuffle their order within each paper deterministically and
  interleave papers. All 2304 windows per model must have distinct token
  hashes. Smaller batches use prefixes. Reuse across models, thresholds
  and sizes is intentional. See qasper.csv for IDs, offsets and hashes.
* Reuse air_model.measure with TinyLlama and Qwen2.5-0.5B Instruct and
  batches 1, 16, 99 and 128 at p=.5, .8 and 1. Include isolated
  renormalization, softmax plus renormalization, and one complete cached
  forward including both steps. Report the maximum and median search
  iterations at p<1 in each request from an additional untimed call.
  Keep the same oracle, mass tolerances, support and logit checks. All
  alarms and invalid outputs from the first corpus remain visible.
  Compare the two corpora over the same 24 settings and report the
  request-level intervals separately. A change across corpora can involve
  content as well as clustering. No serving or generated-token claim.
