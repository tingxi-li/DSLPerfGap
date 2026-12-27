# One greedy selection, in isolation and in five complete decoders

## Selection

Follow [LightLLM #1676](https://github.com/ModelTC/LightLLM/pull/1676),
the sole change among the five paired changes in [the LightLLM panel](LIGHT.md)
whose exact greedy selection API can consume final FP32 scores from all
five locally archived decoder-only models. Choose this follow-up before
any local timings of the new project. Run regardless of its public-input
admission. We have seen other, unrelated changes tested with these
models. This adds one model integration of a sampled PR and zero new PRs.

Keep the same IDs, same weights, same model and same greedy decision
on both sides of every trial. Return the first maximum token and
its normalized log probability, with no masking, penalties or temperature
change. Exclude input tokenization, construction of any preceding
cache, runtime code generation, device transfers, sampling on the host,
queueing and network service. This measures a single inference step
in Transformers with the extracted LightLLM function. It does not
measure a LightLLM service or a complete generation.

## Design

* Use TinyLlama 1.1B, Qwen2.5 0.5B and 3B, Pythia 410M and SmolLM2
  1.7B in FP16 and SDPA. Check [file identities](warper_assets.csv),
  [source digests](warper_sources.csv) and
  [document IDs](warper_documents.csv) from the prior filter study.
  Use [its cache and input helper](warper_call.py), masking helper
  and unmodified-eager reference. The seven timings below never
  invoke a TopK filter.
* Each process uses 16 of its 18 documents, interleaving tasks in
  deterministic order, taking the same first 1, 4 or 16 across model
  keys. The first document's task rotates among gov_report, qasper
  and multi_news in the three measured processes. Match a full
  512-token prefill with 511 cached tokens followed by one observed
  token on the same documents. Compute greedy IDs from the last
  logits only. The two execution paths can differ numerically. Keep
  numeric comparisons within each path.
* Use 30 settings, one untimed run and three timed processes per model
  on disjoint document sets. Reserve the first timed process as the
  only predictor input and the final two for checking forecasts.
  Inputs nested within a document group and settings sharing a PR
  are dependent observations. We do not estimate accuracy on new PRs.
* Use one common producer graph to generate FP32 scores. Capture
  independent selectors operating directly on this memory, with
  separate capture for a duplicate parent, plus end-to-end graphs
  containing the model and each selector without an extra event.
  Verify that removing each selector's node multiset from that graph
  exactly recovers the same producer kernel names, blocks, grids and
  shared memory. Also check selector launches on normal random logits
  at the same shape. Node equality cannot reveal every instruction,
  launch order or memory access.
* Require bitwise equal finite real logits, exact IDs under ties, and
  normalized log probabilities within 1e−5 absolute and relative
  tolerance of FP64 logsumexp. Check model, input and cached values
  and validate direct calls and graph outputs, including after timing.
  Record hashes for scores, inputs and decisions. Keep failed settings
  in the inventory. Use no substitutions for failed settings.

## Timings

Shuffle the five sections for each setting, the six settings per model,
the five models per pass and old, duplicate-old and new in every block.
Use 31 blocks and CUDA events. The five sections give seven intervals.

1. **Synthetic** measures a single selector replay on normal FP32
   inputs with a separate 256 MiB write before each arm. Hold the
   synthetic logits fixed across prefill and decode for each model,
   batch and trial.
2. **Cold** uses the exact real logits and the same preceding write.
   The name describes the test protocol, without a residency guarantee.
3. **Repeat** invokes that same real selector immediately before its
   start event. This changes recency while preserving the scores,
   their address and the measured work.
4. **Split** replays the common complete model graph followed by
   the separate real selector graph. Take a start, intermediate and
   end event. **Producer** and **tail** refer to the two subintervals.
   **Split** is the total from these same calls. Each sees one extra
   event compared with a complete uninterrupted graph. The producer
   is identical on all arms. Treat it as a negative control.
5. **Full**, the primary model endpoint, places model and selector
   in the same graph. Time the whole replay with no intermediate event.

Analyze paired microseconds and ratios. As in the LightLLM panel take
the widest envelope of the two controls and both confirmation processes,
using the 11th through 21st ordered observations per process, and
4th through 28th for the simultaneous sensitivity (sign tails with
30 × 7 × 2 × 2 × 2 × 2 comparisons). These are conditional on independent
blocks. Use the median of the two confirmation medians for the point
estimate relative to old. The local threshold requires a lower limit
above 1.20 for loss or an upper limit below 1/1.10 for gain. Require
a duplicate/parent median within a factor 1.05 or a median gap below
2 µs in magnitude in each confirmation. For full, split and producer
use absolute deviation from 1 below 0.01 for the duplicate, and require
the interval outside ±1% to confirm direction or wholly inside for
a bounded effect. Also show 0.5%, 2% and 5%. Treat inconclusive and
unstable measurements separately from small effects.

## Can a reviewer predict model changes with one old-model profile?

Freeze these rules without fitting coefficients. From pass zero take
the median old full latency T, old cold selector latency C, cold median
paired new/old ratio R and paired median differences D from cold or
tail. The public speedup S is the geometric mean of the three printed
speedups in [the ledger](light_origins.csv). Predict percentage change
using exactly these five alternatives.

| Estimate | Percentage |
| --- | ---: |
| Unchanged | 0 |
| Apply the local relative change to the entire model | 100 (R − 1) |
| Weight the upstream speedup by the local baseline cost | 100 C (1/S − 1) / T |
| Add the isolated measured difference | 100 D_cold / T |
| Add the measured difference immediately after the producer | 100 D_tail / T |

No new full-model timing, duplicate control result or confirmation
result enters the predictions. The tail predictor needs a producer
replay for each arm. It serves as a context check, not as a low-cost
substitute for running the model. Use median absolute error in percentage
points against the two confirmation full medians, and report
the three-way confusion at ±1% on confirmed or bounded settings.
Report unresolved denominators and the sensitivity to changing margins.
These are matched assessments on one PR with different cost requirements.
Agreement does not demonstrate a general testing algorithm.

## Replay

Use the frozen A100 environment and [materialize the LightLLM
sources](LIGHT.md). Recreate the prior document cache with
`python -m experiments.merge.warper_assets`. Use measurement group
**greedy** after the new LightLLM preflight. It runs
`python -m experiments.merge.greedy_suite --smoke` followed by
`python -m experiments.merge.greedy_suite`. Analyze offline with
the **greedy** verification stage.
