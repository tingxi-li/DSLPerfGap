# How does a public distribution of decode lengths change the estimate?

This follow-up is planned after observing [M](LMDEPLOY.md), [M2b](BACKEND.md)
and [U2](MIX_DECODE.md). LMDeploy [#3510](https://github.com/InternLM/lmdeploy/pull/3510)
was admitted on a proxy and had no confirmed loss on the original
16-query menu. On a later seven-length model panel, both Qwen models
showed slowdowns at short lengths and gains at long lengths. This
motivates a deliberately selected replication. Freeze this design after
examining the trace histograms and before any new measurements. Neither
the change count nor any original status or denominator is revised.

## External data and what is being replayed

Use both files in [Microsoft Azure's public 2023 inference trace](https://github.com/Azure/AzurePublicDataset/blob/77ed9f007086c68a9780a2091a1259523fef508d/AzureLLMInferenceDataset2023.md).
Credit for the source data (CC BY) and the accompanying publication
goes to Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo
Goiri, Saeed Maleki and Ricardo Bianchini,
[Splitwise: Efficient Generative LLM Inference Using Phase Splitting](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/),
ISCA 2024. The [derived histograms](traffic_lengths.csv) and
[draws](traffic_draws.csv) are transformations by this project. Verify
the CSV digests in [the source loader](traffic_design.py). Discard
timestamps. Keep all 8,819 Code and 19,366 Conversation rows.

With C prompt tokens and G generated tokens, the initial forward
supplies token one. Count one decode call at each total length C+1,
C+2, …, C+G−1, including the token being processed. Both files have
G ≥ 2 throughout. Compare three estimands within each trace.

- **Step**. Weight every one-token forward equally. This gives
  237,077 Code and 4,069,299 Conversation steps, with 7,720 and 7,077
  distinct lengths respectively.
- **First**. Use only C+1 per request. This measures an early decode
  operation after prefill. It does not measure time to first token.
- **Flat**. Give one vote to each distinct length having step weight.
  This is the workload list an unweighted deduplicated summary would use.

Treat token counts as counts only. No prompt text or tokenization is
known. For each fresh process use one [different document](traffic_docs.csv)
from VCSum (LongBench) chosen by sorted ID, excluding earlier M2b and U2
documents. Use the same text in both models, with model-specific token IDs.
Hold its entire sequence fixed while changing the decode position. Use a
fourth input only for a smoke check including short lengths, page boundaries
and the maximum observed length. No inference about Azure's models,
batching, request order, scheduling, throughput or total generation time.

## Matched operation and deployment

Measure Qwen2.5-0.5B-Instruct and Qwen3-0.6B FP16, batch one. Use
three fresh processes for each model and scope. Cache the native causal
prefix states from one full pass through the 14,088-token document.
This bypasses prefill in both historical versions. Use the original
LMDeploy decoder and writes, same contiguous physical page assignments
of 64 tokens, and a buffer large enough for every position plus a spare
page. Update the device token, position and effective length between
calls. Each observation is a separate, teacher-forced single step.
Do not feed any historical output into the next observation.

Use parent, independently captured parent, landed version, and landed
with only the split rule set back to four. Capture separately. Inspect
the CUDA graph nodes, including writes, paged kernels and reductions
at every layer. Require 4/4/64/4 partitions under these assignments.
Restore the overwritten positions, and check the immutable cache.
Vary padding sentinels in validation. Require graph outputs to match
direct calls before timing, at the last timed launch and after timing.
The duplicate and the restored version must equal the original exactly.
Numerical eligibility for the main pair uses both old arms and the new
one, with restoration checked separately. Keep all failed cases.

At operator scope enumerate the entire union of 7,919 observed lengths.
Use real first-layer post-rotary queries, keys and values from the
document pass. Check against that layer's native causal SDPA output and
against the old call with relative L2 ≤ .002. Record 31 paired CUDA event
blocks, one invocation each, after warmups. Randomize length order,
capture order and arm order within blocks. No added eviction. The
attention input comes from one parallel prefix evaluation and resident
buffers, so results need not match the costs of sequential decoding.

At model scope replace all eligible layers, 24 or 28. At each sampled
length run native cached SDPA with the corresponding prefix and the
matching one-token ID. Require finite logits and relative L2 ≤ .005 to
both this baseline and the historical parent. Record top predictions
and exact matches separately. Use 11 paired blocks with the same event
protocol as the local measurements. Timed work includes the actual
single-token cache writes, attention and associated projections, all
other model computations, and last-token logits. Exclude loading,
preparation, capture, validation, allocation of cache and input updates.

## Sampling and analysis

For each process × trace × weighting, form 13 independent stratified
panels of 16 lengths each. Sort the weighted lengths (weight W in total).
In stratum j from 0 to 15 draw an integer u uniformly from [0,W).
Take the length at zero-based rank floor((jW+u)/16). With equal weighting
of strata each rank has probability 1/W, since the integers jW+u form
the complete range [0,16W). Repeat lengths with their drawn multiplicities.
Use identical panels in both models. Randomize measurement order.
The schedule has 1,248 sampled calls per model per process. When counting points above or below a margin,
use within-trial paired percentage medians. For a weighted local effect
use the sum of paired median increments divided by the corresponding
sum of old medians, weighted as specified. Track usable weight. Any
incomplete weighted estimate is descriptive only. Exclude forecasts
from directional interpretation if the local calls used in them fail
a numerical check. This is a
sample from the two empirical distributions. Only operator coverage is
exhaustive.

For each position take the median paired increment in µs and the
median old time. Within a panel report the sum of paired increments
divided by the sum of old times in percent. This targets change in
total time, preserving differing old costs. Also report the unweighted
mean of point percentages as a sensitivity. Use each old denominator
separately. Within each process give the median of the 13 panel effects
and the two-sided 95% order interval over independent panel draws
conditional on the process and document (ranks 3 and 11). Use the mean
of the two confirmation medians for display. Require both confirmation
intervals with both old arms above +1% or below −1% for a material
direction, or fully contained for bounded. Repeat at 2%. Require
complete numerical validity and median duplicate drift strictly inside
±1% in each confirmation. Keep all invalid panels visible and suppress
directional claims for the affected cells. Treat any summary of the
frequency of large changes among individual forward measurements as a
description of point estimates only. Do not claim 4.3 million measured
forwards or 4.3 million independent observations.

Primary comparisons are step and flat in each trace and model. For a
contrast subtract their paired panel percentages, matching process and
panel number among independently sampled panels. Compare first with
step as a secondary analysis. Also compare the observed whole-model
increment to two forecasts from the process-zero isolated first layer,
multiplied by the actual number of layers. Use the matched lengths for
one, and the entire trace histogram for the other. Normalize by model
baseline duration in the confirmation panel. Report signed error and
absolute error in percentage points. These are estimates with known old
model time. Neither estimate uses held-out model increments as input.

For the local length census give weighted point summaries separately
in each process. Also test a relative slowdown above 20%, with and
without an absolute 2 µs floor, and speedup over 1.10. Require both
later order intervals and both denominators to clear the margin for the
same length. Use 31 matched blocks per process and show a family-wise
sensitivity correcting over both models, all lengths, both baselines,
two confirmation processes and three one-sided comparisons. Require
duplicate medians within a factor of 1.05 or within 2 µs in each
confirmation. Keep unstable, invalid and unconfirmed lengths in the
coverage accounting. Separately inspect lengths ≤256 (at most four
pages) and the remaining lengths. Weighted fractions are within the
specified trace and effective attention path. They do not revise any
primary admission or review-budget estimates.
