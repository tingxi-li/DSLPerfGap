# Public input transfer to another upstream project

## Question and population

Having already seen results in the other repositories, can we find a
regression next to a published speedup in a new project? Can a reviewer
locate one within two extra inputs? Fix this panel, menus, validators,
orders and decision rules before even the local GPU preflight on these
changes. This is a purposive follow-up. We saw the published numbers
before designing the experiment. No earlier A100 timings on this project
were used. A local SHA-256 manifest is a record of the protocol, without an
external timestamp.

The first-parent chain ending at ModelTC/LightLLM
[defeccc72](https://github.com/ModelTC/LightLLM/commit/defeccc729d5870bdfaaec45c236e053714cee5e)
contains 132 landings from 2026-11-01 00:00 UTC by committer time. A
case-insensitive prefix of `perf(` selects 47. Retain the exact scopes
sample, sampling, mtp, dspark, decode and moe. These scopes were chosen
after inspecting the titles. Keep every decision in [the ledger](light_frame.csv).
Read all twelve linked PR bodies. Compare default inference regions with
one-GPU old and new timings attached to named dimensions. Require that the
region runs on SM80 with the frozen local toolchain. Exclude aggregate-only
or range-only claims, expert-parallel setups requiring Hopper and C++ or
CUDA dependencies outside the selected PyTorch/Triton paths. #1855's
scatter example compares two alternatives inside the proposal, omitting
the explicit physical index remapping in the parent. Its full old path
also modifies the score store. Leave it out.

Five paired changes come from one submitter account. The sixth is a
separate approximate contrast from a different account. These distinctions
are visible in [the metadata](light_changes.csv). Groups identify a
submitting account within this table only. There are shared histories,
developers, frameworks and models. Keep the five PRs and the approximate
case separate from each other and from all earlier denominators. A landed
change, a claimed microbenchmark speedup, a locally simulated gate and
an actual upstream CI decision are distinct observations. Report no
population prevalence or independent-team significance from this sample.

## Source and timing correspondence

Use first parent versus landed revision from the primary repository.
[Source regions](light_sources.csv) list original URLs, line ranges,
file and selected-code digests and binding digests. The parent of
[#1853](https://github.com/ModelTC/LightLLM/pull/1853) and that of
[#1854](https://github.com/ModelTC/LightLLM/pull/1854) each match the
cited base 659440acfb byte for byte in the relevant parent files. Verify
new sources against the PR head as well. For #1676 a separate helper
changed elsewhere in the module. Verify each selected function verbatim.
[Extraction](light_frame.py) retains original decorator and function
source. Bind context for Python snippets and omit unrelated imports,
control flow, framework object construction and unchanged work. Use
the default torch allocator. [Inputs and checks](light_cases.py) describe
the exact harness.

* [#1675](https://github.com/ModelTC/LightLLM/pull/1675) starts with
  the sliced local Markov logits, preserving the old upcast, addition and
  reduction. It ends with values and first token IDs. Assume step zero in
  three steps, BF16 logits with strides (3,3B), contiguous BF16 bias as
  for a matrix product, local vocabulary 129280. Vary step stride and
  strided bias in controls. Require exact first indices, including ties,
  and maxima of the FP32 sums.
* [#1676](https://github.com/ModelTC/LightLLM/pull/1676) starts after
  the common penalty, temperature and masking operations with contiguous
  FP32 logits over 129280 symbols. Check exact greedy ID with first-index
  ties and normalized log probability against a double-precision
  logsumexp with absolute and relative tolerance 1e−5. Include masked
  tails, retaining a finite maximum. Exclude stochastic sampling.
* [#1769](https://github.com/ModelTC/LightLLM/pull/1769) covers just
  accepted-tail computation and six returned row tensors. Keep four
  target rows per request and the field dtypes from the upstream test,
  drawing accepted counts from one through four. Width three is the
  reported draft expansion. Other widths stress the isolated function.
  Check all values exactly, including 64-bit radix IDs, by indexing each
  destination from its request and position.
* [#1853](https://github.com/ModelTC/LightLLM/pull/1853) covers the
  decode parameter function including both prefix scans in the parent.
  Public lengths are contiguous int32 uniform over 1 through 131071.
  Check all five results against explicit positions, ones and offsets
  computed with int64 accumulation. Require the same input object for
  the returned KV lengths. Even the largest grid stays in int32 range.
* [#1854](https://github.com/ModelTC/LightLLM/pull/1854) starts at the
  hidden states and IDs and ends at FP32 projection inputs. Omit GEMM.
  Use six steps, hidden 5120, 65536 by 128 embeddings and BF16 for hidden
  and embeddings. Vary ID locality and hidden stride. Check all features
  by writing the two slices and selecting the previous ID explicitly.
* [#1846](https://github.com/ModelTC/LightLLM/pull/1846) reports
  approximate H200 routing latency under concurrent load. Its description
  mentions Hopper and fused scaling. The merged grouped TopK wrapper has
  a shape, layout and dtype guard and no architecture guard. The model
  caller still multiplies separately. Test just this function using
  FP32, sigmoid, renormalization, one group, BF16 correction bias,
  288 experts, k=8 and 1024 rows with an eighth-place tie on every
  row. Check paired IDs exactly. Allow equivalent IDs only against
  the mathematical oracle for ties. Check uniqueness, order of selected
  corrected scores and renormalized original weights to absolute 2e−6
  against FP64. Hold shape fixed and induce ties at ranks 1, 2, 4 or 8
  by duplicating one value in each row of a constructed unique-score
  input. Also vary tie frequency. The PR body cannot establish the
  measured SHA or the precise input generation.

All the [reported numbers](light_origins.csv) refer to H200. Our
measurements are separate A100 observations. Keep H200 times in source
units. The original random seeds, all timings and complete microbenchmark
scripts were unavailable. Even matched public dimensions allow differences
in layout, distributions, host code, software stack, power and concurrency.
Do not infer the effect of changing GPUs or compiler versions.

## Workloads

For each of 17 public rows apply the seven integer edits from
[the neighborhood study](NEIGHBORS.md) to rows then the declared
integer arguments in [parameter order](light_design.py). Retain the same
unit, half, minimum and three binary boundary rules. Restrict positive
dimensions by domain. Include small shard stresses with vocabulary
at least 128, experts at least 32, hidden at least 128 and embedding at
least 16. Add prespecified controls for real tile sizes, common sharding
ratios, branch choices, non-unit strides, ties and distributions. Each
proposal changes one named argument. Consequent storage, RNG stream and
launch effects may co-vary. Keep the same seed within PR and process,
changing it between processes. Matched layout and tie controls use the
same starting values. The frame estimates sensitivity over an operator
domain, without asserting that each input occurs in the released models.

The [grid](light_grid.csv) has 408 distinct PR-inputs after deduplication.
It consists of 17 public inputs, 167 additional integer proposals and 224
more controls. Store all [proposals](light_edits.csv), including duplicates,
below-domain proposals and those mapping to other published inputs.
Analyze the full supplemental list and also report the integer-only
subset. Timing rules, labels and orders apply to each change separately.

## Procedure and decisions

1. Preflight every input, including swapping fresh input draws into
   the captured storage. Require correctness in ordinary calls and
   both graph modes. Do not time performance in preflight. Launch one
   process per PR per pass in a shuffled order. Pass zero screens.
   Passes one and two confirm. Randomize input, mode and arm order within
   process. Retain both new versus old and new versus an independent
   capture of the same old implementation. Record original graph node
   names and launch shapes via driver API outside the clocks. This
   requires no profiler counters. Check inputs for mutation.
2. Primary mode is one graph replay after a separate 256 MiB write before
   each arm. This is a disturbance, without a cache-residency guarantee.
   Secondary modes are event timing of a repeated packed graph after
   one immediate touch, and ordinary-call host time through synchronization
   without that write. Each graph contains 10 calls for #1675, #1676,
   #1769 and #1846 or 16 for #1853 and #1854 in packed mode. The 10
   calls for #1769 and #1846 are a local choice. Divide packed event
   times by the number of calls. Include ordinary Python dispatch and
   allocation in host time. Use 31 shuffled blocks per input per mode.
   Look for sign changes between clocks using confirmed labels on both.
3. Separately mimic reported summaries where sufficient details exist.
   At the 13 public inputs on #1675, #1676, #1853 and #1854, in pass zero,
   alternate old and new order per sample. Time 50 packed graph replays
   per sample by CUDA events. Average two consecutive seven-sample medians
   on the first two PRs. Take an eleven-sample median on the latter two.
   These checks do not enter admissions or the supplemental test costs.
4. Compute speedups from the printed pairs and independently from first
   pass medians on the same input descriptors. Admit a PR if both sets
   have geometric mean speedup at least 1.10 and no new/old time ratio
   above 1.20. Use the primary mode to define admissions. Also show
   admission by mode and whether it survives every control and process.
   Retain every measurement even when a gate fails.
5. Use [the fixed classification](light_decisions.py). Require correctness
   in all passes and a median old/old ratio in [1/1.05,1.05] or an
   absolute median difference below 2 µs in each confirmation. Require
   the 11th ordered paired ratio above 1.20 to confirm loss or the 21st
   below 1/1.10 to confirm gain, against both old captures in both
   confirmations. Also show losses surviving a lower difference bound
   above 2 µs. A conservative sensitivity replaces ranks 11 and 21 with
   4 and 28, using a one-sided sign bound at 0.05/19,584 over 408 cases,
   three modes, two confirmations, two controls, two tails and two
   measures. Conditional independence within process is an assumption.
   These bounds cannot account for selection into the project, sample
   or upstream reporting. A direct reversal links one printed speedup
   of at least 1.10 and local confirmed gain to one confirmed loss.
6. Replay [the same seven orders and uniform baseline](NEIGHBORS_BUDGET.md)
   on all supplemental inputs of admitted changes in each separate
   sample. Freeze [ranks](light_order.csv) before timing. Size counts
   input and output elements without model weights and excludes the KV
   alias. Argument path classes are static proxies from kernel guards,
   tiles, tie placement and layout. They do not use observed kernels.
   Use first screen alarm above 1.20, stopping at 1, 2, 5, 10 or 20 inputs,
   with 2 primary. Locate only when this same alarm is confirmed. Replay
   recorded three-mode costs including checks and setup, excluding
   process startup, preflight, cache clearing and subsequent confirmations.
   Simulate 0.1, 0.25, 1, 5 or 30 second caps with the earlier overtime
   rule. Compare to exact random count expectation and 8,192 random
   permutations per change for time caps. No alarm rate in a panel with
   no confirmed losses establishes sensitivity.

## Reproduction

Run with the frozen study environment, MERGE_DATA and MERGE_CACHE set
as for the other panels. Fetch the Git objects before taking the GPU lock.
The source loader reads original code only from the pinned objects.
Use a clean directory for new samples. Keep published results intact.

```bash
git clone --filter=blob:none --no-checkout https://github.com/ModelTC/LightLLM.git "$MERGE_DATA/lightllm"
for pr in 1675 1676 1769 1846 1853 1854
do
    git -C "$MERGE_DATA/lightllm" fetch origin "refs/pull/$pr/head:refs/inspect/$pr"
done
python -m experiments.merge.light_frame --load
python -m experiments.merge.light_design
# Exclusively on the configured A100
python -m experiments.merge.light_suite --smoke
python -m experiments.merge.light_suite
```
