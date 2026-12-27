# Model checks when the original sixteen tests did not confirm a regression

## Sampling and interpretation

The eight original positives have a [separate case series](PUBLISHED_MODELS.md).
This is a follow-up to address the selection of model cases. We already
know the sixteen-input decisions, the subsequent neighborhood results
and the eight positive-case model outcomes. We have seen a CPU trace
of each new vision consumer and tested reference routing on CPU.
No timing or A100 preflight from this follow-up was available at design.
These are existing projects and PRs with new consumers.

Among all 17 changes that passed both public and local tests in
[AUGMENT.md](AUGMENT.md), exactly nine had **zero** confirmed regressions
among the original 16 supplemental inputs. Follow each, regardless of
later local results. Paddle #77098 is covered by the separately specified
[RMSNorm study](RMS_MODELS.md). That case was selected because of a new
local reversal. Include its native-alignment all-site comparisons only
when reporting coverage of all nine. Keep it separate in tabulations.
The other eight and all of their declared settings are here, including
#51131. A subsequent perturbation cannot change the original decision.

**Question.** Does passing that finite test menu rule out a slowdown
above 1% in a new complete computation with the historical operator?
A measured example can disprove that implication. Zero examples would
not establish safety. Model sites can have new inputs. The 1% model
margin and 20% local threshold differ. This is not a classifier validation,
a false-negative rate, a causal attribution to missed inputs, or a
comparison of incidence between the eight and nine. The two groups
have different settings, numbers of models and timing protocols.
Do not promote a model finding to a new PR in the local screen.
Do not replace the [eight-case ledger](PUBLIC_CHAIN.md) retrospectively.

## Fixed consumers

Use [14 PR and model pairs](unflagged_plan.py), four conditions per
pair, 56 total. Each comparison exchanges the forward code from an
actual landing and its parent under the pinned compiler. Preserve the
[earlier source qualifications](LATER_LINEAGE.md) and
[Paddle correspondence checks](FW_LINEAGE.md). These are integrations
in a common harness. In particular, #32396 timing is attributable to the
actual landing. We do not run an entire historical release or service.

| Historical optimization | Measured computation | Settings per model |
|---|---|---|
| [llama.cpp #10441](https://github.com/ggml-org/llama.cpp/pull/10441) | Decoder returning the maximum-score token ID, int32 | 2 or 8 prompts, prefill or decode |
| [PyTorch #103314](https://github.com/pytorch/pytorch/pull/103314) | Decoder with Transformers TopPLogitsWarper at p=0.9. Replace the FP32 prefix sum over sorted probabilities. Include sort, scatter and masking. | Same |
| [Paddle #32396](https://github.com/PaddlePaddle/Paddle/pull/32396) | Decoder returning normalized FP32 log probabilities for the next token | Same |
| [PyTorch #115013](https://github.com/pytorch/pytorch/pull/115013) | Explicit upper triangular additive causal mask and complete prefill | Batch 2 or 8, length 128 or 512 |
| [ONNX Runtime #4233](https://github.com/microsoft/onnxruntime/pull/4233) | SSD and SSDLite backbones and scoring heads, materialized permutation 0231 | FP16 or FP32, batch 2 or 8 |
| [ONNX Runtime #10891](https://github.com/microsoft/onnxruntime/pull/10891) | Same scoring heads, flatten spatial axes then transpose 021 | Same |
| [PyTorch #125362](https://github.com/pytorch/pytorch/pull/125362) | MobileNetV2 classifier, every bias-free depthwise convolution | Batch 1 or 8, crops 160 or 224, FP32 |
| [Paddle #51131](https://github.com/PaddlePaddle/Paddle/pull/51131) | A complete 4× super-resolution network, learned channel-wise PReLU | Batch 1 or 4, inputs 64 or 128, FP32 |

Language uses TinyLlama 1.1B and Qwen2.5 0.5B with the same FP16 SDPA
models, [weights](warper_assets.csv), [LongBench documents](warper_documents.csv)
and [example order](greedy_plan.py) as the greedy-selection follow-up.
Each trial uses new documents. Prefill uses 512 tokens unless noted.
Decode consumes one teacher-forced final token and a fresh view of the
same stored 511-token prefix state. Do not count cache construction as
decode time. The triangular consumer explicitly requests a dense
B × L × L mask, reshaped to B × 1 × L × L. It represents that
input contract only. It does not claim an implicit SDPA mask requires
materialization. The output is last-position scores in both arms.

Vision uses the [pinned COCO images](nms_images.csv) in their original
run groups. Both detectors run through raw classification scores and box
regression values. Exclude NMS, box decoding and input preprocessing.
Use the dense equivalent of the scoring head's permutation and reshape,
leaving the 1 × 1 views alone. A [CPU trace](unflagged_sites.csv)
records the ten materializations per detector. Keep the two PRs
separate. They operate on the same order of elements. The V2 classifier
uses the [official weights](https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth)
and center crops following short-side resize. Its 17 depthwise modules
have channel multiplier 1 and no bias. The 4× model uses the
[official general checkpoint](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0)
and the [SRVGGNetCompact architecture](https://github.com/xinntao/Real-ESRGAN/blob/master/realesrgan/archs/srvgg_arch.py)
with denoise strength 1, 64 features and 32 interior convolutions.
Load all checkpoint parameters strictly. There are 33 PReLU calls.
Use RGB float crops and the output before optional image encoding or
clipping. These inputs exercise inference. No quality comparison of
model architectures or claim about the distribution of user images
is intended. FP32 and FP16 models derive separately from original
FP32 weights, with no round trip through FP16.

## Checks before considering timing

- Load only fixed hashed weights and shared libraries. Record the
  actual input, site, classifier output, revisions and library digests.
  First compare the original eager model with the instrumented reference.
  Require exact outputs, expected count and shape of every call, fixed
  model inputs and cache, protected writes, unchanged parameters used
  by the exchanged operator, finite outputs, and exact duplicate-old
  output digests. Top-p masking permits negative infinity exactly at the
  reference positions. Record any tied maximum. Require the reference
  first index even on a tie. Poison destinations before every check.
- Match Argmax, triangular masks, transpose, PReLU and their complete
  outputs exactly. Test the scan against an FP64 reference with maximum
  absolute error below 1e-5. Require exact masked logits. Test LogSoftmax
  against FP64 with absolute error below 2e-4, row mass discrepancy
  below 1e-4, and identical highest-scoring IDs. For depthwise replay
  compare each activation to an FP64 convolution with error at most
  2e-4 times one plus absolute reference and relative L2 below 5e-4.
  Require classifier relative L2 below 0.002, maximum absolute logit
  error below 0.02 and identical first predictions.
- All timings are graph replays. Each graph uses the selected historical
  implementation, not the eager reference. In each arm subtract the
  activation-replay launch multiset from the complete graph. Require
  equal remaining multisets across arms and scopes, using kernel symbol,
  grid, block, shared memory and node type. First-site replacement keeps
  all later sites on the old version. This tests launch consistency
  without claiming equal scheduling, memory traffic or instruction counts.
- Use a separate no-timing dry run for each pair. Do not time a pair with
  an unresolved dry run. Keep missing, numerically invalid, unstable
  and unresolved performance results separate. Any integration amendment
  retains the original code and affected records. Never change the
  cohort, thresholds or workloads following a timing outcome.

## Measurement and labels

Compare complete old, duplicate old and complete new graphs. In models
with multiple occurrences also replace only the first. Replay the first
activation and all recorded activations locally in encounter order.
For single calls compare only local and full. No acquisition,
tokenization, compilation, capture or image preparation in the times.
Evict before local replays. Do not flush before full or first-site
model graphs. A local sequence omits producers between calls, so it
cannot by itself predict total latency.

Use separate processes for the initial run and each of two confirmation
runs, 31 shuffled paired blocks per phase per run. Require correctness
in every run. For each confirmation use order ranks 11 and 21 of 31
paired new/old ratios. Combine conservatively by taking the lowest
lower bound and highest upper bound across **both confirmations and
both old references**. A model loss requires lower >1.01 and a gain
requires upper <0.99. Report a bounded result only if wholly inside
(0.99,1.01). Otherwise leave open. Report 2% and 5% sensitivity as well.
Local loss requires lower >1.20, local gain upper <1/1.10, and local
inside uses (1/1.10,1.10). Use the same 2 µs supplemental criterion
for local losses. A duplicate-old comparison is stable in each
confirmation when its median ratio is strictly inside (0.99,1.01)
for models, or within [1/1.05,1.05] or absolute median increment below
2 µs for local trials. Do not infer equivalence from lack of a loss.

Use ranks 5 and 27 as an additional simultaneous check on 160 planned
comparisons × two confirmations × two controls × two tails × ratio
and difference. This assumes independent blocks within a process and
makes no assertion of independence between sites or model settings.
Report how many changes have any confirmed model loss, gains, both,
or no eligible observation. Do not treat the 56 settings as 56 PRs.

## Reproduction

Use the existing pinned study environment. Fetch any missing checkpoints
with the [original vision preparation](nms_assets.py), language preparation
and the CPU check below. Run the GPU commands serially inside the same
device lock used for the rest of the study.

```bash
CUDA_VISIBLE_DEVICES="" python -m experiments.merge.unflagged_assets --fetch
python -m experiments.merge.unflagged_suite --smoke
python -m experiments.merge.unflagged_suite
python -m experiments.merge.verify --stage unflagged
```
