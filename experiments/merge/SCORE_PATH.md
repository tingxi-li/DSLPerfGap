# K3b. When does a historical softmax change reach a model?

This is a targeted follow-up to [K](ATEN_EXEC.md) on two historical
changes, using the controls in [K3a](SOFT.md). The first operator process
suggested a loss starting at 1025 in the April change and a second region
near 9216 in the January change. This model experiment tests transfer
of those signals. It contributes no new PRs to the admission study.

## Workloads

Run single-request inference on pretrained
[Pythia 70M](https://huggingface.co/EleutherAI/pythia-70m),
[Pythia 410M](https://huggingface.co/EleutherAI/pythia-410m),
[Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
and [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B).
[Checkpoint identifiers and file hashes](score_path_models.csv) include the
tokenizers. Use [LongBench](https://huggingface.co/datasets/THUDM/LongBench)
QMSum meeting contexts in sorted ID order. Exclude [the earlier
contexts](long_docs.csv) by document and full text hash. Require 9217
tokens under all four tokenizers and distinct 1024-token prefixes per
tokenizer. Use all nine qualifying contexts, assigned round-robin to the
three processes. See [the document hashes](score_path_docs.csv) and
[selection code](score_path_assets.py). Reuse a context across models,
phases and lengths for pairing. Model tokenizations need not be identical.

The [grid](score_path_design.py) has 40 model settings. For all four
models use full BF16 prefill at 1024, 1025, 1028 and 1152 tokens. At
1025 also time a 128-token chunk and one-token decode. On the two Qwen
models add 128-token chunks at total lengths 2048, 2049, 8192, 9215,
9216 and 9217, plus decode at 9216. For Pythia 70M and Qwen2.5 add
FP32 full prefill at 1025. These are selected conditions. Prefix tokens
precede the measured suffix and the sequence contains no padding. All
models return only last-token logits. No generation loop or training
is included.

## Intervention

Run eval-mode Transformers 4.55.4 with its observed SDPA default and
explicit eager attention. Verify actual softmax and SDPA calls inside the
real [GPT-NeoX](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/models/gpt_neox/modeling_gpt_neox.py),
[Qwen2](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/models/qwen2/modeling_qwen2.py)
and [Qwen3](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/models/qwen3/modeling_qwen3.py)
modules. For chunks and decode, obtain each request's KV prefix from the
unmodified model in SDPA mode outside timing. For a fresh call build a
DynamicCache wrapper over the same tensors. The normal cache update
concatenates the suffix inside the forward. Hold prefix and suffix input
buffers at fixed addresses for graph replay. Copy in a different request
for each observation. Check unchanged hashes across the full observation.
A rollout where the historical kernels also generated the prefix could
give different results.

Both explicit paths request FP32 softmax. The pinned
[ATen conversion](https://github.com/pytorch/pytorch/blob/a1cb3cc05d46d198467bebbb6e8fba50a325d4e7/aten/src/ATen/native/SoftMax.cpp#L411-L422)
first converts BF16 input to FP32 and uses a same-dtype forward. Preserve
that operation for both endpoints. FP16 takes a distinct conversion
path, outside this model experiment. Keep the model's original cast back,
mask, QK product, scaling, value product, projections and every other
operation. Use the same original K libraries, plus the host-only controls.
Keep each change's actual before and after revisions separate.

- For each PR, compare the parent and a duplicate parent with replacement
  at the first attention layer, first half and all layers. Also time all
  layers with the original block-size choice on April's landed code or
  both dispatch reversions on January's code.
- Include unmodified eager softmax and default SDPA. Attempt both April
  endpoint assignments through the same explicit-call hook on SDPA.
  Verify zero hook calls, record graph-level kernel presence separately
  and require both semantic controls to match their unpatched runs.
  Report an observed bypass only if no target kernel is present.
- Time the raw FP32 softmax and the cast-inclusive operation on actual
  first-layer scores captured from each eager request. Check the tensor
  shape, contiguity and pointer remainder of every intercepted call.
  Count CUDA graph kernel families and log a digest of all other launches.
  Any change in the non-target digest must be visible in reporting.

## Acceptance and estimates

All 40 settings receive a smoke request before timing. For formal runs
use three new processes per model and three different requests per
process. Randomize settings, requests, phase order, capture order and the
arm permutation within a paired block. CUDA events bracket a single
steady-state graph replay with no sweep. Use 31 blocks per local phase
and 15 for the full model. Prefix construction, capture, verification
and host sampling are outside the event pair. This estimates resident
GPU forward latency. It does not estimate API response time.

Require deterministic replay of each arm's direct result, exact old/old
agreement and exact unpatched default and stock controls. Compare each
local result with shifted FP64 normalization under K3a's tolerances.
For logits record exact agreement, maximum absolute difference, relative
L2, componentwise tolerance, top-1 agreement and KL to the old, stock
eager and default outputs. Use componentwise absolute and relative limits
of 0.005 and 0.0005 in FP32 and 0.5 and 0.02 in BF16, with relative L2
at most 0.001 and 0.025 respectively. Record half limits and discrete
prediction agreement separately. Compare interventions against their own
parent and stock eager. Compare the two default controls to each other.
Keep default-vs-eager numerical differences separate. Do not remove
failed measurements from logs. Exclude a contrast from primary estimates
if either arm fails the applicable checks on any of nine requests.

Summarize each paired contrast by median ratio and microseconds within
each request, then across the nine distinct requests. Give the second
and eighth ordered request values as a descriptive median interval
(96.1% under independent continuous draws). Also require each three-request
process median to support the direction when reporting persistence.
Report the 1%, 2% and 5% full-model margins, 20% operator harm and 1.10
operator speedup margins and corresponding duplicate-old noise. Treat
these as conditional contrasts with shared models and prompts. No
population or experiment-wide confidence claim follows. Compare the
observed model shift with the layer count times the first-site operator
shift for matched requests. This is an additive forecast with measured
error. It need not hold when execution context or data vary.
