# K3d. Does an explicit-call bypass hide a default-path regression?

K3b and K3c recorded zero explicit Python softmax calls under default SDPA.
In the first two runs a Softmax CUDA symbol remained in twelve FP32 settings.
It appeared at Qwen full prefill and single-token decoding. We select one
of those models, Qwen2.5 0.5B, for a diagnostic experiment. The test is
conditional on this observation. Do not add cases to K3b/c, the combined
model survey or PR counts. Reuse their nine distinct QMSum requests,
frozen tokenizer, weights, SDK, sequence processing and mask correction.
No backend is forced. Do not compile with a different toolchain.

## Intervention

For a single request at total length 1,025 vary the query count through
1, 2, 128, 1,024 and 1,025 with the same complete IDs. Hold the normalized
length at 1,025. Prepare any prefix from stock SDPA outside timing. Include
FP32 full prefill at length 1,024 as a width control. Add two 1,025-token
full prefill controls, one BF16 and one FP32 with the ordinary Transformers
KV head expansion enabled explicitly. For the latter disable only its
use_gqa_in_sdpa predicate. Preserve the causal flag, head ratio, scaling,
input, checkpoint and output operation. The repeat intervention can change
multiple launches, including the SDPA backend. Compare the old and new
histories **within** each representation. No conclusion about the absolute
cost of expanding K/V follows from a cross-representation contrast.

Use a scoped CUDA implementation of aten::_softmax only during calls of
the loaded SDPA model. Inspect shape, alignment, dtype and layer count.
Require all or zero layers to invoke the replacement. Leave safe-softmax
mask semantics and the surrounding native attention path intact. Capture
unmodified SDPA and every historical assignment in separate graphs. Require
agreement between the unmodified graph's observed Softmax symbol count and
the number of intercepted operators, and between each intercepted graph's
dispatch histogram and the assigned history. Record the grouped-query flag,
mask presence, head counts, visible SDPA and explicit softmax calls, and a
digest of all non-target launches. No host interception during timing.

## Analysis

For each PR independently time its parent, a duplicate parent, the new
implementation in the first layer, all layers, and all layers with K3a
dispatch restored. Also time the stock graph. Check exact direct/replay
agreement before and after measurement, unchanged prefix and suffix, and
duplicate identity. Unreached assignments must be bitwise equal to stock.
Use K3b per-dtype logit limits to both the applicable stock SDPA path and
own historical parent. Track strict limits and next-token agreement. For the
expanded KV control compare stock with default separately. Exclude a paired
effect if either endpoint fails on any request. Keep the full outcome table.

Run an untimed GPU preflight per setting. Use three new processes, three
different requests per process. Randomize setting, capture, request and
within-block arm order. Pair single CUDA Graph replays over 15 blocks.
Use the K3b second to eighth ordered request interval with all three process
medians and 1, 2 (primary) and 5 percent multiplicative margins. Primary
question: can a first-to-all-layer shift pass 2% on the *default* FP32 path
at 1,025 full prefill, yet not reach the target on its matched expanded
path? Report the two PRs separately. Report also both ends of the query
grid and the width and precision controls. These are warm GPU forward times,
not chunked-service costs or a timing comparison of the installed PyTorch
library with full historical builds.
