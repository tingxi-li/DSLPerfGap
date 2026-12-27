# Can a problematic projection occur in the caller?

Exploratory after the released result for [vLLM #13321](https://github.com/vllm-project/vllm/pull/13321).
A comparison of projection inputs does not guarantee the full module can
use those inputs. Preserve the release result unchanged. Check the merged
module separately. No addition to the PR denominator.

* Use the Git first parent 04421dff8a05a81bbd5ed19545175066163a4082
  and merge 90e88ab75632745c137647bf710d63997529fb89. Compile the same
  activation, alignment, and summation code plus the new CUDA GEMM
  through a small pybind layer. Extract the unedited functions including
  [invoke and the default heuristic](https://github.com/vllm-project/vllm/blob/90e88ab75632745c137647bf710d63997529fb89/vllm/model_executor/layers/fused_moe/fused_moe.py#L666-L786)
  and fused_experts_impl. No config override or expert parallelism.
  Keep the historical argument B.shape[1] for num_experts in the
  tile heuristic. Get the actual weight shapes by running
  [create_weights](https://github.com/vllm-project/vllm/blob/90e88ab75632745c137647bf710d63997529fb89/vllm/model_executor/layers/quantization/moe_wna16.py#L179-L263)
  on meta tensors, suppressing weight registration metadata and loaders.
  This quantizer explicitly passes its layer group size to the two GEMMs.
* With hidden size 128, the released upward projection of width 128 implies
  gate/up halves of 64 each. The constructor reduces the requested group
  size from 128 to 64. The downward projection then has K=64, which the
  new default 128-wide K tile fails to divide. This violates the
  [host launch condition](https://github.com/vllm-project/vllm/blob/90e88ab75632745c137647bf710d63997529fb89/csrc/moe/moe_wna16.cu#L307-L317).
  Measure that upward projection alone with the released grouping and
  again with the module's grouping. Repeat scales and offsets to preserve
  every dequantized weight exactly. Never time the invalid two-GEMM call.
* For supported cases measure the actual upward call after alignment and
  the complete two-projection path from fixed expert IDs, including
  alignment, activation, routing weights and sum. Call out-of-place for
  stable replay. The grid includes adjacent larger widths, a transition
  at 24 to 25 tokens (two assignments per token, eight experts) and
  [release](https://github.com/IBM/swe-kernel-bench/blob/d3c2fb0179f9de8ab242b6b83eeb4da96a1797b1/src/swe_kernel_bench/entries/vllm-project_vllm/13321/e0/infra.py)
  DeepSeek-V3-shaped projections at TP=8. The local expert dimensions
  for that example are H=7168 and I=256. Use the release weight generator,
  FP16 activations, asymmetric INT4, synthetic Gaussian gates and weights.
  This is a module test. No model checkpoint or service latency claim.
* The released harness provides a zeroed output slot. In fact the original
  [kernel zeros output from the first K slab](https://github.com/vllm-project/vllm/blob/90e88ab75632745c137647bf710d63997529fb89/csrc/moe/moe_wna16.cu#L52-L59)
  and [accumulates partials](https://github.com/vllm-project/vllm/blob/90e88ab75632745c137647bf710d63997529fb89/csrc/moe/moe_wna16.cu#L210-L222).
  Thus describe the reset in CONTROLS.md as a protocol choice. For this
  contrast use the original slot reuse semantics without any extra clears,
  also separating one K slab and several. Repeated numerical agreement
  alone cannot establish ordering between different blocks.
* Compare each graph output to the FP32 dequantized reference and parent
  across ten graph calls and after both timing blocks. Require finite
  outputs of the expected shape and dtype, relative L2 error <=.02 on
  every check, report stricter elementwise .01 absolute plus .01 relative
  separately. Exclude any invalid cell from interpretation including for
  high split counts. Record nodes and A/A. Two preparations, 31 paired
  blocks and three fresh processes. Show both confirmation ratios and
  paired bootstrap bounds, primary 1.20 degradation and 1.10 gain rules
  as for other operator tests. Separately require median +2 microseconds
  and A/A within factor 1.05 or below two microseconds in each confirmation.
  No production inference for hypothetical shapes.
