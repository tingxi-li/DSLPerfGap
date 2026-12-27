# FlashInfer dispatch replication

A third purposive arm, chosen for practical extraction, dimension matches,
activation and layout effects. There are six changes, four API families, one
repository. Two pairs affect the same operator over time. Keep rates separate
from FlagGems and the benchmark. History searches and upstream PR text were
visible, as were the screens on some earlier changes in this project.
No FlashInfer timings for these six pairs were available at grid definition.
The later [#5013](https://github.com/flashinfer-ai/flashinfer/pull/5013)
already mentions redundant work in the scalar tail of the activation loop.
This replication can check whether this matters for a PR and a complete model.
It cannot claim discovery of the tail.

* See dispatch.csv for exact Git identities and dispatch_inputs.csv for
  development and coverage inputs. First-parent to merge only. Choose a
  matched reported example where possible, favoring the declared optimization
  (including a small batch for #5614). Only #974 uses a proxy. Match dimensions
  and parameters where indicated. #4733 includes **both** reported d=8192
  comparison rows. Replicate a two-row gate for this PR.
* #4733 uses only d divisible by 8, to satisfy both launches' vector alignment.
  The old and new loops can write the tail twice, depending on the launch size.
  Passing numerical tests does not certify race freedom. Do not rely on
  overlapping writes for an actionable deployment recommendation.
* Use the committed headers and kernel entry points with preallocated outputs.
  Keep activation JIT template dispatch, top-p bindings via a thin PyTorch
  binding to the original renorm translation unit and isolated original
  dispatcher bodies via TVM FFI for LayerNorm and RoPE. See fi_build.py for
  finite extraction and build settings. Top-p uses random normal logits and a
  sorted PyTorch oracle. #6794 uses Neox and interleaved RoPE, d=128 and repeated
  position ids in [0,1023]. #8935 covers layer norm with BF16 and FP32 affine.
* The #5614 split path tag at 216 tokens is specific to 108-SM A100. The
  count threshold is hardware-specific. On any additional architecture,
  preserve the common cases and report any native-boundary additions separately.
* Reuse the independent correctness and 3-pass timing protocol of HISTORY.md.
  Include only complete, valid grids in the primary analysis. Report pairwise
  results as diagnostics. The cold event regime includes submission idle time.
  For small kernels, repeated sequences of calls are measured separately
  via graphs. Any variations for causal analysis are separate from this arm.
