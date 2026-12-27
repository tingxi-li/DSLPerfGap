# Do the signals survive replacing the extraction with Git code?

Post hoc matched comparison. The exact six confirmed PRs in A and all of
their original observations were known. Keep the selection and the original
analysis intact. No other releases, cases or timings enter the denominator.
In particular this **cannot** estimate how often the extractions miss a
regression. Use every one of their 71 workload records, including the six
development inputs, eleven originally confirmed losses and the other rows.

* Reuse the exact released generator, seed schedule, checker, case order
  and per-process development-first rule of COHORT.md. Generate a fresh
  input per block. On five independently stored copies run the released
  old and new, Git old and new, and duplicate Git old. Interleave all five
  in a random order in each block. Three processes per PR, three warmups
  then 31 timed blocks each. Direct invocation, 256 MiB touch and queue
  delay before each event interval. The same seeds do not prove byte
  identity to earlier logs. Within this matched trial all arms receive
  the same generated input via clone_args, preserving strides.
* For 10 blocks verify the full outputs within each old/new pair,
  across origins within each revision, and across old/old. Keep exact
  equality counts as well. Retain all failures. For a comparable input,
  require every comparison to pass in all three processes. Report the
  development gate, the original same-input signal and any new loss
  separately. Use the two held lower endpoints >1.20, same as A. For
  a sensitivity require a duplicate median in [1/1.05,1.05] or absolute
  change below 2 µs in each confirmation, and separately also require that
  old matches old and new matches new exactly in all checks. Assess any
  change in the *matched release comparison* first. A failure to reproduce
  there cannot be assigned to a different implementation.
* Expose conditional timing distributions for both baselines, both
  candidates and the within-block ratio of the two effects. The latter is
  (Git new/Git old)/(extracted new/extracted old). Unity indicates the
  relative effect transfers. Also report each revision's ratio between
  origins. Intervals use paired blocks within each process and describe
  that process. Do not require identical absolute time across bindings.

## What a Git implementation means here

Compare the first parent to the merged commit. These are historical
operator interfaces with the same logical parameters. No installed server,
Python package performance or published compiler settings are inferred.
Record upstream hashes. Keep the task's precomputed arguments including
output buffers. Retain a task launcher where the operator is lower-level
than an upstream module. Check the caller separately.

1. TensorRT-LLM #6818. Extract DefaultMoeRoutingMethod.apply in each
   revision, supplying its top_k and the false force-enable flag.
   All test inputs take the new custom path. Build the unedited
   [Torch registration](https://github.com/NVIDIA/TensorRT-LLM/blob/c7269ea93a473ed016904179d0592eba73a42d13/cpp/tensorrt_llm/thop/customMoeRoutingOp.cpp)
   with its CUDA implementation, archCondition and MoE Top-K headers.
   Keep the actual host sync helper. Provide the required Torch, CUDA and
   error interfaces. Use PDL off, as in
   [the SM80 branch](https://github.com/NVIDIA/TensorRT-LLM/blob/c7269ea93a473ed016904179d0592eba73a42d13/cpp/tensorrt_llm/common/envUtils.cpp).
   Use a release-style NDEBUG build for this PR, with no CUDA_LAUNCH_BLOCKING.
   See HOST.md for how to distinguish this from the synchronization in the
   extracted launcher. Rebuild this additional library in a second empty
   directory. Compare the SM80 text sections as in REBUILD_ALL.md.
2. FlashInfer #2752. Use the same TVM FFI dispatchers as AIR.md, allocating
   outputs and workspace inside each call using the merged size formula.
   The release uses a Torch binding and the published task generator.
3. Liger #1112. Use the two Git group_norm_forward functions from GROUP.md.
   Project their returns onto the task's triple (output, mean, inverse
   standard deviation), excluding the input view and the tile size.
4. vLLM #13321. Preserve released launch parameters and alignment tensors.
   Rebind the Triton kernel in source_impl to the committed parent and
   the CUDA entry in optimized_impl to the one from INT4.md. This is a
   projection, including the original distinction between two launchers.
   It does not measure configuration lookup, route planning or down-projection
   eligibility for the corresponding layer.
5. vLLM #16828. In the released call sites bind the code in CACHE.md,
   provide the additional old kv_cache_dtype argument as auto. Preserve
   the exact sliding windows, cache tensors, strides and page table in the
   generator. No update in this read comparison.
6. vLLM #20331. Reuse the compiled Git functions from NATIVE.md for both
   symmetric and asymmetric modes. Allocate outputs as in the task. The
   shared address condition in ALIGNMENT.md still applies.

This establishes operation-level implementation fidelity on particular
inputs under one stack. It cannot verify production packaging, training,
application routing or latent changes on untested inputs.
