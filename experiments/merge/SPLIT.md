# Cross the two changes inside vLLM #20331

**Directed mechanism experiment, December 25, before its own timings.**
After the read-width sweep (VECTOR.md) we found that the extraction
differs structurally from the first-parent to merge comparison.
The [merge](https://github.com/vllm-project/vllm/pull/20331/files)
adds an early exit on full alignment to the shared quantizing
[write helper](https://github.com/vllm-project/vllm/blob/783921d889f942d6ec121e84d8eaa4704e5e0f27/csrc/quantization/vectorization_utils.cuh#L19-L52)
as well as changing
[reduction reads](https://github.com/vllm-project/vllm/blob/783921d889f942d6ec121e84d8eaa4704e5e0f27/csrc/quantization/compressed_tensors/int8_quant_kernels.cu#L156-L182).
The [released target](https://github.com/IBM/swe-kernel-bench/blob/d3c2fb0179f9de8ab242b6b83eeb4da96a1797b1/src/swe_kernel_bench/entries/vllm-project_vllm/20331/e0/target.py#L54-L96)
omits that additional write branch. Its six dynamic device sections
differ from Git, while all six old dynamic sections matched. The
extraction sweep and initial disassembly are exploratory evidence.
All runs here use new seeds. No additional PR or detection count.

## Counterfactuals

Use NATIVE.md sources and bindings, compile options and SM target.
Check both pinned revisions and assert that removing the two additions
to the helper header recovers the exact old bytes. Rebuild the six
interventions twice from separate directories and compare device sections.
Archive SHA-256 of each input and binary. Disassemble at fixed versions.
The recorded static instruction count before the first barrier refers
only to addresses. It includes alternative blocks. Never use it as
the number of executed loads or transactions.

* A two-by-two design. Old, read (new CUDA file, remove only the aligned
  write shortcut), write (old CUDA file, new header), new. The new read
  helper is unused on the write-only path. Include the two released
  extension binaries, and a duplicate of the Git parent. Compare every
  same-block pair for read at each level of write and vice versa. Show
  (new − read − write + old) normalized by old as a paired interaction.
  The read change should account for most of the FP32 harm if the
  extraction is faithful. The log will also preserve tiny or opposite
  effects of the second change.
* Use the new write with read widths 4 and 8 to test the previous
  observation on Git. For a stricter diagnostic change only the mapping
  in the already aligned read loop, using an explicitly unrolled scalar
  loop in **both** builds. For logical group i and subscript j, read
  16i+j (consecutive) or i+jH/16 (striped). Verify bijection in CPU tests.
  Both process 16 elements per active reader for H≤4096. They keep the
  same assignment count per thread for all widths. At H=4096 all 256
  threads read. When H is not divisible by 16 or the base is displaced,
  neither modified branch can execute. These are negative controls for
  machine code and register allocation effects in unchanged branches.
  Compare consecutive against the Git new code as a rewriting check.
  A benefit of striping at H=4096 that does not require more readers
  would weaken an explanation based solely on fewer participating
  threads. These interventions also affect code generation. There are
  no device counter measurements or claims of particular cache behavior.

## Grid and decisions

* Symmetric only, 4096 rows, H in 512, 1023, 1024, 1025, 1536, 2048,
  4095, 4096, 4097, 8192. For H of 1024 and 4096 also test the matched
  offset 1 in both buffers from ALIGNMENT.md. Add two short inputs of
  128 rows with those widths at offset 0. This gives 14 shapes or
  alignments times FP32, FP16 and BF16 per process. Primary inspection
  uses 4096 rows, H of 1024 or 4096, offset 0. Preserve all 42.
* Draw Gaussian matrices once per process. Round to BF16 then through
  FP16 to enable bitwise-matched input values. Slice the same matrix for
  every shape, prove equality of all conversions and record checksums.
  Verify every element of the INT8 result and the FP32 scale against the
  NATIVE.md PyTorch reference, and every arm against the first parent.
  Fill all outputs with sentinels before replay. Ensure separate output
  storage, equal input and output offsets (in elements), immutable inputs.
* Fresh process per pass, three passes. CUDA graph per arm, 31 randomized
  complete event blocks, separate scratch preparation and immediate
  repetition. Hold processes 1 and 2 for paired 95% percentile intervals.
  Apply the same 1.10 speedup and 20% loss criteria, require A/A within
  (1/1.05,1.05) or under 2 µs in all passes and valid checks. Separately
  flag equivalence of ratios only when both intervals lie strictly
  inside (1/1.05,1.05). No adjustment for multiple tests. No model or
  statistical population claims from these 42 correlated cases.
