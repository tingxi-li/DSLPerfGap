# The TOP_K change inside llama.cpp

After reading the I results on A100, this experiment asks if the additional
losses on the same PR survive when changing the execution path. This is a
diagnostic. No new PR, no retrospective change of gate, no replacement of
the graph exclusions in GGML_AMENDMENT.md. The H100, RTX and GB systems
from discussions of this change are not being measured.

## What the developers actually ran

The [merged PR](https://github.com/ggml-org/llama.cpp/pull/28713) reports
527 successful comparisons in test-backend-ops on the patched side, and
describes a 1,027-shape performance study with graphs on and a 1,024-run
cap. The [repository perf grid](https://github.com/ggml-org/llama.cpp/blob/71ad0590f4808b6202f9213d166913858c73b1bc/tests/test-backend-ops.cpp#L12213-L12256)
is different. The [commit](https://github.com/ggml-org/llama.cpp/commit/71ad0590f4808b6202f9213d166913858c73b1bc)
adds exactly 40 TOP_K performance entries to that file and two correctness
cases. The [project](https://github.com/ggml-org/llama.cpp/blob/71ad0590f4808b6202f9213d166913858c73b1bc/CMakeLists.txt#L169-L170)
enables graph support by default. The ggml-only CMake invocation in I
does not. Keep the CUDA compiler, CCCL 3.3.2, target and architecture from
I, with no version comparisons.

* Build the entire test-backend-ops target with the unmodified old and new
  CUDA implementations. Use the same **merged** test file on both. The only
  differences between trees are then four upstream CUDA files. Verify
  normalized commands for those units and the test file. Build Release,
  graphs on, CPU backend present for the reference, no OpenMP or networking
  dependencies. Keep the binaries for the validation and stock timer.
  One additional test binary on each revision changes only the perf graph
  capacity from 8,192 to 1,024. This is an approximation to a reported
  cap. No claim of a matching benchmark suite, machine, or random arrays.
* In the project runner invoke **test -b CUDA0 -o TOP_K**. Retain all
  records including failures and unsupported cases. Its [numerical check](https://github.com/ggml-org/llama.cpp/blob/71ad0590f4808b6202f9213d166913858c73b1bc/tests/test-backend-ops.cpp#L6924-L7046)
  handles ties. In **perf** mode select the union of all 40 added tuples
  and both of the named sampling shapes at width 151,936. This includes
  both appearances of (4096,16,16) and (1000,16,16). Keep all 44 results,
  aggregate duplicates by median latency within each executable first.
  Test the stock graph-enabled runner and the capped runner. For the capped
  runner, also set [GGML_CUDA_DISABLE_GRAPHS](https://github.com/ggml-org/llama.cpp/blob/71ad0590f4808b6202f9213d166913858c73b1bc/ggml/src/ggml-cuda/common.cuh#L1286-L1292)
  at runtime on the **same** executable. Retain actual run counts. This
  measures [wall time](https://github.com/ggml-org/llama.cpp/blob/71ad0590f4808b6202f9213d166913858c73b1bc/tests/test-backend-ops.cpp#L1634-L1718)
  over a repeatedly submitted GGML graph, including path selection and
  graph construction. Enabling graphs does not force capture of every call.
* Three independent passes for perf. Preselect first old then new, reverse
  in pass 1, old then new in pass 2 for each setting. Rotate the order of
  settings. Report the ratio by pass. Require all three >1.20 for a
  consistent loss, or all three <1/1.10 for a consistent gain. Compute
  admissions separately for the 40, 2 and 42 dimensions. The benchmark
  creates its own inputs with random_device. Use these comparisons for
  sensitivity, never as 31 matched blocks or for assigning the main label.
  The unmodified correctness mode needs one pass per revision.

## Hold the tensors and the operation constant

* Repeat every one of I's 204 tests for #28713, preserving the input seeds.
  Bind the original TOP_K launcher objects from the two full project builds.
  The graph guard in [argsort](https://github.com/ggml-org/llama.cpp/blob/a11f57ba93797579a5d1855ee216a31f10242676/ggml/src/ggml-cuda/argsort.cu#L80-L145)
  can change the multi-row baseline during capture. Use the same binary
  and tensor for direct vs replay. Keep both timer results and the kernel
  names available in graph nodes. Do not use CUDA hardware counters.
* The [merged launcher](https://github.com/ggml-org/llama.cpp/blob/71ad0590f4808b6202f9213d166913858c73b1bc/ggml/src/ggml-cuda/top-k.cu#L299-L336)
  allows overrides. For bitonic, reset its unconditional width cutoff from
  512 to the earlier 1,024. For a separate intervention only, raise the
  row cutoff from 1 to INT_MAX so multi-row calls between widths 1,025
  and 4,096 go through CUB sort. This latter intervention can disable a
  second branch between 513 and 1,024, so use it to explain cases only
  in [1025,4096]. Neither is a proposed patch. Use unrelated widths as
  controls. Avoid applying the second intervention to the widest inputs.
* Densify the boundaries using all combinations of widths 511, 512, 513,
  520, 1000, 1023, 1024, 1025, 1100, 2048, 3000, 4095, 4096, 4097 and
  rows 1, 2, 16, 107, 108, 109, 128, 256 with k=16. Test each unique
  tuple once. Keep the 204-case subset distinct. Run the old arm twice
  in each block. Verify sets of unique indices including multiplicity,
  also save ordering checks before and after direct and replay timing.
  Shuffle arms within 31 paired blocks, sweep 256 MiB before each call,
  launch three processes, shuffle cells. Use I's rule for gains and losses,
  check a +2 microsecond floor and an A/A tolerance of 5% or 2 microseconds.
  For a conservative lower bound over all main ON loss comparisons adjust
  for all cells, modes and both held processes. Compare to I without
  extending the original denominators or interpreting the change between
  I and this extension as a completely isolated graph flag intervention.

### Additional one-column test before graph-enabled measurements

The graph-disabled build in I already showed a loss at one row, k=40,
width 4097. Add a third single-parameter control at widths 4095, 4096,
4097, moving the CUB fallback cutoff from 4096 to 4097 on the new side.
This should change only the one-row 4097 call. In 36 separate cases,
use k of 1, 8, 16, 40, 256 or 1024, and either one row or two. Start
with the same 4095 unique nonnegative scores. Append a -1 and then a
-2 without changing the correct index set. Verify original prefix and
target hashes across these widths. The two-row cases should retain the
changed multi-row dispatcher. These controls are in addition to 294
primary and extended shapes. Include all 330 in the family adjustment.
