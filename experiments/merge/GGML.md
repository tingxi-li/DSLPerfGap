# I. CUDA row operations in llama.cpp

Additional replication after seeing A–E, public sources, the reported
numbers and part of the model results. No timings from this GPU for these
implementations were available when fixing this design. This is a new
project. Never pool its results with the primary sample. Two of its PRs
touch the same scan and two affect RMS normalization at different times.

## Inclusion and scope

We sought an alternative CUDA inference engine and inspected a GitHub
search on merged titles containing CUDA and optimize. Then selected files
for row-wise reductions, scans, statistics, indexing and selection. Use
the explicit twelve paths in [ggml_frame.py](ggml_frame.py), the
[fixed revision](https://github.com/ggml-org/llama.cpp/tree/237d04487aef89b40e1b564bda5843308ac71b48/ggml/src/ggml-cuda),
first-parent, no follow, and the title regex there. This is a purposive
frame. Some changes entered through refactoring or titles without any of
these words. The search does not describe the entire project.

Of 105 commits, retain all 12 matches in ggml_revisions.csv. Check the
squash or merge SHA against GitHub. Three exclusions are build / FP16
guard work and a Hopper-only launch feature. Take the first parent and
the merge of each of the nine remaining PRs including #25929, motivated
by ROCm but changing code used by NVIDIA as well. The separate
[attempts note](attempts/ggml/README.md) records pre-measurement changes.

| PR | Anchor, extents in GGML order | Reason for choosing the call |
|---|---|---|
| [10441](https://github.com/ggml-org/llama.cpp/pull/10441) | Argmax 32 × 10 | First table row |
| [15132](https://github.com/ggml-org/llama.cpp/pull/15132) | Row sum 4096 × 10 | Within the discussed Gemma3n range |
| [15715](https://github.com/ggml-org/llama.cpp/pull/15715) | RMS and multiply 4096 × 1 | Broadcast one scale vector |
| [18343](https://github.com/ggml-org/llama.cpp/pull/18343) | Cumsum 152000 × 1 | Reported fallback length, standard CUDA build |
| [18362](https://github.com/ggml-org/llama.cpp/pull/18362) | Cumsum 128 × 128 × 4 × 4 | First table row, numerical caution below |
| [18930](https://github.com/ggml-org/llama.cpp/pull/18930) | Argsort 65000 × 16 | Ascending, first table row |
| [25929](https://github.com/ggml-org/llama.cpp/pull/25929) | Gather 512 rows of 4096 from 8192 | Sufficient parallelism to invoke vector path |
| [28713](https://github.com/ggml-org/llama.cpp/pull/28713) | Top 40 from 151936 × 1 | Vocabulary shape from the project tests |
| [33137](https://github.com/ggml-org/llama.cpp/pull/33137) | BF16 RMS 3072 × 1 | First table cell |

Compile the actual translation units without editing the two upstream
implementations. CMake supplies the compilation definitions in Release
mode. Use pinned CCCL 3.3.2 headers (the same revision as the append
study) for all builds, SM80 and the same NVCC. Compile GGML base, the
original CUDA context including its memory pool, and the operators.
Omit unrelated host sections at link time. Expose the entry point in
ggml_call.cu to bind a caller stream and give the historical launchers
GGML tensor metadata over preallocated PyTorch buffers. Each library
gets its own context. Timings cover the operation including its temporary
storage and device copies. No graph scheduler, model execution or allocator
for inputs and outputs. Both sides must link and their normalized command
digests must match before any results can be used. These are A100 calls
through the original operation, not full-project tests or remeasurements
on the published devices.

## Tests and decision rules

* Freeze the 439 unique PR-by-input pairs in ggml_inputs.csv. For each
  PR execute the one anchor first, shuffle 16 alternatives and separately
  shuffle supplementary cases. Run three times in fresh workers. In the
  first 17, compare the COHORT.md queries directly using rank_grid and
  strategy_rows. Size is width × logical rows, using requested row count
  for gather. Width is columns. Use the source-derived launch strata
  in ggml_design.py. Preserve the permutation for all other devices.
  This tests the same ideas with source-informed strata on a new project.
  The exact bound of 216 rows in #15132 and 108 rows in #28713 is for this
  A100, so both are proxies on other GPUs.
* Match all numeric before/after table extents in four PRs, with 22 rows
  and 16 unique inputs. Preserve the public device and direction in
  ggml_public.csv. Separately extract the matching operation and precision
  from the performance section of the seven corresponding merged
  tests/test-backend-ops.cpp files that have such cases. The test hashes
  and line links are in ggml_origins.csv. TOP_K has 173 entries and 171
  distinct tuples. Weight each distinct tuple once. The project performance
  section, the public PR table and the 1027-shape sweep mentioned in #28713
  are different. Only reproduce test parameters and operation attributes,
  not every generator, benchmark loop, epsilon, compiler flag or device.
* For each of the two full panels compute the geometric mean speedup and
  worst ratio in every process. Apply 1.10 and 1.20 as in AIR.md, first
  in the screen and additionally in all three. Evaluate the other 16
  core inputs excluding any covered cases. Tabulate the external timings
  separately using the same rules when interpretable. A public timing
  does not establish a CI gate. Never select using a pooled panel.
* Primary timer is the direct launcher with the standard 256 MiB sweep.
  Compare also graph replay after the sweep. Within each process keep
  the same data for 31 paired blocks with old, a duplicate old, and new
  in random order. Change seeds between processes. Each interval is
  conditional on those inputs. Use all original numerical checks and
  the primary 1.10 screen, requiring both later 95% lower bounds above
  1.20 for a loss. Also give the upper-bound gain test, the sign bound
  with per-PR Bonferroni, and independent old controls. For time budgets
  charge input setup, correctness, both timers, A/A and telemetry through
  the end of the trial. This overstates direct-only timing cost.
* The original #18930 multi-row DeviceSegmentedSort path has no capture
  guard. Use direct only at width >1024 and multiple rows. No imputed
  graph result. For #28713 stream capture can select a different CUB
  primitive as seen in the [merged dispatcher](https://github.com/ggml-org/llama.cpp/blob/71ad0590f/ggml/src/ggml-cuda/argsort.cu#L82-L110).
  Record graph node kinds, device kernel names where available, blocks,
  grids and dynamic shared memory via CUDA runtime introspection. These
  describe capture only. No hardware counters or dynamic occupancy claims.
* Construct unique random rank permutations for argmax, ascending argsort
  and top-k. Require exact indices, with equality of sets for unordered
  top-k as [specified](https://github.com/ggml-org/llama.cpp/blob/71ad0590f/ggml/include/ggml.h).
  Require exact gather output against index_select with random or constant
  indices. Compare positive FP32 sums/scans and RMS on normal inputs with
  eps 1e-5 and optional normal scale to FP64 references rounded to output
  precision. Require pointwise error ≤ 1e-4 × (1 + |reference|) for FP32
  and ≤ .008 × (1 + |reference|) for BF16. Apply the same comparisons
  against old. Validate input preservation, old/old and amount of exact
  agreement. Poison output buffers before each phase and check again
  after measurement. Do not time a mismatched initial or captured output.

## Cumsum diagnostic

[The later stride change](https://github.com/ggml-org/llama.cpp/pull/33576)
explicitly rejects non-unit innermost strides. The earlier kernels also
ignore them. Use contiguous inputs only, including the 26 dimensions shared
by both changes. The #18343 fallback code is not ordinarily invoked here.
A [subsequent synchronization fix](https://github.com/ggml-org/llama.cpp/pull/18448)
changes barriers in both the unrolled fallback and CUB kernels. Treat
#18362 as diagnostic even if a finite set of numerical checks succeeds.
Report the result with it included as a sensitivity analysis. The 18343
ordinary path remains eligible. Do not label the repair as another
optimization.

For the additional scan comparison, disable the CUB selector in the
translation unit of both revisions of #18343 while retaining exactly the
same logical input. Exercise both #18362 builds at their normal dispatch.
Also take the repaired cumsum source at 5fa66c6e6, verify byte identity
of its first parent's file to #18362, and use the same #18362 merge
objects and flags, with or without the CUB selector. Test all eight arms
on ten draws each in direct and captured execution per process. Record
every reference mismatch. In this diagnostic only time controls validated
on all ten draws, excluding the two arms with the known synchronization
concern regardless of their outputs. Report the effect of the repaired
implementation as a joint intervention. This cannot prove correctness or
a performance effect of the original unguarded path.
