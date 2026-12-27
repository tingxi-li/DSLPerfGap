# A developer benchmark followed by a documented TopK regression

## Scope and provenance

This is a retrospective case. Its reported failures are known, and the
shapes guide the controls. Do not count either change in the original
174 or the separate 40. One causal episode contains two Git edges.
[PyTorch #60314](https://github.com/pytorch/pytorch/pull/60314) lowered
the declared maximum threads per block and the launch cap of gatherTopK
from 1024 to 512. [PyTorch #63431](https://github.com/pytorch/pytorch/pull/63431)
raised both limits. PyTorch imported these changes on its main line.
The API merge bit is false. Use first parents of the actual landings, the
[import comment](https://github.com/pytorch/pytorch/pull/60314#issuecomment-865602229)
and [later confirmation](https://github.com/pytorch/pytorch/pull/63431#issuecomment-901267210).
[The source index](bounds_sources.csv) records 14 files at each revision.
Within each adjacent pair only TensorTopK.cu changes in the extracted code,
and its two limit constants are the entire diff. Intervening changes
include a stride fix and a no-return atomic helper. Compare each to its
own parent. The inverse edit is a replication within the same code family.

[The public timing image](https://user-images.githubusercontent.com/22803332/122624922-46978780-d057-11eb-9b52-d5786da432c0.PNG)
has SHA256 c6368b8e8d27dd84795060526c24e61d51f27ccdeac62d3b44e94c1fdf92d302.
[The later script](https://github.com/pytorch/pytorch/files/7003077/topkwsyncs.zip)
has archive SHA256 0344963eaf6230ea173ae9534e043bf00bd59ff989a90599dabcf77c9e41add1.
The [transcription](bounds_evidence.csv) keeps all eight Titan V table
rows in ms and all four examples in the later report. The original
report already includes two losses. It specifies k=32 and no explicit
axis. Use the last axis, largest, FP32 and sorted as the main reconstruction.
Precision and ordering were not reported. Show all crossed FP16/FP32
and sorted/unsorted alternatives. Do not infer exact call counts.
For the later inputs reproduce rank, precision, k and sorting flag
from the script. Use inference only. The reported historical differences
came from a container comparison. Do not run that comparison or equate
the reported percentages with pure code effects.

## Independent builds, fixed toolchain

Use the historical gather, radix, scan, offset, shape-collapse and
bitonic sort code with a small C ABI in place of the ATen registration
and allocation layers. Use the same local C10 scalar types and macros,
CUDA 12.8 compiler, torch headers, flags and sm_80 for all arms. The
wrapper is limited to contiguous dense inputs of ranks one to three,
32-bit offsets and k up to 2048 when sorted. Use the original last-axis
launch formula and original bitonic sizes and specialization rules,
including the one-slice path. CUDA graph names and dynamic launch
parameters must match the assembler symbols and intended grid. Record
ptxas register, spill and stack diagnostics and digests of cuobjdump
instruction words. These describe the binary, not dynamic traffic or
measured occupancy. No counters. Device work is the scope of the
comparison. Direct eager dispatch and output allocation are outside.

For each edge orient time ratios as **512 over 1024**. Measure both
originals, a duplicate 1024 implementation with separate output, and
the 1024 implementation run at a cap of 512. The latter changes the
launch only. Compare it against the original 1024 arm and compare the
actual 512 implementation against it. There is no 1024 launch of a
512-limited binary. A bound-only comparison includes all differences
in generated code. No inference identifies a unique machine instruction.
Check the total ratio separately. Ratios of medians need not multiply.

## Grid and checks

All 372 inputs are specified in [the grid](bounds_grid.csv). In addition
to the 62 reported shapes and crossed controls, run an independent-row
sweep and a sweep near warp and launch cutoffs, each at k=32 sorted.
Drop exact duplicate settings after their first occurrence. For the
volume panel hold 4,194,304 flattened elements fixed per dtype. Cross
13 row widths with k=32 or k=width/8, unsorted. Match input hashes on
common counts within a process and dtype. Use normal random inputs.
Timings use fresh random seeds and process instances per panel. Identical
seeds across panels are deliberate for matched shape controls.

Record exact sorted scores against a full descending sort. Re-sort
unsorted values before checking, verify every index is distinct within
its slice, in range, and points at its value. Allow different valid
indices under ties. Record duplicate scores, kth boundary ties and
actual index agreement. Check sentinels, immutable inputs and duplicate
output equality. Recheck after cold and immediate-repeat timing. A failed
condition stops the run and is retained before recovery. Smoke uses
the fourth seed group and every case, without timing.

## Analysis

Use 31 paired blocks with randomized arms per block per process. Measure
one graph replay after a 256 MiB scratch write and separately following
a first replay. Record input preparation and capture time. Process zero
provides a screen only. Confirm a loss only if both later processes clear
1.20 at their paired-median 95% bootstrap lower bounds on both original
1024 denominators. A gain needs both upper bounds below 1/1.10. Require
the duplicate ratio median within a factor of 1.05 or absolute gap below
2 microseconds in both processes. Apply the same rule to the launch-only
contrast. For the declaration contrast compare to the single matched
runtime cap under the same drift check. Repeat using simultaneous order
bounds for 372 inputs, two schedules, two edges, two confirmations,
five numerator/reference pairs and three endpoints. Also check a 2
microsecond increment floor. Show the count of public reversals,
confirmation on each field configuration and the controlled contrasts.
A classified loss on one setup does not establish a project-wide rate.

Rebuild via experiments.merge.bounds_source (after aten_frame), then
bounds_build. Use experiments.merge.bounds with each of the four part
names, each of three run numbers and separate processes. Commission with
--smoke and --out outside the results directory before timing.
