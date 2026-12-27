# O · Where the per-row warp reverses

A mechanism follow-up to PyTorch [#43354](https://github.com/pytorch/pytorch/pull/43354).
We saw the first L screen before choosing this change and these inputs.
The 4096 × 256 proxy in L is ours. No author benchmark is inferred.
O adds neither a new PR nor a prospective testing-method validation.

## Sampling and projection

Use every graph from three named [SNAP](https://snap.stanford.edu/data/)
sections with applications outside social-network analysis. These are the
road, web and citation sections (3, 4 and 3 graphs). Cite Jure Leskovec and
Andrej Krevl, *SNAP Datasets*, June 2014, and the references at the
individual [dataset pages](https://snap.stanford.edu/data/). Pin the bytes
and headers in snap_sources.csv. Take the ordered pair set as supplied,
including self-loops. Check that the road files already contain both
orientations. In increasing ID order use one row for each endpoint,
including zero in-degree sources and excluding unused numeric IDs.
Use destination as row in adj_t. Store only hashes and summary statistics.
These are real count vectors. No vertex features, graph model or request
frequencies can be inferred from them.

Pair each vector with its ascending sort, one fixed PCG64 permutation and
an evenly spread vector at the same N and M. The first two controls keep
the full histogram. For the third, prefix j is floor(j M/N). Do not
treat rearrangements as draws from a population. The row-vector hashes
and the sorted histogram hashes are frozen before running.

## Intervention

The old kernel in L assigns a single thread per input. The new assigns
one warp. Keep the L machine code for the primary comparison. Cross both
kernel functions with both original grid sizes by changing just the grid
field of a CUDA graph node. Read back the function, arguments and geometry
before instantiation. Both grids are already 2048 blocks for N >= 1048576.
Those rows and the duplicated old kernel are controls. Also regenerate
the new code with its five uses of C10_WARP_SIZE changed to 1, 2, 4, 8
or 16. These are explanatory variants with their matching grid formula.
They are not historical alternatives. All use 512 threads per block.

At N in {4096, 32768, 1048576}, hold output length at 4N and double the
nonzero run length from 4 to 4096. Test contiguous, strided and permuted
placement. Supply the identical all-four case once. Separately increase
one row from 4 to 262144 by powers of two at N=1048576. Take one element
from each of h−4 other rows so no row disappears. Reuse all-four.
Report the first observed crossover and any later exceptions with the
entire trajectory. The sum of within-32-row maximum degrees and the sum
of ceil(degree/32) are analytical proxies, never measured counters.

## Boundaries and tests

Every row gets a single-node replay with precomputed prefix and guarded
output. For 10 raw vectors and both L anchors also capture unmodified
PyG 2.7.0 ptr2index with known output size. This includes arange, diff,
inclusive sum, output allocation during capture and index_select. Replay
times only GPU work. A process-local C++ override of the innermost CUDA
repeat_interleave.Tensor selects the L fragments or passes through to
the installed native implementation. The installed Repeat.h, all
non-target model code and compilation environment are fixed. Compare
stock separately. Counts are validated nonnegative and sum to output
length on CPU before constructing the tensors. Never use this historical
harness on unvalidated inputs. It is only loaded into the study process.

Exact comparison against NumPy repeat at warm, capture and end, intact
inputs and guards for the isolated kernel are required. In one session
per pass randomize vector order and phase order. Randomize arms in each
of 31 blocks, sweep 256 MiB before every timed arm. Experimental unit
is a graph or a controlled input, not a block. Report medians of paired
new/old ratios and deltas. Screen on pass 0. Require both independent
confirmation passes' sign intervals fully above 1.20 or below 1/1.10 for
harm or gain. Report the 2 μs floor, A/A control and stronger multiplicity
sensitivity alongside this test. For the latter count all 163 primary
ratios in both confirmation sessions. Crossed-grid and intermediate
group sizes are diagnostics. No independent population inference is
based on these ten graphs.
