# Same storage, different tensor rank

## Historical scope

Paddle [#40941](https://github.com/PaddlePaddle/Paddle/pull/40941) used
three vectors at k=5000. The sorted binding in this study also uses a
vector for the one-row path. Multiple rows are matrices. The sorted
radix path gathers the indices through a one-dimensional index vector.
The physical contiguous buffer may have one leading row. This is
different from declaring a matrix inside the historical operator.

Three days later [#41296](https://github.com/PaddlePaddle/Paddle/pull/41296)
limited entry to the fast path to rank one. The PR body explains the
dimensional restriction on the indices used by the gather step. In the
[landed change](https://github.com/PaddlePaddle/Paddle/commit/3b686b189e81f57455abb6737b581d306987bbae)
the sole edited line changes the test on input height to a test on
input rank. We checked the PR and its merge SHA via GitHub on 2026-12-26
and compared the file to Git first parent 16bfcd18ada44866104b265f9970aeaaed389b34.
PR body SHA-256 with raw line endings is
9c9d8569212793ab50b0f6d77adfce1129f6135440831427cc3b34581bebbc72.
The later optimization [#45312](https://github.com/PaddlePaddle/Paddle/pull/45312)
operates on matrices here, including one-row matrices, under the changed
predicate. No performance complaint is inferred for #41296. It was a
bug fix and does not enter the optimization sample.

## Test

The earlier results on #40941 and #45312 are known. On the single
post-fix commit, present the same bytes as N, 1 by N and 1 by 1 by N.
Keep FP32, last axis, largest, sorted and one physical row. Preserve
the same input, output and workspace addresses across the three ranks.
Use the exact post-fix branch and pass the dimensions to it in one
standalone binding. The same FP32 source extraction as for #40941
applies, including the non-instantiated half compatibility shim.
Check names, launch parameters and copy nodes. Require a duplicate
matrix with separate buffers. Include the parent of #40941 and the
landed #40941 for the vector to verify path continuity, using their
original binaries. No rank-two execution of the pre-fix radix branch.
Compare the rank-three control with rank two. Both take the matrix path.
All six procedures must return identical exact values and indices,
leave the input unchanged and preserve sentinel guards.

Use the 10 one-row held settings of #40941, the three public widths
crossed with k of 1, 8, 32, 256 and the original 5,000, plus the
four one-row examples of #45312 and the four distinct decoder vocabulary
sizes in WARPER across its ten k values. These last sizes use synthetic
permutations, not decoder activations. Use 1 through N independently
shuffled for each repetition and width. Keep a fixed vector across k,
with a separate seed for commissioning. This menu probes transfer to
a different rank and k at those sizes. Do not reclassify original PRs.

Use 31 random-order blocks in each of two preparations (separate first
call after a 256 MiB write, immediate repeat) in each of three fresh
processes. No view creation, sorting of references or copies to the
input inside the events. Use process 0 as a screen only. For the primary
endpoint take vector time divided by matrix time on #41296. Require both
matrix references in both confirmation processes, all medians of the
two-reference check within a factor of 1.05 or less than 2 microseconds
apart. Apply the same test to the rank-three control and to the old
vector comparison (landed #40941 versus its parent, one denominator).
Require all lower bounds above 1.20 for slower and all upper bounds
below 1/1.10 for faster. Also count cases with all intervals within
(1/1.10,1.10). Retain invalid and unresolved cases. For sensitivity
allocate 0.05 over 69 tests, two confirmations, two tails, two schedules
and five contrasts per case. Use within-process paired ranks conditional
on the block assumptions as in TAIL_ORDER. Report both preparations.
A difference between rank one and rank two is an effect of the declared
shape on this historical operator. It is not a timing of the bug fix
relative to invalid rank-two output from an older version.
