# M2d. One-token transitions on the same requests

Supplement to [the grid and reduction intervention](DECODE_SPLIT.md),
chosen before collecting M2d times. Keep both models and both copy counts
separate. Match by process and VCSum request, never by position in the
experiment. Verify document identity, valid result and stable controls at
each end. Use the four adjacent length pairs on the menu.

| Length | Page count | Max pages per partition at S = 4 | Max at S = 64 |
|---|---|---|---|
| 64 to 65 | 1 to 2 | 1 to 1 | 1 to 1 |
| 255 to 256 | 4 to 4 | 1 to 1 | 1 to 1 |
| 256 to 257 | 4 to 5 | 1 to 2 | 1 to 1 |
| 4096 to 4097 | 64 to 65 | 16 to 17 | 1 to 2 |

For each arm compare the two per-request median times. For the PR compute
the old-to-new paired median difference **within each length**, then take
the change between lengths. Positive means that the extra token makes
the landed code more costly relative to the parent. Use the same definition
for old-to-duplicate and new-to-duplicate contrasts. The block orders are
independent across lengths so there is no matching within a request across
clocks. Use the two confirmation processes in the same way as M2d. Include
all possible duplicate endpoint substitutions independently at both ends
in the envelope, even a switch in which graph is the reference.
Keep the primary and alternate controls separate.

Adding the token can also change the first-layer values, cache length and
the page table. This characterizes a workload transition. Only the separate
fixed-length four-way intervention holds data and addresses constant.
