# Static occupancy control for RTX 6000 Ada

This supplementary protocol follows the feasibility check on GPU 0. No
Ada timing of the #60314 intervention had been inspected at design time.
The archived A100 experiment remains infeasible. Four 512-thread blocks
require 2,048 threads and the SM89 device permits 1,536 threads per SM.

The GPU 0 probe of the loaded functions, at 512 threads and zero dynamic
shared memory, returned two blocks per SM for the prior binary and three
for the landed one. The compiler reported 41 and 40 registers respectively.
Confirm this on each board. The allocation step can make this one-register
difference consequential. The driver quantity is a static upper bound.
No achieved occupancy, counter or causal mediation estimate is available.

## Design

Retain all 288 original inputs, their random seeds, data generation, order,
two preparations, duplicate controls, 31 timing blocks, three processes
and 72-case preflight per group. Assign each dtype × width group to one
card with the existing duration-independent tie break. Use exactly the
original binaries used in the bounds experiment. Keep the original 432-row
FP32, width-32768, sorted k=32 anchor. Use the actual 142 SMs in the
idealized exposure flag, comparing ceil(m / 284) to ceil(m / 426). The
anchor needs two waves by either calculation.

Intervene on the landed binary. Find the greatest dynamic allocation D
with a three-block bound, requiring D−1 and D to allow three and D+1 to
allow two. Require the prior 512-thread launch to allow two at D and D+1.
Change only the unused dynamic-shared allocation on the selection node.
Retain native launch and sort checks, per-block limits, parameter and
input hashes, guards, ties, correctness and exact-output requirements.
Reject the experiment on a device that fails these checks.

| Contrast | Numerator | Two independent baseline captures |
|---|---|---|
| total | landed 512 | prior 1024 |
| launch | prior 512 | prior 1024 |
| declaration | landed 512 | prior 512 |
| below | landed D−1 | landed D |
| restrict | landed D+1 | landed D |
| placebo | prior 512 D+1 | prior 512 D |
| before | prior 512 D | landed D |
| after | prior 512 D+1 | landed D+1 |

Use the decision function and simultaneous family from the archived study.
Both baselines and both fresh confirmation rounds must clear each bound.
For the conjunction require a gain in declaration, losses in restrict and
before, and bounds strictly inside ±5% for below, placebo and after. Give
both ordinary and simultaneous labels. Report both preparations separately
and all settings, including unresolved and unstable controls. These results
are an architecture-specific diagnostic outside the primary PR denominator.
