# If every row runs once, can the sum reveal a slowdown the mean misses?

A companion check chosen **after** the [geometric mean results](AUGMENT.md).
Keep all 17 paired panels and their exact held inputs. Retain the
original admission and report explicitly if the alternative total-time
gate would already reject before any extra tests. Compute the speed
from the sum of marginal median parent times divided by the sum of
marginal median merged times, as in [the original study](RETENTION.md).
This is an accounting model of one invocation of each row with equal
frequency. It does not time a concatenated sequence or estimate serving
latency. The total can differ from the geometric mean through workload
weighting and through marginal versus paired estimates.

For a fixed PR and process, define O and N as the old and new sums over
the public panel P. The gain is at least 1.10 when 10 O − 11 N is
nonnegative. Each additional distinct input i contributes 10 oᵢ − 11 nᵢ.
If the initial margin plus all negative contributions is nonnegative,
every augmentation retains the required gain. This is exact for any
number of additions up to 16. For a fixed size use the smallest margins.
The subset achieving the lowest speed ratio may be different from
the one achieving the lowest signed margin.

Check the result by enumerating all subsets. For each size k retain
a witness for the minimum speed ratio a/b. Its optimality certificate
is that b O − a N plus the k smallest b oᵢ − a nᵢ equals zero.
Use integers in a common power-of-two unit. Count rejections and missed
alarms relative to the geometric mean for the **same** supplemental
subsets, with the original admission fixed. Also report the worst
single addition by each measure, adding only confirmed losses and
adding all 16. Check the per-workload 20% cap in addition to each
aggregate on exactly the same timing blocks.

As a sensitivity, compute a conservative lower bound using each
old median's lower endpoint and the new median's upper endpoint in
each confirmation. Include both old references and both processes.
Expand the simultaneous family of AUGMENT to include three marginal
times and the two existing ratios. Across 659 planned comparisons
and two processes, two tails and five statistics this gives 13,180
one-sided statements. Ranks remain 4 and 28 out of 31. On the joint
event these pointwise bounds cover all sums, ratios of positive
sums and all subsets. Keep the original requirements for a simultaneously
confirmed loss. Do not use outcome-dependent selections as real testing
policies. No inference on unmeasured inputs.
