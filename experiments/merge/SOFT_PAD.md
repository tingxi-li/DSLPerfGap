# Which Softmax columns need to be written?

## Trigger and scope

This is a follow-up on one site after the first [late normalization probe](SOFT_ROUND.md).
The unmasked all-zero input has no tiny numerator at any **valid** position.
At that input the #31821 division control still slowed when the parameter
changed from 2^-64 to 2^-140. Do not count the first test as a clean
negative control. This follow-up was designed after seeing that result.
Use three distinct new images plus another smoke image. Preserve 9,216 by
144 FP16, site 454 on Swin-B 384, both historical changes and both schedules.

For this row length, #30217 checks the element offset before scalar division.
Paddle #31821 instantiates the four-element vector path. A warp covers
two sets of 128 columns. It forms a vector of four quotients, then checks
whether to store the vector. Each row has 112 possible padded elements.
These have minus infinity as their input and zero exponential. The source
order does not guarantee their execution. We will test if changing the
operand on the discarded part alone can change latency.

## Split the control

Replace one scalar by two scalars and a split column, all read from the
same device address on every replay. Use the flattened column computed by
the kernel. The split is 144. On each side preserve the numerator when the
parameter is negative, otherwise substitute the chosen parameter for a
numerator below 2^-35 only. Change nothing in the sum or exponential.
Independently cross keep, zero, 2^-64 and 2^-140 on the left (valid) and
on the right (padding). The same graph, allocation and branch outcome of
the sign test apply to all nonnegative pairs within an implementation.
Do this for division and for explicitly rounded reciprocal multiplication.
Keep historical parent, duplicate parent and original merge comparisons.
Use the same five input scores as in the previous probe. As a separate
source intervention in #31821 alone, move the existing bound check to
just before constructing the temporary vector. Compare this early check
directly with the merge. This changes the executable and may change
scheduling. It must retain exact outputs. No general repair claim.

Check all results with the previous high-precision agreement and mass
rules. Require exact replay and unchanged guards and input. For each of
the two controls, all 16 timed parameter pairs must give exactly the same
stored outputs. The division control at keep/keep and early-check arm
must exactly match the corresponding merge. Count differences of the
reciprocal form. Outside timing use a mark of 1 on each side in turn.
Only left marks may modify stored outputs at width 144. Independently
test the split on a 256-wide row by explicitly appending 112 copies
of minus infinity. Use that same compiled specialization. Require the
first 144 results to agree with the short-row control before marking,
zeros in the extra positions, left marks to reproduce the short-row
mask of changes and right marks to light up exactly the appended 112
positions. This checks the index mapping. It does not observe hidden
registers in the original short-row kernel. Exclude failed inputs.

## Paired analysis

The quantities below are always within a timing block. The main
comparisons use the all-zero score as a zero-target control for the
valid part and native scores as the application case.

* At 2^-64 on the other side, change the valid or padded scalar to
  2^-140. Also change both. Divide the joint response by the product
  of the two one-sided responses to describe interaction.
* Keep both sides unchanged as a natural reference. Replace just one
  side or both by 2^-64. Also compare zero with 2^-64 on the padded side
  when the valid side is held at 2^-64.
* Report the intervention divided by the other arithmetic form's
  response. Report the early check divided by original merge.

Use 31 randomized complete blocks and both duplicate-parent drift
checks as in the previous experiment. Estimate each ratio by its paired
median and retain the two independent confirmations. A change is higher
above 1.10, lower below 1/1.10, inside only when the full interval is
strictly between both limits. Otherwise leave unresolved. Report both
ordinary ranks 11 and 21 and simultaneous ranks using the conservative
family of two PRs, five inputs, two schedules, two confirmations, two
tails and 25 contrasts. Do not report counters or infer particular
instructions executed. This adds no independent optimization PRs.

## Preflight correction

The local score buffer has shape [9216,144,1]. The first untimed check
incorrectly appended to the unit inner dimension and the finite-output
assertion failed. Append to the column dimension and require both exact
shapes. The historical widths, split, corpus, treatment, binaries and
thresholds are unchanged. The first attempt is in attempts/soft_pad0,
with the earlier code in provenance/soft_pad0. No timed blocks preceded
the correction.
