# Which part of Swin Softmax responds to tiny probabilities?

The first schedule of [the shift test](SHIFT.md) at site 454 was known.
At this site #30217's parent is cuDNN, its merge is a warp implementation
and the adjacent #31821 inherits that path and changes the warp code.
On this precision and width the latter three normalize one element at
a time with division in the source. We saw a nonmonotone response when
moving logits from ordinary numbers into a region with very small exp.
That observation alone cannot identify whether the exponent, the sum,
the final division or another computation responds. This is an exploratory
intervention on the two merged operators. It contributes no new PRs.

## Keep the exponential and reduction

Use the same pretrained Swin-B (384) site 454, FP16 input and output,
FP32 arithmetic, shape 9216 by 144. Sample another image for each of
three processes, separate from both previous schedules and the untimed
check. Obtain the actual score tensor before addition and verify the
attention mask and the unmodified forward. On the same scores compare
the native penalty 100 with 64, 160, and 0. Include an all-zero matrix
as a negative control without any affected numerator at a valid position.

Compile two controlled variants per PR from the pinned historical
translation. Check flags, compiler, original source digest and all
input files. No change to input, mask, exponent, denominator or original
summation order. At the last normalization only, if the numerator u is
below 2^-35 and a device scalar r is nonnegative, substitute r for u.
A negative sentinel preserves the original expression. The first variant
divides by the unmodified sum. The second multiplies by its explicitly
rounded reciprocal. Read one externally provided FP32 value. The control
variable is not a compile-time parameter. All choices of r, including
the negative sentinel, use exactly the same graph and addresses within
a variant. All scores use the same graph as well. We compare ratio
changes within each fixed graph. The two graphs themselves can have
different register use and instruction schedules.

The sum is at least one for these finite rows because one entry attains
the maximum. Every tested replacement is at most 2^-64, hence a modified
tiny quotient still rounds to zero in FP16. Check this strictly. Never
apply that argument to FP32 outputs. With a deliberately out-of-range
mark of 1 in a separate untimed replay, record which outputs change.
Compare that support with the expected threshold based on FP64 input
differences. No mark is timed. The scalar is checked on the GPU, including
subnormal values. Hold the historical old, duplicate old, and unmodified
new as references. Require the controlled ordinary division without
substitution to reproduce the corresponding historical merged output
exactly. Report all differences for the reciprocal arm and apply the
original high-precision agreement and mass checks to each arm. Require
exact output equality across all timed scalar settings within each
controlled arm, correct captured replay, unchanged input and intact
sentinels before and after timing. If any of these fail, set aside the
affected score condition. Correctness on this grid does not make an
approximate operation an acceptable production substitute.

## Estimates

Use the scalar settings in soft_round_design.py. Primary contrast is
2^-140 versus 2^-64 on the native score. All branches based on u or
the sign of r have the same result. Also test the unmodified numerator
against 2^-64, zero against 2^-64, and the rest of the power sweep.
For each contrast report division, reciprocal multiplication and the
ratio of those ratios computed in the same timing block. Compute
2^-140 versus 2^-64 even on the penalty-64 input. This injects small
values despite benign input magnitudes. Replacing naturally tiny values
by 2^-64 on the native input is the reverse intervention. Do not argue
that changing penalty is generally safe. Show the no-target control.

Use 31 paired randomized complete blocks across programs and scores in
each of the two schedules in SHIFT, in three fresh processes. Copy the
input and the scalar before event recording. Compare historical parents
for drift using the original rule. Use the first process solely as a
screen. Require both confirmations with paired rank intervals at 11
and 21 for an effect above 1.10 or below 1/1.10. A bounded contrast
must lie entirely within (1/1.10,1.10). Keep unresolved results. Check
sensitivity with ranks from the union over both PRs, five inputs, both
schedules, two confirmations, two tails and every planned contrast
(three targets times the number of alternative settings). Separately
show median times and all raw observations, without multiplying PR
denominators. Count static machine instructions in the three measured
functions per PR using the installed cuobjdump. This is a description of
the binary, not a dynamic count. No hardware counters are used.

## Before timing

The first smoke launch passed a shared library handle in place of the
typed fw_launch entry point. The Python binding raised TypeError before
any timed block. Preserve that attempt in attempts/soft_round0 and the
original runner and protocol in provenance/soft_round0. Invoke the
exported function. No binary, scalar, score, or gate changed.
