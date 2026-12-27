# The value of a shifted-window mask

A follow-up to [the activation study](VTRACE.md). In Swin-B at 384 px,
the first 9,216 × 144 probability activation (site 451) and subsequent
even-numbered blocks differed from the interleaved odd blocks. In FP16
the #30217 merged graph took about 14 µs versus 20 µs, and the parent
varied much less. #31821 is a later optimization of this operator. Both
come from Paddle. The first failed the historical development gate and
the second passed. This follow-up is a diagnosis on the original PRs,
not a new population sample. We know the synthetic and VTRACE outcomes.
No magnitude interventions were timed before this design.

## Selection and questions

Take all eight Swin and Swin V2 classifiers with explicit Softmax from
the 27-model inventory. Freeze [all 144 sites](shift_sites.csv) from the
inventory and an inspection of module buffers. Of these 49 apply an
additive shifted-window mask, 49 immediately precede one with identical
flattened dimensions and 46 have no such paired shift. Preserve all
categories. Include both precision modes of VTRACE at batch one and the
same historical binaries for #30217 and #31821. Add the two other PRs
OneFlow #4058 and Paddle #38602 as comparison cases from the original
admitted set. The latter had strong published and local geometric
speedups and losses on other synthetic inputs. Keep the four
PRs separate. The shape coincidences and the two precisions do not
increase the PR count.

Use an observer in an otherwise unmodified pretrained forward to capture
the operands of the actual mask addition, before rounding. Verify the
shift map equals the module buffer. Verify the result against the actual
Softmax operand, including all strides and the ordering of the heads.
Require the observed forward and uninstrumented forward to agree exactly.
Sample one fresh image for this local test in each of three processes,
separate from VTRACE and a commissioning run. Use common images across
models. Record the weights, input and operator hashes. Do not infer
frequency or claim independence across images, sites or changes.

1. Measure every native input, including repetitions, and report losses
   at the first occurrence, all shifted calls, and all other calls.
2. At each shifted position keep the same unrounded operands of the
   addition (the actual precision of the preceding score operation).
   Change only the penalty on its original indicator. Compare 0, 64,
   100 (native), and 160. Penalties are subtracted before Softmax. Do not
   create a zero mask by trying to undo an already rounded sum. Repeat on
   the preceding plain position with the same physical mask borrowed
   from the adjacent block. Zero now supplies its original input. This
   holds the number and locations of masked elements fixed across all
   nonzero interventions. No mask is introduced elsewhere.
3. Main comparison is 100 versus 64, in that direction. Both are large
   relative to ordinary logits. Check equality of each arm's output
   across penalties, the independent high-precision result rounded to
   the model dtype, and the fraction of elements below the natural
   logarithm of the FP32 minimum normal after subtracting each row max.
   Do not assume tiny probabilities round to zero. Report counterexamples.
   Zero changes semantics. Use 160 to check the high-penalty behavior.
4. Focused sweep on Swin-B 384, site 454, both dtypes and both historical
   Paddle changes #30217 and #31821. Measure all entries in WIDE in
   [shift_design.py](shift_design.py) in the same graph and event
   randomization. Show temperatures and clocks in the run ledger. This
   site was selected after observing timing alternation, including its
   direction. A threshold in elapsed time alone cannot identify a
   specific floating-point instruction, branch or hardware counter.

## What is held fixed

Reuse one captured graph and the very same input, output and workspace
addresses per arm across all penalties, not a different graph per score
matrix. Copy the selected input outside each interval. Use 31 paired
random-order blocks for the whole list of penalties crossed with old,
duplicate old and new, separately for single calls after a 256 MiB
write and for immediate repeats. Use [the historical validation
protocol](FRAMEWORK_EXEC.md), also recording probability mass and
relative error. Require an intact input and guards, matching duplicate
parent, graph agreement and output checks after timing. Exclude failed
cases explicitly. Check launch identity for both timings and alternate
scores. Do not change compiler options or use performance counters.

## Estimands

On individual inputs use VTRACE confirmation criteria. For each paired
intervention report both within-arm timing ratios and a ratio of ratios.
Within block divide the new/old ratio at 100 by that at 64 (secondary
comparisons 100/0 and 100/160). Require stable duplicate-parent timing
as in VTRACE at both penalties. Independently in each confirmation
process require both old denominators. For the ordinary paired
bootstrap interval (ranks 11, 21 of 31) count the direction if all lower
endpoints exceed 1.10, or all uppers fall below 1/1.10. Count bounded
only if all intervals lie strictly inside this band. Keep the unresolved
category. Report a simultaneous nonparametric sensitivity using a
union over both schedules, both denominators and both confirmations for
all planned paired tests (98 positions × 4 PRs × 2 dtypes × 3 contrasts
× 3 targets × 2 schedules × 2 references × 2 processes × 2 tails).
Use the nearest rank with binomial tail no larger than 0.05 divided
by this number, conditional on the order-statistic assumptions.
Do not infer that a change is generally safe or use this comparison
to tune a deployment. Model effects are a separate [test](SHIFT_FULL.md).
