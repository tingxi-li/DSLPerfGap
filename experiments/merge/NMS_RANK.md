# A threshold and a score pair at fixed NMS coordinates

Exploratory mechanism test on [Torchvision #8766](https://github.com/pytorch/vision/pull/8766).
Run 0 of the [public and ordinary panels](NMS.md) is known, as are
detector preflights and some of batched run 0. At 8,192 and 12,288 boxes,
the change from CPU to GPU selection looked favorable on identical boxes
and unfavorable on disjoint ones, even in the suffix comparison. The boxes,
pairwise mask and number retained all changed. This follow-up holds every
coordinate fixed across four paired conditions. No new PR, no new
development test and no change to any existing finding or gate. The new
10,240 count has not been used in the ordinary NMS panel. These are
deliberately constructed tests, not estimates of real detector behavior.

## Construction

At N = 8,192, 10,240 and 12,288, partition boxes into equal-sized groups
of 2, 8, 32, 128, 512 or N members. Put each group on its own horizontal
band of height one, with a gap of one to the next group. Its first box
covers a width W, the next power of two at least as large as group size.
The rest have unit width in consecutive nonoverlapping positions inside
that large box. Only the large box can suppress other boxes. Every
nonzero IoU for a pair of different boxes is exactly 1/W in FP32. Use
ordinary NMS without class offsets. Scores are successive representable
FP32 values immediately below one, strictly descending in group order.
Permute the input rows together with their scores using an independent
permutation for each process and N. No ties.

Within a group size and N use the very same coordinate and score buffers.
Cross two changes.

1. Move the threshold from the immediate FP32 predecessor of 1/W to 1/W.
   The predicate in the [shared overlap kernel](https://github.com/pytorch/vision/blob/e239710ccd5020a743e6e3e24702f801f32b82e0/torchvision/csrc/ops/cuda/nms_kernel.cu)
   is strict. At equality every box survives, independent of score order.
2. Exchange the two highest scores per group. Below the threshold
   boundary, large-box-first retains one per group, small-box-first
   retains every small box. In the single-group case this changes only
   two scores in the entire array, each by one FP32 step. At equality
   this exchange is a negative control for the *count* retained and
   the suppression mask. It still changes the output order. For groups
   of two, swapping cannot change the count even at the lower threshold.

Thus with one group the predicted counts are 1, N, N−1 and N. Predictions
are exact for other group counts as well. The number of retained positions
in the score-ordered mask is also the number of entries into the guarded
inner update in each original suffix. For a retained zero-based rank r
the source-level number of updated 64-bit words is ceil(N/64)−floor(r/64).
The GPU selection code has one extra block barrier inside that update.
These counts follow from source and are not hardware counter estimates.
Other costs, including the final gather length, can also vary. Do not
attribute all time to one instruction, or to the number retained alone.

## Measurement and predictions

Use the same historical builds and compiled suffix adapters, unchanged.
For each N and group size time the real old, duplicate old and new calls
in the four conditions, twelve arms in each randomized block. Independently
repeat on the original suffixes with precomputed masks and order vectors.
Use fixed device destination addresses for all variants of a group.
Copy the chosen scores, or the chosen order and mask, into those buffers
before every measurement, including the duplicate. Synchronize after
preparation and exclude preparation from the interval. This is a different
cache preparation from ordinary NMS. Include CPU work and device waits
in both timers. No independent subtraction of component times.

Check coordinates and score bytes and the entire bit matrix against an
analytic CPU construction with a lower-triangle sentinel. Check kept
indices in exact order against the analytic result and installed Torchvision,
and recheck both paths before and after each timed sequence. Exclude
invalid pairs and retain the corresponding records. Verify that all arms
return the expected result for *their own* inputs. Outputs are intentionally
different between inputs. Verify both scalar and score step sizes bitwise.
Three fresh processes and three warmups then 31 randomized paired blocks,
following a separate test at 1,024 and 1,536 with a fourth seed.

Expect at least one size with opposite confirmed directions for large-box-first
below versus at the threshold, and also for a score swap below the threshold
in the single-group setting. At equality expect fewer large effects of
exchanging scores. Also check both contrasts in smaller groups, reporting
the entire grid. No search for an optimal threshold or survivor count.

Use the NMS panel rules for every input. Require numerical agreement all
three rounds, stable duplicate parent in both confirmations, first-round
point screen and agreement of both intervals against both old copies in
both confirmation processes. A full gain is cost ratio ≤1/1.10, a loss
is >1.20. Show the additional 2 µs check. A reversal requires both labels.

For each phase also compare PR cost ratios R within each randomized block.
Use five prespecified ratios of ratios. Compare equal over below for each
score order, small-first over large-first under each threshold, and the
latter score effect below divided by the score effect at equality. Above
1.20 or at most 1/1.10 labels relative movement only. It cannot establish
a reversal. Use original and duplicate denominators consistently.
The conservative rank check covers all 18 sets, two phases, nine effects
per set and phase, two old copies, both confirmations, both tails.
Paired median intervals assume independent blocks conditional on process.
The 10,240 results are an input extension within a selected case, with
no population interpretation.
