# Why does a numerically rejected #8925 comparison fail?

Post hoc diagnostic prompted by failures in the first of the three new
[cap-only](NMS_CAP.md) processes, after the seven-detector results.
No new performance times, new test acceptances, replacement of failed
images or relaxation of the original gates. The goal is to distinguish
a score-order effect from an effect of translating the FP32 boxes,
and to show what a final-output check would miss.

## Population and controls

Replay **every** localized #8925 input in the first detector sample
and in the new cap-only study where the branch switches. This includes
synthetic local interventions, which must remain separate from the
unmodified inputs. Determine switches from the recorded call sizes,
5,000 < N ≤ 25,000, without reference to timings. Load each detector
and recapture once with the same checkpoint and image. Check each
input and output digest against the earlier raw logs. Include all
mismatches in the accounting. Do not impute exactness if the input
itself is not reproducible.

Replay parent, landed and stock. At these counts the parent uses
per-label calls and the landed implementation uses the coordinate
trick. The native CUDA operation is identical. Construct one control by
translating each box by the same label-specific quantity the candidate
uses, but keeping the parent's per-label calls, same scores, labels,
order and final sort. Separately feed the very same translated tensor
to the single native operation and check it against the landed output.
Report exact ordered matches and set matches. Matching the translated
control to the landed set demonstrates sufficiency on that input.
A mathematical translation within a label would preserve overlap in
exact arithmetic. It can change represented widths and intersections
when rounded to FP32.

## Localizing a changed selection

For an actual set difference, sort by decreasing score with input
position as tie-breaker, taking the first original index where survivor
membership differs. Consider boxes of that label retained earlier in
both versions. Rank candidates by distance of either FP64 IoU (using
the stored FP32 endpoints) from the threshold, breaking ties by input
index. Try up to 16. Run the same native FP32 kernel on the pair before
and after applying the saved offsets. Keep the first pair reproducing the
observed change of membership, or record no witness. Require the earlier
box to survive in both. Check all scores and count any equalities within
these pairs. These two-box witnesses use the original per-image offset,
not an offset recalculated on the smaller two-box tensor.

Log the coordinates of the two boxes, translated values, label, scores,
first differing selection rank, group and offset. Recompute both
overlap values offline by rational arithmetic on the stored binary32
numbers, with the binary32 threshold used by the CUDA predicate. A change
of sign in this exact comparison demonstrates that the represented
coordinates alone can move across the threshold. The observed two-box
GPU comparison is the evidence for the actual native decision. Report
which failures change the prefix admitted by the post-NMS cap and
which also affect the detector's final predictions in the original
measurements. No images, weights or model activations are redistributed.
This cannot establish which implementation has higher task accuracy.
