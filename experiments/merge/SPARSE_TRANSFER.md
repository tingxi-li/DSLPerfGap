# Same offsets, two different changes

Define this descriptive comparison before timing either study. Link
[#6835](BAGS.md) to [#6998](SEGMENTS.md) only by **shared offsets**.
Retain 147 synthetic inputs (21 shapes each with a constant, three
first-position and three grouped placements) and 18 full directed
adjacency layouts. Use the reduction whose value width matches the
pointer width. The extra i32 reductions on i64 graphs and the FP32
comparisons stay with the reduction study. Hash the actual offsets
for all four processes of each study. Check the 165 matches one to one.

Compare each change with its own parent and each workload with its
preassigned partner. Compare 63 higher-skew cases with their constant
source, 63 placement changes with their first-position source and 12
graph orders with ID order. Use the original signed labels for both
changes, both local preparations and both interval sensitivities.
Keep confirmation at the PR level distinct from placement effects.
For each pair ask three questions.

1. Did the same change pass from a confirmed gain to a loss or the
   reverse? Keep both endpoints visible.
2. Does the same shape and skew input yield a loss in both changes?
   Report the intersection, not just the two separate counts.
3. Does the landing itself take more or less time in the new layout,
   and does its relative time versus the parent change? Tabulate
   cross-classifications of directed effects and interactions,
   including undecided and A/A unstable cells.

Use the existing 20% and 1.10× operator margins within each study.
No new significance testing, combined multiplicity claim, training,
or tuning on these inputs. A match on offsets does not imply the
same computation, index values, addresses across studies or GPU
parallelism. One edit is opt-in. Both studies concern the same
project. No pooled PR ratio is warranted. A difference in effects
is informative even if the second operator has no regression at all.
