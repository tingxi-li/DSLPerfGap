# What can we infer from completed two-factor grids?

Post hoc analysis on the A100 measurements of CROSS.md. The pairwise
results and several ratios, including the four #20331 cells, were already
known. No new PR, workload, timing, or confirmation fold. We retain the
original endpoint analysis. Exploring multiple designs on a selected set
of losses does not validate an input-selection strategy.

1. Within each measured implementation pair, collapse identical one-factor
   edges that belong to more than one design. Check that the repeated
   records give identical conclusions. Record if neither, one, or both
   endpoints occur in the original parameter list. Treat the 3-component
   KV history vector as a compound change. Report the three frames apart.
2. Within a single design select every complete 2 × 2 array of *scalar*
   settings, fixing all other settings. Use ascending order of numeric
   levels and alphabetical order of dtype names. Keep each array of four
   settings once per implementation pair. Keep invalid comparisons
   without making claims from them. Never complete an array by borrowing
   a setting from another design, or reuse observations as independent
   trials.
3. Write r for the median new/old time. X changes from 0 to 1, giving
   relative effects r10/r00 and r11/r01 at the two Y levels. A separable
   multiplication of X and Y effects has interaction I = r11 r00 /
   (r10 r01) of one. Report the median of the three process-wise values
   of I. Use products and quotients of the simultaneous order bounds for
   the medians in CROSS.md. Do not pair timings across separately timed
   cells. Require I above 1.20 in every run or below 1/1.20 in every
   run to flag a departure. Reversing either level order reciprocates I
   and leaves this two-sided classification invariant.
4. More stringently, call the *effect of changing X* opposite when the
   simultaneous upper bound on one of r10/r00 and r11/r01 is below
   1/1.20 and the other lower bound is above 1.20 for all three runs.
   Apply the symmetric check to Y. This question concerns the magnitude
   and direction of sensitivity. It differs from crossing the absolute
   speedup and regression gates. State the latter separately.
5. An interaction describes the change in comparative performance, not
   the two absolute times. A shape-specific generator may change
   additional input properties. Timing drift across cells and the
   exchangeability of timing pairs remain relevant. The finite-grid
   bounds cannot support a claim over new shapes, PRs, or GPUs.
