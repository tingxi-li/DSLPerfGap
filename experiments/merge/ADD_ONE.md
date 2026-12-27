# Can adding one row erase a rejection?

This is a retrospective test after [the fixed-size study](AUGMENT.md)
and [the summed-time study](AUGMENT_SUM.md). We know which changes
regress, which individual tests alarm and which panels always pass. We
want to separate a passing aggregate that never detects the problem from
one that detects it but no longer rejects **after appending one more row**.
There are no new inputs, timing runs, independent replications, or claims
about actual upstream CI. We did not select or tune an order for developers.

Keep the 9 and 8 PRs passing the published and local gates separate.
For each original local panel P use the 16 supplemental inputs H, without
replacement. The base P stays throughout. For each rejection rule measure
all 16 × 2^15 directed additions from P + S to P + S + {j}, j outside S.
No timings change. Count both directions of a decision change, retaining
the original panel's decision (the initial T score can be below 1.10).
Require a pass at 1.10 or higher. G uses the reciprocal geometric mean
of paired new/old median ratios. T uses the sum of the old medians
divided by the sum of the new medians. Compare at full precision as in
the previous studies. Use the screen, including the predetermined
first reference, to set the direction.

## Nested checks

* Screen. S must already contain a held row with ratio above 1.20
  that is also confirmed on that very row in processes 1 and 2. Count
  edges on which the original rule **rejects before** and **passes after**.
  Adding a separate maximum-ratio condition of 1.20 would still reject
  all such edges because no row was removed.
* Repeated. Require that same rejection then pass on the identical
  edge in each confirmation process against both references. No mixing
  of medians across processes or references.
* Simultaneous. Also require a retained alarm to pass the stricter loss
  test across both processes and references. Require even the upper
  bound on speed before addition to be below 1.10 in each case, and
  every lower bound after addition to be at least 1.10. Reuse the 4th
  and 28th of 31 within-process observations for each primitive over
  the existing 13,180 one-sided family. For G invert the ratio endpoints.
  For T use old upper and new lower before addition, old lower and new
  upper after addition. Apply the monotone transform to the *same* rows.
  No new multiplicity term for searching the subsets on the simultaneous
  event. This retains the original assumptions and limitations, including
  serial correlation of timing blocks and no correction for protocol choice.

These checks concern the two adjacent scores. The original first-round
base decision is reported and held fixed, including a failure. Report
the smallest k=|S| witnessing each result, breaking ties by the ordered
list of input indices then j. Keep unrounded results and uncertainty
envelopes. A witness describes possibility on a measured list.

## Exact order calculations

For a uniformly permuted list of all 16 inputs, count permutations with
at least one such edge. Subset edges can overlap on the same order.
Start with one clean path to the empty subset. Extend each clean path
ending at S once per j outside S. On the first qualifying transition,
place the count times (15−|S|)! in that step's event count. Otherwise
add only the count to the clean paths ending at the destination. At the
end, clean paths plus disjoint event counts must equal 16!. Also report
the unconditional probability of each adjacent transition at a given
prefix size (event edges divided by C(16,k)(16−k)). This latter quantity
may count a permutation at more than one size. Do not interpret either
as a population rate or as an ordering followed by maintainers. Uniform
permutation is solely a reference on the fixed menu.
