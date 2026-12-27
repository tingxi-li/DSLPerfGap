# Reading the predeclared predictions

This operational note was written after the untimed numerical smoke test
and before the first timing. [PLAN.md](PLAN.md) fixes the contrasts and
hypotheses. Keep all of them.

1. Count support, refutation, unresolved and invalid separately.
   A conjunction is supported when all requirements pass. A requirement
   whose interval is wholly on the failing side refutes the conjunction.
   Inconclusive intervals alone leave it unresolved. Invalid interventions
   or unstable repeated baselines have precedence over these categories.
   For intervals near a margin, distinguish absence of support for the
   specified effect from an effect in the opposite direction.
2. Primary effects use eviction, joint ranks, both confirmations, and
   both parent captures where relevant. Check A/A drift on each
   confirmation and each endpoint of a pair. A primary probe must work
   on every relevant confirmation. Screen data do not contribute to the
   estimated effect or the confidence bounds. Use equally weighted process
   and reference medians. Bounds span the most conservative lower and
   upper ranks. A/A drift is a quality check on the median, not a test.
3. Separate the original L prediction, the extra packing prediction
   (both widths), and the native prediction. The guarded native conjunction
   includes the forced loss relative to both references and to the
   unforced landing. The emergency branch contrast at B and its A cost
   are also shown on their own. In G, the sham and the improvement at B
   are mandatory. An unfavorable absolute time at A cannot alone support
   either intervention. Report the native interaction, the endpoint
   pattern and full prediction separately. The actual native reversal
   in either direction needs a gain and a loss on the very same historical
   change. Do not count parity, a smaller gain or a forced path as one.
4. Make the 2 µs sensitivity stricter by requiring a signed absolute
   increment exceeding that margin for each required loss or gain at
   an endpoint (not for parity, I, Q or specificity). Show the B
   recovery itself as well. Test the predicted log-magnitude contrast
   against zero within a block, using the same primary pair in each
   comparison. Also report the pure interaction against 1 where useful.
5. Repeat on wider margins of uncertainty (joint) and the stated
   10/22 and 11/21 ranks as sensitivity. For G's earlier protocol
   require the same useful-SM checks at low and high grid sizes.
   Keep the number of candidate combinations, process counts and
   exposures visible. No trial count is a statistical sample of repositories.
   Within-pair 31-block sign intervals are conditional on scheduling
   assumptions. Do not interpret them as uncertainty about sampling PRs.

## Implementation notes before timing

* Untimed compilation work included an ORT C++ constexpr error. Use
  relaxed constexpr on **both** histories and probes. For SGLang an
  attempted frontend conversion on TileLang 0.1.6 was discarded before
  any GPU invocation. The historical pyproject files on both sides pin
  0.1.12. Use that pin in a separate CPU generation environment to lower
  both original functions unchanged, then use the common NVCC on the
  emitted CUDA for timing, just as on the other ten changes. The
  initial generation experiments encountered dtype, target context
  and nested-loop compatibility issues. A NumPy-incompatible ml-dtypes
  wheel in the private generator was replaced with 0.5.3.
* All 11 untimed runs passed on their first attempt. Check the stored
  [log](results/logs/smoke.txt) and raw files numbered 3. No timings,
  workload replacements, changed predictions or exclusions in this step.
  Hardware supports SM clock locking. The memory clock is read back only.
  The 108-SM launch rules are fixed in the bindings for this experiment.
