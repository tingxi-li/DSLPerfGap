# Can a library comparison certify that the edit helps?

Additional analysis of the [planned reduction measurements](REDUCTIONS.md)
after seeing the primary and functional test results and four commissioning
files, before collecting the expanded timed grids. It adds paired upper
bounds, comparisons with a second copy of the parent, and matched
interventions. All three changes were selected after inspection.
No change to the primary denominators.

## Reference

Keep all 170 transcribed rows and the 72 additional logical reduction
patterns, each under both call schedules. Require exact agreement for all
four arms on the call being studied. Keep invalid and unstable observations.
Use the sorted 31 matched ratios. In each of two confirmation processes
compare new to torch and, separately, new to either copy of the parent.
A relative gain requires upper bounds below 1/1.10, a loss lower bounds
above 1.20. A repeated-parent median must be within 1.05 or the median
paired difference under 2 microseconds in both confirmations. Report
the number of inputs where the two comparison targets produce opposite
calls. Record whether a true parent-relative regression is present even
when a library-relative test does not flag a loss. A neutral or imprecise
estimate from one target is insufficient to establish an opposite effect.
Process 0 supplies the same-input screening decisions.

## Matched interventions

For #952 keep all 52 [M,N,K] shapes and the 14 leading and 14 trailing
2-D versions. Compare the 3-D implementation against its two parents.
Compare the unmodified public call with explicit default launch settings.
Report an inside-5% check only when both interval endpoints lie strictly
within (1/1.05,1.05). For every fixed tile, check whether the change from
the original merge improves by 1.10 or more and both old-reference
upper bounds are below 1.20 at the same input. Count a recovery only
on an original loss. Count new losses only on an input that had a
confirmed upper bound below 1.20. Preserve supported gains and other
outcomes. More programs, different tiling and code generation can
change together. No hardware events are inferred.

## Sensitivity

Use ranks 11 and 21 for ordinary paired median intervals. For separate
simultaneous bounds reserve 242 × 3 ratios on the published and
distribution cases, 28 × 2 on the 2-D axes and 52 × (2 + 1 + 5 × 3)
for defaults, explicit settings and fixed tiles. Allocate two schedules,
two processes and two tails in addition. Family size 13,744, using the
4th and 28th ordered ratios of 31. Duplicate-parent drift is a filter,
not a confidence statement. Results depend on block independence
within a worker. The history of choosing a case is outside this budget.
