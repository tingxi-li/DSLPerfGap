# What cost is left when a test misses?

Post-hoc interpretation of A–D, with original labels. A second analysis
keeps F separate. No inference about traffic or the utility of merging.
The microbenchmark is an operation and can include host submission gaps.
Cases can also describe incompatible applications, so the arithmetic below
is a sensitivity analysis conditional on the configurations, never evidence
that they coexist in deployment.

1. Compute the median paired change d = new minus parent latency, in µs
   separately for each confirmation process and input. Require complete
   admitted changes. For a development case d0 < 0 and a confirmed held-out
   case d1 > 0, the sum of per-call medians for hypothetical fractions 1−p
   and p breaks even at p = −d0/(d1−d0). Report both estimates. This is a
   linear mixture of paired medians. It is neither a quantile of a mixed
   distribution nor a throughput measurement. As a sensitivity include
   arithmetic means across the 31 raw pairs. No trimming of spikes. No
   break-even claim if the signs fail. Fractions are by number of calls,
   not by GPU time. For a time-share view report the corresponding fraction
   of old service time based on marginal old latency medians.
2. For each workload in both confirmations compute lower and upper order
   bounds on the paired median delta, Bonferroni at .05 across both tails,
   both processes and the full planned grid including the development
   workload. Transform the endpoints using monotonicity. If even the signs
   are uncertain report no bounded interval. These bounds are conditional
   on independent blocks and a stationary distribution within process. The
   two processes remain separate. The envelope over processes is a
   sensitivity range. As another descriptive scenario, give equal calls to
   all measured inputs or all held-out inputs, and normalize the summed
   differences by summed parent medians. Neither is a typical user.
3. For each PR save the confirmed failing input with greatest minimum
   paired median delta across confirmations. Also save the largest minimum
   paired median ratio among confirmed cases. They can differ. Across
   fixed-budget policies report the expected worst remaining absolute and
   relative slowdowns if every flagged PR is withheld, or if withholding
   requires a confirmed triggering case. A policy missing no PR has zero
   residual excess. Do not add times across unrelated products. Uniform
   draws use the exact probabilities independently per PR. The mean worst
   remaining cost averages the maximum over these random draws. The
   conditional expected number of missed changes that lose on a 50:50
   mix requires the same development and held-out pair to lose in both
   confirmations. No new test choice uses this information.
4. Original PR-level labels do not change with this analysis. See CONTROLS,
   AIR_TESTS and INT4 for checks of release versus deployment fidelity.
