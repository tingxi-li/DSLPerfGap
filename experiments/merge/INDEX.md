# Does index sensitivity belong to the change?

Explanatory reanalysis of all lookup and rank-local inputs in DISTRIBUTION.md.
The first two processes and some settings were visible before designing these
summaries. No additional PRs, GPU captures or deployment tests. The reference
distribution is always the recorded prompt for that request. Confirm in
processes 1 and 2 separately, report process 0 as the screen.

For each individual request and input distribution, let T be the median of
the 31 event times for an implementation. Define R as the median of the
31 block-wise new time divided by old time. Compute all of the following,
keeping eviction and immediate repetition separate.

1. Measure T(test distribution)/T(real IDs), once for every implementation.
   This is a property of the implementation and input together.
2. Measure R(test distribution)/R(real IDs). This asks how much the effect
   of the *change* shifts, and is the relevant within-request interaction.
   Pair by request. The two distributions are given distinct timing loops in
   randomized order. Never align their blocks or assign them independent
   request identities.
3. Recompute R on each of the two old captures, and display the ratio of the
   two old captures as a negative control. Do not flatten a pair of noisy
   denominators into a single timing observation. Preserve the isolated
   stock embedding comparison as a separate reference when available.
4. For each of these ratios, resample the six paired requests as clusters
   within each confirmation process, as in SITES.md. Use the more extreme
   lower and upper endpoints of the two intervals. For the interaction also
   show the envelope including both old denominators. For a descriptive
   difference greater than a factor of 1.10, require the envelope to exclude
   [1/1.10,1.10]. Repeat at 1.20. This is a symmetric multiplicative
   comparison, not the directional PR gate. Keep the centered estimate, the
   intervals, and the time difference in microseconds separate. A/A is a
   sensitivity diagnostic. Compare both old captures and preserve sub-2 µs
   shifts. Do not infer equivalence from overlap or a population rate from
   these related prompts and synthetic interventions.
5. Test the histogram and consecutive-equality invariants of the ID variants
   before analysis. Require exact numerical checks on all 3 processes.
   Relabeling changes addresses and possibly rank ownership while preserving
   the actual embedding outputs. Sorting and shuffling preserve the
   histogram. Fresh uniform samples, distinct, exactly 64 hot rows and a
   single row are synthetic bounds. They do not preserve all other features.
6. For SGLang #30948, preserve the 8 timings and actual token counts per
   rank. Reconstruct the concentration (busiest rank share and sum of
   squared shares) of the *same requests*. Check all 8 local results and
   the sum against the full embedding. Describe the slowest local median
   separately for old and new and their ratio. Treat this maximum as a
   descriptive order statistic only. The ranks execute sequentially on one
   device. No collective communication or parallel deployment measurements.
