# Selecting a layout by relative improvement or absolute latency

This exploratory reanalysis of [Paddle #38602](COAT.md) uses the
**same** 20 paired CoaT conditions and no new measurements. We designed
it after seeing both layouts' model speedups, absolute times and the
native agreement checks. It assesses the interpretation of a speedup.
It is not an independent validation of a selection strategy.

Hold the implementation fixed and compare the split packing against
the together packing. Both include adaptation of the same eight heads,
restoration of output order, and the same complete model. Use the
recorded comparison of logits **directly across packings** in every
request. Require finite results, relative L2 at most 0.005 and identical
top-1 predictions across packings for the parent and replacement and
their controls. Also require the existing within-packing checks and
the two original duplicate-parent stability gates. Separately require
the same numerical rule against the original timm computation. Keep
both versions of the eligibility flag. A disagreement with timm shared
by both historical versions is important even if it cannot be ascribed
to the change.

Pair split and together within each 21-block measurement. Estimate the
split/together latency ratio by the median of the paired ratios per batch,
then by the median across nine batches per process. Preserve all three
ratios. As for CoaT, report the mean of the two confirmation estimates,
and envelope order ranks 2 and 8 of the nine batch medians in each.
Use both parent controls on both sides for the parent comparison.
For the merge use the recorded merge directly, plus a sensitivity
check spanning all four combinations with the unchanged-geometry twin.
That binary is a control, not an independent version. Use the same ±1%
model margins. Also report pooled bounds using ranks 2 and 17 over 18
batches and 320 tails (20 cells × two versions × four comparisons × two
tails). These assume independent confirmation batches with a common
median. Do not turn other cases into a tie or silently omit them.

Use only the first process to choose a packing by three criteria.

1. The larger relative speedup of the same change, using the median
   paired ratio of ratios from the original analysis.
2. Lower parent latency.
3. Lower merged latency.

Keep exact ties undecided. For each selection compare only the two
merged implementations in the other processes. Report how often
selecting the larger relative improvement retains a slower final model
and which settings reverse the faster packing between the parent and
merge. Report both the entire pairwise comparison set and the version
requiring agreement with timm. The process split prevents evaluating
on the measurements used to choose, but the question arose after we
had already seen the data. Do not generalize from this one Softmax
change to the distribution of PRs.
