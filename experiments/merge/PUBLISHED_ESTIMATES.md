# Displaying a common confirmation estimate

During a block-level audit we found that the first version of
[published_deployments](results/tables/published_deployments.csv)
copied the initial estimate for #11053, #46170 and #122970. That
estimate is the intended input to the decision rule in
[the warning experiment](DEPLOYMENT_WARNINGS.md). For a comparison of
model effects it is preferable to show the point estimate underlying
the confirmations alongside their classification. The other five
changes already followed this convention.

Use full_ratio from [the later model analysis](results/tables/later_transfer_cases.csv)
for these three changes. For each of the two confirmations compute
the median of observed group medians against the first parent copy,
then average those two process estimates. The eligibility and status
are still the original primary outcomes, based on both references.
The [audit table](results/tables/published_estimates.csv) gives all
three process estimates and the display difference in percentage
points for the 105 eligible settings. Keep the 23 rejected settings
out of the displayed percentages. The largest absolute difference
is 0.9691 percentage points. The 552 assignments, statuses, numbers
of affected PRs, original warning inputs and policy decisions did not
change.

The [earlier code and two exports](provenance/published_models_v1)
are retained. The original setting table has SHA-256
de0020130ab9307a9343bb0fab5cbc5a6cec938922c46bccf4a22aaef0eb9993.
The change concerns presentation of estimates only. No A100 job,
threshold or protocol decision was changed. The full archive supports
an independent recalculation with **python3 -I -S experiments/merge/check_published_points.py**.
The uniform sensitivity check also recomputes the displayed estimates
from individual timing blocks for all eligible model settings.
