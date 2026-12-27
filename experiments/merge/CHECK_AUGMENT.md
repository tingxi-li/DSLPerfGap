# Independent check for aggregate decisions on enlarged panels

[check_augment.py](check_augment.py) uses these same logs plus the 15
two-framework logs. It takes the eligible rosters as given, checks the
transcribed speedups for the 17 paired panels, and reconstructs all 443
local inputs from their three timing records. It verifies the
[aggregation result](AUGMENT.md) by enumerating all 65,535 nonempty
subsets of additional tests per PR. It uses log sums and checks separation
from the decision threshold. It independently minimizes [ratios of
total times](AUGMENT_SUM.md) by iteratively adding just the terms that
would lower the current ratio until the best possible improvement is zero.
This companion reader requires the published examples. It does not
verify the historical repositories, public transcriptions or exclusions.

The same reader now checks [adding one more input](ADD_ONE.md). It
reconstructs the set of rejected subsets from raw medians and considers
every one-row extension of each rejected set. It obtains the number
changing the other way by balancing incoming and outgoing rejections.
For each destination subset it then counts affected permutations by
their **last** added row. A qualifying final edge contributes every
ordering of the preceding subset. Other final edges contribute only
already affected orderings. Differencing counts by length recovers
first occurrences. This checks the forward count of still-unaffected
paths in the report generator, all step tables and all seven witnesses.
