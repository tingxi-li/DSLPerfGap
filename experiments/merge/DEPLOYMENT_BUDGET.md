# Which deployments would a small collection of local tests catch?

Exploratory replay after the [deployment warning analysis](DEPLOYMENT_WARNINGS.md).
This uses the same cases. It adds no measurements and no independent PRs.
We know the model outcomes. We fix the following comparisons before
computing the ranking results. Use two different panels and all the recorded
positive and negative cases. Do not fit a score to them.

## Review list

Given a PR and a list of candidate deployments, a maintainer traces whether
the operator runs in each and can afford to benchmark only some of them.
Would any of the tested deployments both trigger a local warning and
actually slow down when all positions are replaced? This differs from
[SITES](SITES.md), which chooses calls within a single deployment, and
from [RQ1](FRONTIER.md), which asks if a PR has a local regression on
another operator input.

* Use each deployment once per PR, with the same selection, assigned call
  and first or later panel as [the two model panels](MODEL_PAIRS.md).
  Start from all 227 and 314 settings. Require a positive count of actual
  invocations for a local test to exist. Report bypasses separately.
  This supposes the candidate list and traces are available. Do not
  remove a setting with numerical issues, unstable references or uncertain
  direction. It consumes a slot and cannot claim successful detection.
* Primary analysis uses the subset of PRs admitted in RQ1. Repeat on every
  PR. Keep the first twelve PRs and later eight separate. These are
  selected deployments of selected changes. An earlier local alarm can
  have motivated studying a model. There is no population estimate.
* A trial tests up to k **settings per PR** without replacement, no early
  stop. Use k of 1, 2, 3 and 5, and exhaust the menu as an information
  ceiling. Lead with k=2. One setting means the recorded process-zero
  screen for its assigned local call. This includes the same requests
  and interleaved blocks as the underlying study. It is not one launch.
  Different settings can have different cost. Do not compare elapsed
  time or imply that a full forward and an invocation cost the same.
  See also [time-limited call selection](SITE_TIME.md).

## Rankings

Use only deployment configuration, old-path operator dimensions and
number of invocations, with no timing or output for tie-breaking. Rank
separately inside each PR.

1. Uniform without replacement.
2. Smallest local workload first, largest first, and alternating the
   two ends starting at the smallest.
3. Descending count of invocations, treating all applications equally.
4. Descending count times the tested call's local size. This treats
   all sites as large as that one, even in heterogeneous networks.

Use the number of elements in the represented tensor at the assigned
position. For the first panel use recorded signature elements for the
normalization, quantization and dequantization operators, hidden or
intermediate activations for the transformer sublayers, returned embedding
elements for lookup, the probability matrix for top-p, and logical
attention scores (query heads × query tokens × total length) for paged
attention. For the later panel use local activation elements for GroupNorm
and LayerNorm, output elements for Tile, CSR rows for the pointer input
in GAT, and the same logical score count for softmax and attention.
These are within-PR ranking proxies, including scores that may never be
materialized. Use no model identifiers or PR-specific timing estimates
to break ties. Include the constant-size and constant-count rankings.

Randomize all equal keys uniformly, independently across distinct values
and PRs. Compute expectations exactly. For example, with a tie group
of n having m targets and j selected, the miss probability is
C(n−m,j)/C(n,j). Multiply across groups. For alternating extremes a
group touched at both ends is still one draw without replacement.
Store every candidate's inclusion probability and use it also to
calculate the expected number of warnings requiring follow-up.
Convolve the Bernoulli distributions across PRs to show ranges from
randomized input order. Do not treat them as sampling uncertainty.

## Signals and outcomes

The default signal is a process-zero median local time ratio above 1.20.
Repeat requiring more than 2 additional microseconds, and with the model
margin applied locally. Show two separate diagnostics with different
resources, a model screen with only the preselected call changed and a
model screen with all locations changed. Both use the model margin.
The model labels require both later processes and both old baselines as
before. Use 1% and repeat at 2%. An unsuccessful numerical or stability
check cannot become evidence of a performance regression. Retain raw
threshold crossings in those settings as audit counts.

For each PR with at least one confirmed all-site model slowdown, report
the probabilities of three disjoint events.

* No deployment with that outcome was selected.
* At least one was selected but none of those triggered the warning.
* At least one selected deployment with that outcome triggered.

A warning in another setting of the same PR gives no credit. Also show
the expected number of settings tested, warnings by label (including
clear gains), and confirmed settings reached. At full coverage separate
failure of the local screen from a sampling failure. Interpret as a
diagnostic for these fixed input lists. An exhaustively tested panel
does not cover future deployments.
