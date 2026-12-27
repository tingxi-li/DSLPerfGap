# Reading the primary A100 results

Two joined, offline tables provide a route from a landed change to individual
timing logs. The index restates prior decisions. It does not select a new
benchmark, change any gate or treat absence of evidence as safety.

* [change_index.csv](results/tables/change_index.csv) contains **174 distinct
  PR URLs**, with the A extraction retained in place of E for vLLM #20331.
  A and E use different measurements. Both are available in the longer
  table. The landed revision identifies the upstream change. Some experiments
  use isolated paths or public extractions. The revision does not claim that
  a whole application was rebuilt at that revision. In particular use the
  `git_*` fields for the separately interleaved sources of the six A changes
  with confirmed harm. The other A claims are at the extraction level.
* [workload_index.csv](results/tables/workload_index.csv) includes every
  planned primary input. Group by `frame`, `identifier`, `index` for
  the unambiguous workload key. The 2,367 rows include 197 development
  rows and 2,170 held queries. `selected=1` retains one frame per PR.
  `in_denominator=1` limits this to held inputs of the 125 admitted PRs
  in the pooled summary. `confirmed=1` identifies the positive cases within
  a raw frame, so include the denominator filter for URL-level totals.
  Development inputs, below-gate and ineligible PRs have **blank** confirmation
  labels. Ineligible measurements are intentionally omitted from this view,
  even when some diagnostic timings exist. See the underlying per-frame
  logs and exclusion tables. The three raw paths are relative to results/.
  A planned input may appear as invalid in a log. A missing file on an
  excluded row, e.g. a withdrawn comparison, leaves that log path blank.
* The PR record gives the research gate's input list, the first-process
  speedup (old divided by new), and any highest relative alarm chosen using
  the screening pass alone. `parameters` records the explicit dimensions,
  properties and generator options used in the coordinate analysis. Static
  defaults, seeds, input construction and validation are in the per-frame
  code and logs. Names of parameters and the units for sizes vary by operator.
  For B, a shape with axes [0] means reduction over the first dimension.
  For I use the dimensions in ggml order. For M, q stores the query lengths.
* `source_*` columns refer to a single coding pass on public PR text, and
  `public_*` columns refer to the separate review of 16 I–M PRs with mapped
  benchmark panels. Blank means outside the check. A research proxy must
  never be read as the original benchmarking procedure. Public evidence
  is also not a CI log. `git_restored` counts same-input recoveries with
  both original source endpoints, with the meaning in TRANSPORT.md.
* Per workload, suffixes 0, 1, 2 identify independent processes. Time columns
  are in microseconds. `ratio` is the median of the paired new/old ratios.
  `delta` is the median of paired increments. Calculate neither from marginal
  medians. `lo` and `hi` are endpoints of the marginal bootstrap interval
  on the ratio, and `delta_lo` is the paired lower endpoint on the increment.
  `joint` and `joint2` are sensitivity checks from SIMULTANEOUS.md.
  Neither a repeated gate nor the joint check overrides the primary label.
* A development case earns no extra credit for also being present in the
  query menu. Follow [the input protocol](COHORT.md), [native comparison](NATIVE.md),
  [fixed budgets](FRONTIER.md), [public panels](REVIEW_EVIDENCE.md),
  [source check](TRANSPORT.md) and [alarm selection](ALERTS.md).

From the repository root or extracted archive, Python 3 is enough for a
quick count. Full recomputation is described in README.md.

~~~python
from csv import DictReader
from pathlib import Path

root = Path("experiments/merge/results/tables")
with (root/"change_index.csv").open(encoding="utf-8") as stream:
    prs = list(DictReader(stream))
with (root/"workload_index.csv").open(encoding="utf-8") as stream:
    held = [q for q in DictReader(stream) if q["in_denominator"] == "1"]

assert len(prs) == len({p["url"] for p in prs}) == 174
assert len(held) == 1533 and len({q["url"] for q in held}) == 125
for key in ("confirmed", "plus2", "joint", "joint2"):
    selected = [q for q in held if q[key] == "1"]
    print(key, len({q["url"] for q in selected}), len(selected))
~~~
