# A100 closeout for the three research questions

Read the [15-page synthesis](../../work/a100-findings.pdf) or its
[edition with table links](../../analysis/merge_rq_zh.md).
The [offline input explorer](../../work/rq-workloads.html) opens on
PyTorch #144679. Download the HTML and open it locally. A session needs
no weights, credentials, scripts from a CDN or network. Each upstream
link opens a GitHub PR only when selected.

This snapshot closes the A100 data collection for the current paper.
The [original checkpoint](../../analysis/merge_checkpoint_zh.md) and
[original queue](a100_pause.csv) describe the earlier stop. Compare
the [final ledger](a100_close.csv). The four commands for two FBGEMM
studies finished. Two commands for the matched controls were added and
finished. All other queued experiments remain paused, 57 commands in
13 groups. Keep the two prior partial routed-model logs and the MLP
preflight out of completed counts. The complete measurement driver
also contains unrun proposals. Use only the measured stages below.

## Recover the data without a GPU

Start in the repository root on master or in the extracted merge-a100
folder. The zip is a deterministic local export, intentionally absent
from Git because the individual files are versioned. Run the first
command in the extracted folder. The other checks work in either copy.

~~~bash
sha256sum --quiet -c FILES.sha256
python3 -I -S experiments/merge/recheck.py
python3 -I -S experiments/merge/check_retention.py
python3 -I -S experiments/merge/check_rq.py
python3 -I -S experiments/merge/check_mapping.py
python3 -I -S experiments/merge/check_bags.py
python3 -I -S experiments/merge/check_segments.py
python3 -I -S experiments/merge/check_published.py
python3 -I -S experiments/merge/check_published_points.py
~~~

The first two readers start with compressed measurements. check_rq.py
independently reconciles the input exports, all within-PR scalar matches,
the complete 16-input subset calculation, and the diagnostic controls.
check_mapping.py reconstructs probe matrices by thread, launch dimensions,
timing-block ratios, differences, interactions and prediction decisions.
It uses the actual logged precision and exact fractions. Neither the
number of probes nor the number of statistical contrasts is a PR count.

For the full [list of 25 standalone readers](a100_readers.txt), run

~~~bash
while IFS= read -r reader; do
  python3 -I -S "experiments/merge/$reader.py" || exit 1
done < experiments/merge/a100_readers.txt
~~~

To recompute all completed tables in a temporary directory, use Linux
and Python 3.12 with assertions enabled. The dependencies can be staged
before taking the machine offline. The verifier compares bytes without
writing over the archive. Use --a100 to verify all completed stages
and reject missing or surplus tables. An unrestricted run also requires
the unmeasured stages.

~~~bash
python3.12 -m venv /tmp/merge-analysis
source /tmp/merge-analysis/bin/activate
python -m pip install -r experiments/merge/audit-requirements.txt
export CUDA_VISIBLE_DEVICES=''
python -m experiments.merge.verify --a100 --jobs 4
python -m experiments.merge.partitions --partial
python -m unittest discover -t . -s experiments/merge -p 'test_*.py'
python -m experiments.merge.bundle --a100-snapshot --dest work/merge-a100.zip
~~~

From the Git checkout the export can also be checked against the
recorded SHA-256 with **sha256sum -c work/merge-a100.zip.sha256**.
Use the archived PDF bytes for that comparison. Rendering documents
may change their metadata.

To regenerate the new figures, report and offline explorer install
[the viewing dependencies](../../analysis/merge/view-requirements.txt),
Chromium for Playwright and the Lato and Noto Sans CJK SC fonts.
The PDFs are already included. PDF metadata may differ across renders.

~~~bash
python -m pip install -r analysis/merge/view-requirements.txt
python -m playwright install chromium
python analysis/merge/rq_figures.py
python analysis/merge/rq_view.py --test
python analysis/merge/list_figure.py
python analysis/merge/listdoc.py
python analysis/merge/rq_report.py
~~~

## What the new calculations mean

The [input index](RESULT_INDEX.md) and primary protocol remain unchanged.
The new [RQ synthesis](rq_evidence.py) is a retrospective analysis.
It does not use extra workloads to relabel the original 125 decisions.

* **rq1_profiles, rq1_points.** Group by PR URL. The suffix 0 in the
  original index is the screening process. The point plotted for a
  held input averages the two confirmation medians. Bounds span both
  processes. Keep the worst paired ratio's time increment distinct from
  the largest paired increment. Ties use the lowest index. A confirmed
  gain requires both upper bounds at or below 1/1.10. A loss requires
  both lower bounds strictly above 1.20. In the remaining cases, not_loss
  means the upper bounds exclude a loss by this margin. Open points
  are unresolved. The mean is unweighted over the available held inputs.
* **rq1_guards, rq1_ranks, rq1_rank_inputs.** Keep the confirmation
  definition fixed when varying a screen. For the rank check, keep the
  screen fixed and vary the confirmation bounds. For 31 independent
  pairs with a continuous common distribution the probability of the
  population median lying between the k-th and (32−k)-th sample ranks is
  1 − 2 × sum(C(31,i) for i from 0 to k−1) / 2^31. The nominal 95%
  percentile-bootstrap ranks 11 and 21 have 92.92% continuous-model
  coverage. Ranks 10 and 22 give 97.06%. This calculation is per
  median and does not assume a continuous distribution for real GPU
  measurements. Quantized ties and dependence matter. See [the raw
  audit](RECHECK.md) and [the simultaneous sensitivity](SIMULTANEOUS.md).
* **rq1_coverage.** Exact expected count under uniform sampling without
  replacement, conditional on observed labels. No gate re-evaluation,
  stopping rule, retests, duration estimates or unmeasured workloads.
  **rq1_robustness** omits each represented repository once. This is
  a sensitivity analysis on an intentionally selected sample.
* **rq1_menus.** The original and supplemental projects remain separate.
  [Public and held panels](AUGMENT.md) have 17 qualifying changes.
  In [the single-integer experiment](NEIGHBORS.md) all_perturbations
  counts the deduplicated requests beyond the public rows. The different
  column keeps only the requests labeled new by that experiment. There
  are 2,284 and 2,271 respectively. A change may be positive in both
  experiments. These are two opportunity sets, never two new samples.
* **rq2_inventory, rq2_dimensions.** Include all 125 changes, even those
  with no confirmed regression. Link every positive to its historical
  status, an example contrast, its limitation and an anchor in the
  [long report](../../analysis/merge_study_zh.md). A field left empty
  denotes missing coverage in that panel. The screen for mapping_scope
  checks the literal operator contracts of [the new controls](MAPPING.md).
  Only Repeat and four Tile implementations expose the same historical
  operator contracts. Of these, the two design examples were selected
  with knowledge of failures. The remaining three provide matched
  specifications for **rq2_tile**, without byte-identity or new code
  interventions. A different contract says nothing about whether the
  same physical mechanism might apply. This is not a taxonomy of 125
  established root causes.
* We rejoin [A–F](MATCH.md), including F's separate export, and
  [I–M](REVIEW_COORDINATES.md). Only non-development settings count.
  A scalar is one changed leaf in equal structure. The script checks
  all 10,187 possible pairs within changes against the matching catalogs.
  The field sensitive requires a simultaneous lower bound over 1.20
  on the larger ratio divided by the smaller with the same orientation
  in both confirmations. both_gain counts the subset with gains at both
  ends. reversal requires gain and loss. The stable variants apply
  simultaneous bounds to these endpoint claims. Dimensions overlap by
  PR. They can describe multiple lower-level changes to executed work.
* **rq2_edges, rq2_controls, rq2_counts.** Use only [the independent
  diagnostic remeasurements](LATER_GRID.md) of the selected later grids.
  These require all three processes. Here a confirmed gain uses strict
  upper < 1/1.10. Orient each flip from gain A to loss B. An excluded
  reversal requires that neither orientation could meet both inequalities
  within the reported bounds. For example A cannot be the gain and B
  the loss if A's lower bound is at least 1/1.10 or B's upper bound is
  at most 1.20. Check the reverse as well. Marginal bounds do not imply
  joint coverage, so also report the simultaneous two-parent analysis.
  Parallel controls must be actual observed edges of a complete square.
  Keep the PR and both endpoints of the same scalar transition and
  change only one other scalar. One edge can have several controls. Counts
  of edges with a particular type of control may overlap. No general
  equality of payloads is assumed. Parameter matches do not imply
  identical input contents. The interactions here combine endpoint bounds
  within process. They have a different design from the paired blocks below.

## Read the planned contrasts and their limits

The internal [protocol](MAPPING.md) was committed locally at 73cca9e
before the first FBGEMM timings. The builders and test harness were
committed by 224934e before the matched run. Upstream claims and source
were visible. These hashes fix the plan locally and do not constitute
external registration. #7021 is a dependent extension of #6835.

For [the primary rows](results/tables/mapping_primary.csv) filter
role=primary, scope=evict and method=ordinary. Rows in other scopes
and with simultaneous bounds are sensitivity checks. Each PR contributes
one primary pair. I compares the historical new/old ratio at B with
that at A. Q compares the ratio of two fixed-input controls at B with
the same contrast at A, both in the same block. For L the control
changes the allocation from 32 to 4 threads per list. For G it changes
the split from 2 to 32 working blocks per task. A negative change in
microseconds is a saving. See [all planned pairs](mapping_pairs.csv)
and [the run-level effects](results/tables/mapping_effects.csv).

| Role and PR | Expected historical endpoints | Observed A, B | Control Q | Control change at A / B in µs |
| --- | --- | --- | ---: | ---: |
| L development, Repeat #43354 | gain to loss | gain, loss | 0.382 | −2.05 / −21.50 |
| L transfer, FBGEMM #6835 opt-in | loss to gain | open, gain | 0.387 | −13.82 / −34.82 |
| G development, Tile #11053 | gain to loss | gain, loss | 0.305 | −1.02 / −80.90 |
| G transfer, FBGEMM #6998 | I below 1/1.20, no endpoint reversal required | gain, gain | 0.081 | +3.07 / −465.92 |

Read **native_I_pred**, **direction_pred** and **result** separately.
All four native interactions passed their directional margins. The
fixed-input control predictions also held. The historical #6835 at A
was slower by about 12.1%, with a ratio envelope of 1.116–1.132. Its
predicted slowdown above 20% failed in this preparation. The label
open means the effect falls outside the three declared categories
of gain, near parity and loss. With immediate replay its simultaneous
bounds intersect the loss threshold. #6998 moves the relative effect
farther from unity. Q below one alone cannot demonstrate less sensitivity.

The [execution records](results/tables/mapping_execution.csv) count
threads that entered the element loop and blocks with payload work in
separate instrumented executions. The G sham launches the large grid
with only two productive blocks per task. Unique SM IDs bound the set
of SMs visited during that observation. They do not measure simultaneous
residency, instruction utilization or memory transactions. The data
support a response to work assignment. No claim of a unique bottleneck
or a general frequency of these mechanisms follows.

## Rerun the added panels on an A100

GPU runs require a separate Git working copy. The CPU archive is
self-contained for analysis. Reusing its results directory for a
measurement would mix the recorded and new environments. Start in the
Git repository. Use the versions, disk requirements, clock permissions
and external source terms in [the full setup](README.md) and
[environment record](environment.txt). The example assumes an idle
A100-SXM4-40GB at index 0, CUDA toolkit 12.8 and Python 3.12.3.
Keep the toolkit and the PyTorch CUDA 12.6 runtime separate. No
model weights or hardware performance counters are needed for these
additional panels. Use a fresh path each time.

~~~bash
set -e
export STUDY_RUN="$HOME/merge-matched"
mkdir -p "$STUDY_RUN"
python3.12 -m experiments.merge.prepare copy --directory "$STUDY_RUN/source"
cd "$STUDY_RUN/source"
export MERGE_DATA="$STUDY_RUN/data"
export PILOT_DATA="$STUDY_RUN/assets"
export MERGE_CACHE="$MERGE_DATA/cache"
export BAG_REPO="$MERGE_DATA/fbgemm"
python3.12 -m venv "$STUDY_RUN/env"
. "$STUDY_RUN/env/bin/activate"
bash experiments/merge/install.sh
. experiments/merge/env.sh
python -m experiments.merge.prepare check
python -m experiments.merge.prepare sources
python -m experiments.merge.bags_graphs --fetch
python -m experiments.merge.lanes_build
python -m experiments.merge.ort_build
python -m experiments.merge.bags_build
python -m experiments.merge.segments_build
python -m experiments.merge.mapping_build
~~~

The general source preparation includes pinned Git histories, FBGEMM
source and generator checks, and ancillary assets of the study. With
the pinned source repositories already present, the FBGEMM checks
can also be run individually with bags_source, bags_skew and
segments_source. See [the data source](BAGS.md) and [sum contracts](SEGMENTS.md).
The locked wrapper checks for competing users, sets clocks and resets
them on exit. It needs permission for the clock commands. On this host
the memory clock lock was unsupported. We checked the recorded readings
in every timed log. Follow the local reservation procedure before running.

~~~bash
bash experiments/merge/locked.sh python -m experiments.merge.bags_suite --smoke
bash experiments/merge/locked.sh python -m experiments.merge.segments_suite --smoke
bash experiments/merge/locked.sh python -m experiments.merge.bags_suite
bash experiments/merge/locked.sh python -m experiments.merge.segments_suite
bash experiments/merge/locked.sh python -m experiments.merge.mapping_suite --smoke
bash experiments/merge/locked.sh python -m experiments.merge.mapping_suite
python -m experiments.merge.verify --stage sparse_transfer mapping --publish
~~~

Only publish into that new measurement copy. Preserve new attempts,
failed checks, code digests and all three timing processes. Inspect
deviations against the archived predictions. The complete A100 stage
list is for the existing archive. The new subset above has no measurements
for the other stages.

## Check the clean build

We compiled the same pinned fragments with CUDA hidden and a new
measurement directory and build cache. Of the products used by these
panels, the [25 source hashes](results/mapping_products.csv) and all
[436 SM80 device text sections per build](results/mapping_sections.csv)
matched between builds. Host text matched in 19 of 25. Whole shared
objects differed in all 25. See [product-level comparisons](results/tables/mapping_rebuild.csv).
Matching device code does not independently establish identical host
behavior or repeat the GPU timing measurements. The offline verifier
reconciles recorded digests. The external build caches are omitted.

For a fresh comparison, repeat the build above in a second location
using the same pins and a new cache, leaving out the GPU calls. Set
CLEAN_RUN to that second root. From the first measurement copy with
its original cache and environment, run the following. The destination
must be new. This captures a separate set of hashes.

~~~bash
python -m experiments.merge.mapping_rebuild \
  --clean-cache "$CLEAN_RUN/data/cache" \
  --clean-results "$CLEAN_RUN/source/experiments/merge/results" \
  --dest "$STUDY_RUN/digests"
~~~

The [hardware inventory](results/tables/hardware.csv) covers 2,232
completed logs, including studies outside the primary sample. It
retains 1,027 records marked invalid by their individual protocols.
These records span several diagnostic panels and preflights. They are
neither unique PRs nor confirmed slowdowns. All 478,064 device samples
read 1,215 MHz for both clocks and reported no competing compute process.
See [the per-process inventory](results/tables/inventory.csv) and
[the archived source paths](results/tables/protocol_files.csv) for details.

Use **results/** for completed timings. We preserve the original bytes
of three interrupted gzip files under **attempts/**. These files lack
the end-of-stream marker. They explain the [burst restart](attempts/burst_interrupted/README.md)
and [two early llama.cpp stops](GGML_AMENDMENT.md). They are covered by
the archive manifest and excluded from all timing estimates. Do not
pool attempts, smoke tests and completed measurements.
