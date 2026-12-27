# Transfer of workload interactions in inference kernels

This is a targeted RQ2 supplement to the [A100 study](../../work/a100-findings.pdf).
The original sample and 57 paused jobs are unchanged. The [new report](../../work/rq2-transfer.pdf)
and [linked Chinese edition](../../analysis/rq2_transfer_zh.md) explain which claims carry
over to another implementation. Each PR contributes at most one observation per test.

[One-page evidence matrix](../../work/transfer-evidence.pdf) · [English account](../../analysis/rq2_transfer_en.md) · [Offline explorer](../../work/rq2-transfer.html)

## What the data support

Among nine additional changes on one A100, eight satisfy the prespecified
controlled intervention. Seven satisfy the required direction and size of
the historical interaction. Five meet all history-specific predictions,
including gains, parity where applicable, and the effects of removing
short-row guards. Two histories reverse on their prespecified primary
endpoints. Six can rule out such a reversal on those endpoints, and one
remains unresolved. The split group never required a reversal for success.

| Scope | Changes | Intervention | Historical interaction | Historical conjunction | Reversal at A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original positive tests including one retest | 10 | 9 | 8 | 6 | 2 |
| Additional tests | 9 | 8 | 7 | 5 | 2 |
| Exclude every previous project | 6 | 6 | 6 | 4 | 2 |
| Additional row assignment tests | 5 | 5 | 4 | 2 | 2 |
| Additional task splitting tests | 4 | 3 | 3 | 3 | 0 |

Check the [overlap correction](PR_OVERLAP.md). FlashInfer #5614 is a
retest from the main cohort. GoAI #647 is a separate negative control.
The no-previous-project subset contains two stage-level split tests.
Omitting these as well leaves four row tests and zero split tests.
This purposive panel cannot estimate the prevalence of a mechanism.

The [timeline](PLAN.md) and [operational rules](DECISIONS.md) precede
the first timer. The [raw logs](results/raw), [main results](results/tables/primary.csv),
[full contrasts](results/tables/evidence.csv), [exclusions](results/tables/transfer.csv)
and [source pins](source_files.csv) are versioned. In the supplemental
exploration of all settings, all five row histories reverse within the
recorded grid at fixed row count, including cases missed by the primary
pair. This result must not be used to upgrade the primary predictions.

## Why the intervention and the historical test are different

The short-row kernel uses W1, W4 and W32 for one, four and 32 assigned
threads per row. P1 and P4 reserve the full warp while retaining the
same active width as W1 or W4. Packing changes coalescing and which
other rows execute at the same time. The device probes count entry and
loop visits. They cannot measure transactions or dynamic instruction
efficiency.

All five controls use a common grid-stride loop. The separate `always`
arm launches the corresponding project's own warp branch instead.
All five incurred a loss at B and an interaction above 1.20 against the
parent. Three met the additional requirement of a gain at A. Two require
a guard bypass at B. These are [branch measurements](results/tables/wide_paths.csv).
Only `new` describes the selected historical path. An exploratory
[comparison with and without guards](results/tables/guard_paths.csv) keeps
all 21 bypassed settings, including the four without confirmed loss under
the primary preparation.

For task splitting, Yn means n productive blocks per task. `idle1` launches
as many blocks as Y8 while only one per task works. The two historical
paths instead use their own launch rules. In ArgMax the parent scans
serially, whereas even Y1 performs a cooperative reduction. The controlled
gain at B and the ratio of gains between B and A are separate requirements.
All four split tests raised the number of SMs visited, yet one failed the
required savings. Visits span the whole execution and carry no claim
about simultaneous residency.

## Reproduce the results without a GPU

Run commands from the repository root or the root of the extracted
supplement. Python assertions must be enabled. Use the Python 3.12
environment below for byte-level CSV comparisons.

```bash
python3.12 -m venv /tmp/rq2-audit
source /tmp/rq2-audit/bin/activate
python -m pip install numpy==1.26.4
python -m experiments.transfer.verify
```

This command regenerates 21 CSVs in a temporary directory and requires
byte equality. It verifies the plan, seed and randomization, source digests,
untimed preflight links, device metadata, numerical results, graph and
probe records, confidence intervals, comparison groups, tables and
the logged object-code comparison. It runs the [unit tests](test_effects.py)
and an [independent reader](crosscheck.py) that uses only the Python
standard library. Run the latter on its own with
`python3.12 -I -S experiments/transfer/crosscheck.py`. It reconstructs
39,276 intervals, checks 9,576 decisions, 2,420 supplementary effects and
the joins to the actual guard paths. No remote access or CUDA is needed
once Python and NumPy are available.

To keep a working copy of all regenerated tables, use a fresh directory.

```bash
tables="$(mktemp -d)"
for stage in effects diagnostics alignment paths; do
    python -m "experiments.transfer.$stage" --out "$tables"
done
diff -qr experiments/transfer/results/tables "$tables"
python -I -S experiments/transfer/crosscheck.py "$tables"
```

### Read the evidence

| File under `results/` | Observation or use |
| --- | --- |
| `raw/<case>-<r>.jsonl.gz` | One independent process. File 3 is untimed. Run 0 screens, runs 1 and 2 confirm. |
| `logs/` | Source fetch and timing driver logs including clock messages. |
| `build/objects.csv`, `build/sections.csv` | Comparison to a second build, including SM80 symbol names and code hashes. |
| `tables/runs.csv` | Environment, checks, measured revision, file hashes and telemetry by process. |
| `tables/scope.csv` | Repository, first parent, landing, upstream PR, overlap and operator boundaries. |
| `tables/probes.csv`, `tables/launches.csv` | Separate assignment runs and captured graph nodes. |
| `tables/visits.csv`, `tables/placement.csv` | Confirmations only. Per-warp visit summaries and useful block distributions across SMs. |
| `tables/drift.csv` | Duplicate parent median check by process and workload. |
| `tables/settings.csv` | Arm times in µs and paired changes at one workload. |
| `tables/effects.csv`, `tables/tails.csv` | Per-process medians, interval envelopes and multiplicity. |
| `tables/evidence.csv`, `tables/primary.csv` | Pair × preparation × rank × absolute requirement, and the primary slice. |
| `tables/summary.csv`, `tables/transfer.csv` | Counts by family and exclusions, with one vote per PR. |
| `tables/steps.csv`, `tables/descriptive_tails.csv` | Post hoc decomposition with a combined tail count. |
| `tables/grid.csv`, `tables/alignment.csv`, `tables/agreement.csv` | Post hoc matches on the full frozen input grid. Distinct inputs are nested within PRs. |
| `tables/wide_paths.csv`, `tables/guard_paths.csv` | Project warp branches without the common row loop, followed by the exploratory guard comparison. |

Use `scope=evict`, `method=joint`, `absolute=0`, `pair=primary` and
`group=extra` in `transfer.csv` for the nine primary observations. The
`fresh` subset excludes all old projects. The recorded `extra` field
on an individual row means a PR outside the old index. The negative
control is outside that index but remains excluded from the nine.
In `evidence.csv` and `primary.csv`, `component` tests the controlled
schedule, `native_direction` includes a magnitude requirement,
`native_prediction` includes every applicable endpoint, and `reversal`
requires an actual gain and loss. A value of `refute` for reversal
rules out that specific endpoint pattern. A blank field denotes an
inapplicable comparison.

Times are CUDA event µs. Calculate ratios and signed increments within
each randomized block before taking medians. Then average the two
confirmation medians and, where applicable, both parent captures.
The confidence envelope takes the smallest lower and largest upper
rank over all relevant confirmations and references. The 68,520 one-sided
tails include the exploratory decomposition. The 1.59% union bound for
ranks 3 and 29 assumes independent signs within a process. It is
conditional on these inputs. The unit of generalization is a change.
No sampling interval for an upstream population is implied.

## Rebuild the report and explorer

The [English text](../../analysis/rq2_transfer_en.md) and Chinese
report are written for the recorded data. The Chinese generator checks
the quoted examples in addition to linking the tables. It intentionally
fails if different data invalidate the text. Read the
[interactive file](../../work/rq2-transfer.html) directly in a browser.
It uses no CDN. Its shareable URL fragment stores the case, pair and
measurement choices, for example `#ort/primary/evict/joint/0`.

```bash
python analysis/transfer/explore.py
python analysis/transfer/report.py --markdown
```

To render the PDF, install Lato and Noto Sans CJK SC fonts and Playwright's
Linux browser dependencies. In a separate presentation environment run

```bash
python3.12 -m venv /tmp/rq2-view
source /tmp/rq2-view/bin/activate
python -m pip install -r analysis/merge/view-requirements.txt
python -m playwright install chromium
python analysis/transfer/charts.py --pdf
python analysis/transfer/explore.py --test
python analysis/transfer/report.py
```

The browser test exercises all 1,272 combinations with networking disabled.
The six SVG plots are generated from unrounded table values. The print
pipeline tests figure and page bounds and internal links. Chromium PDF
metadata and fonts can differ by machine.

## Rebuild the device functions

Use Linux x86-64, Git, Python 3.12.3, NVCC 12.8.93, cuobjdump and g++ 13.3.0.
The recorded system had Ubuntu 24.04 and an NVIDIA 580.105.08 driver.
PyTorch used its CUDA 12.6 runtime. The external compiler targets SM80 for
both versions and the diagnostic arms. No GPU timing is required to
compare a fresh build. Select a new directory outside the repository.

```bash
export RQ2_WORK="$(mktemp -d)"
export TRANSFER_CACHE="$RQ2_WORK/build"
export MERGE_CACHE="$RQ2_WORK"
export GEN="$RQ2_WORK/tlgen"
export CUDA_HOME=/usr/local/cuda
python3.12 -m venv "$RQ2_WORK/timer"
source "$RQ2_WORK/timer/bin/activate"
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 \
    -r experiments/pilot/results/environment.txt
python -m pip install --only-binary=:all: --no-deps --target "$GEN" \
    tilelang==0.1.12 apache-tvm-ffi==0.1.11 z3-solver==4.15.4.0 \
    torch-c-dlpack-ext==0.1.5 ml-dtypes==0.5.3
python -m experiments.transfer.upstream --fetch
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$GEN:$PWD" python -m experiments.transfer.build
CUDA_VISIBLE_DEVICES='' python -m experiments.transfer.verify --build
```

Adjust `CUDA_HOME` to the installed 12.8 toolkit. The [source
registry](source_files.csv) identifies 52 files from public histories.
The fetch verifies the first parent for each landing and every source
digest. Keep `$GEN` local to the build invocation. For SGLang both
historical project files require TileLang 0.1.12. The same frontend
lowers both functions on the CPU, followed by the common NVCC.
The timing environment records TileLang 0.1.6.post1 as installed
metadata. Timers call the already compiled device functions. No compiler
version is an experimental factor.

A fresh build is compared directly to the logged sources, symbols,
host .text and device .text by `verify --build`. A complete .so may
have a different hash. The original comparison between separate
caches matched 96 of 96 GPU functions and 22 of 22 host code sections
while none of the 22 libraries were byte-identical as a whole. The
preflight logs retain the actual measured file digests and commands.
The archive omits external source trees and generated executables.

### Optional new A100 replay

The recorded study has stopped. To make a new measurement, use a Git
checkout because the recorder logs the current revision. Use the same
build, a dedicated idle A100-SXM4-40GB with 108 SMs visible as GPU 0,
working NVML, and permission for noninteractive `sudo -n nvidia-smi`
clock control. The lock checks for competing processes and releases
the clock settings on exit. On the measured device memory locking was
unsupported. Readback at each boundary was 1,215 MHz for both clocks.
These checks will stop a run on an incompatible board.

```bash
export TRANSFER_RAW="$RQ2_WORK/fresh-raw"
export SM_MHZ=1215 MEM_MHZ=1215
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2
bash experiments/merge/locked.sh bash experiments/transfer/run.sh smoke
bash experiments/merge/locked.sh bash experiments/transfer/run.sh time
python -m experiments.transfer.verify --raw "$TRANSFER_RAW" --out "$RQ2_WORK/fresh-tables"
```

Raw files are opened exclusively. A future score uses its own raw data
for all timing, validity and probe decisions. It writes the nine core
tables plus the study scope and exclusion counts to an empty directory.
Keep these separate from the historical 21-table audit. A new measurement
can change decisions. Archive-specific plot checks and native code
comparisons should not be substituted for validation of new results.

## Provenance and scope of the archive

| Revision | Event |
| --- | --- |
| `4028464` | Frozen source screen, decisions, settings and pairs before the new timings. |
| `9986cae` | Bound upstream paths and instrumentation, then ran untimed smoke sessions. |
| `04d37ff` | Operational scoring notes and preflight logs before the first timer. |
| `9fe3a48` | PR overlap correction during screening, before confirmations. |
| `5974566` | Timed runs, source rebuild comparison and primary inference. |
| `8ff723d` | Supplementary matching and execution descriptors. |

This timeline records local Git versions. It does not assert external
registration or blindness to public performance reports. The planned
stop was reached. No other queue was run. The original assessment,
model panels and root-cause inventory are separate evidence.

To create the compact archive from the checked-in files run
`python -m experiments.transfer.bundle` and
`sha256sum -c work/rq2-transfer.zip.sha256` from the repository root.
In the extracted directory run `sha256sum -c FILES.sha256` followed by
the CPU check above. The supplement contains the original report and
the prior tables needed for these checks. The wider A100 history lives
in the [main repository](https://github.com/tingxi-li/DSLPerfGap).
