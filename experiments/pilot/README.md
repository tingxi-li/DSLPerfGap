# A100 pilot experiments

Read the [results and interpretation](../../analysis/a100_pilot_zh.md) and
the [initial protocol](PROTOCOL.md). The [external sampling protocol](EXTERNAL.md)
defines a separate operator experiment. The [compiler](STACK.md),
[rounding](ROUNDING.md), [training](TRAINING.md), [gradient](GRADIENT.md),
[attention](ATTENTION.md), [scoring](SCORING.md),
[GroupNorm](GROUPNORM.md), [shape-based dispatch](SHAPES.md),
[specialization cost](SPECIALIZE.md),
[paged attention](PAGED.md), [KV storage](CACHE.md),
[additional workloads](EXTENSION.md), [padded output validation](PADDING.md),
[workload order](ORDER.md), [static compilation](FIXED.md),
[constant token values](REPEAT.md), [ordered screening costs](BUDGET.md)
and [an order-dependent alert](ALARM.md)
checks are follow-ups.
See the [measurement notes](CHANGELOG.md) for diagnostics and changes.

## Audit on a CPU

Run all commands from the repository root. For the archived data the analysis
needs Python 3.12, NumPy 1.26.4 and optionally Matplotlib 3.11.2. It does not
download any models, run benchmark tasks or need access to a CUDA device.

```bash
python -m unittest experiments.pilot.test_protocol
python -m experiments.pilot.verify --recompute
python -m experiments.pilot.figures
```

Optionally regenerate the paginated Chinese report with
`python analysis/a100_report.py`. The report build used Markdown 3.11.4,
beautifulsoup4 4.15.0, Playwright 1.66.1 with Chromium, PyMuPDF 2.3,
Noto Sans CJK SC, Lato and DejaVu Sans. These are separate from the GPU
environment. The Markdown source contains direct repository links. The
PDF retains Internet links and internal navigation. The report is a
narrative interpretation of the archived run, not an automatic generator
of conclusions for other devices.

The verifier checks process completion, source digests, positive times,
pairing, overlap between document sets, eligibility, selection order,
workload coverage, accounting and the generated CUDA archive. It rebuilds
the tables from the raw data in a temporary directory and compares the files.
Plots are separate. The raw .jsonl.gz files contain JSON records, one per
line. All timestamps marked s or wall_s are seconds. CUDA event samples and
synchronized host samples in the time rows are microseconds per invocation.
In a given record, element i of all arm arrays comes from block i, in the
recorded randomized order. An inner count above one indicates averaging
over multiple launches. SM and memory frequencies are samples in MHz.
They were not locked. No other compute workload should be active.

| Results under [results/](results) | Interpretation |
|---|---|
| qwen and tiny process logs, choices.csv, model_arms.csv | Decisions saved before the first held-out request and performance of every arm |
| measurements.csv, correctness.csv, measurement_costs.csv | Individual phases, maximum errors, exact and top-1 counts, setup and measurement costs |
| deployments.csv, model_summary.csv, agreement.csv | Three admission thresholds, three latency budgets and a stricter numerical check |
| locality.csv, rounding.csv, fp16_sweep.csv, training.csv | Separate diagnostic and caller checks |
| fp16_exhaustive.csv, gradients.csv, attention.csv, attention_control.csv | All finite FP16 pairs and follow-up gradient diagnostics |
| controls.csv, contrasts.csv | Absolute timings and paired contrasts for the historical cases and interventions |
| codegen_*.csv, layout_*.csv, releases.csv, generated_cuda.tar.gz | Static code generation for SM80 and SM90a, including source hashes and 215 kernel files |
| edges.csv, edge_checks.csv | Tail tests on 15 compiler stacks, including prepadding and mask controls |
| scoring_old.csv, scoring_new.csv, scoring.csv, tail_checks.csv | Selective scoring compiler records, development and test comparisons, tail correctness |
| release_timings.csv, runtimes.csv | Interleaved SM80 images and normal JIT calls on the A100 |
| external/, external_timings.csv, external_failures.csv | Independent process per PR per run, attempts including failures and exclusions |
| external_costs.csv | All 612 attempted cases, one wall-time charge per PR, workload and process. Event time only where recorded |
| decisions.csv, alerts.csv, policy.csv | PR-level decisions, individual screening alarms and cost-bounded simulation |
| external_coverage.csv, baseline_checks.csv, projects.csv | All 34 PRs, baseline sensitivity and counts grouped by upstream project |
| development_points.csv, awq_order.csv, awq_decisions.csv | Alternate development labels and actual execution order on the dequantization case |
| fixed/, fixed_tests.csv, fixed_prs.csv | Original seeds and order with static compilation on all 16 eligible PyTorch-source pairs |
| token_constants.json.gz, token_constants.csv | Output-only Triton fragments, input IDs from the pinned generator and corresponding event samples for vLLM PR 14930 |
| tokens_*.jsonl.gz, token_calls.csv | Compilation records by call in new processes using repeated or varying token values |
| random_policy.csv | Exact distributions over independent random test orders per PR |
| budget/, ordered_costs.csv, deadline_prs.csv, deadlines.csv | Executed order, disk cache state, deadline flags, costs including overruns |
| ao_*.jsonl.gz, ao_order.csv | A prefix insertion on the scale-layout alert with new seeds, compiler graph counts and graph replay controls |
| group_norm.csv, vision.csv | GroupNorm loop interventions and ResNet-50 single-site and full-network effects |
| per_shape.csv, shapes.csv | Per-shape measurements, forecasts, eligibility and deployments on fresh images |
| first_calls.csv, specializations.csv, amortization.csv | First invocations, distinct JIT entries, binary digests, one-argument probes and full-model savings |
| paged.csv, decode.csv | Crossed query, KV and head settings, plus cached TinyLlama inference |
| kv_layout.csv, kv_model.csv, kv_interactions.csv | Same-storage comparisons and upper-bound controls, Multi-News full forwards |
| dot_check.csv, layer_graphs.csv | Diagnostics on an excluded kernel and an alternative LayerNorm baseline |
| extension/, extension_costs.csv, extension_tests.csv, extension_prs.csv | Additional inputs and separate short PR series, with development checks and missing data |
| padding.csv | Whole-workload measurements with chunked post-timing validation for FlashInfer PR 1025 |
| published_h100.csv | Previously published measurements in a different environment |
| runs.csv, cost_by_stage.csv, environment.txt | Process times, per-stage accounting, telemetry and package versions |

Ratios are elapsed time divided by the indicated baseline. A larger value
means a slower implementation. Speedup and selection_gain use the inverse.
For model results, take the median across timing blocks for each request
before pairing. The screening score is the median of those medians.
Intervals use 10,000 bootstrap resamples of paired ratios. The unit is a
request for model checks and a block for a fixed operator case. The
external screening decision uses only run 0, while the labels require the
same workload to regress in runs 1 and 2. The policies are evaluated on
admitted PRs only. Repeated requests, arms, shapes and patches in one
repository should not be treated as independent PRs.

The reference in group_norm.csv has an empty passed field. The checker
rejects comparison of a tensor to the same storage. See passed_raw for
the original decision. static specializes two dimensions, cap reduces
the maximum block size, guard dispatches by group size, and lookup uses
the per-shape time gate. In kv_model.csv, old and new are the original
two combinations. key, value and both use old code with the specified
buffers in the new layout. hybrid runs new code on new K and legacy V.
upper2 passes a larger launch upper bound for a pure decode with old code.
sdpa uses a contiguous cache without paging. Relative to each arm's
unmodified code, same_kernel counts exact agreement with its default
layout. For sdpa the reference is a native cached forward. All layout
views share storage with their backing buffers. In kv_interactions.csv
hold K at its new layout. Each V contrast is new minus legacy V on the
same code. The interaction is the new-code V contrast minus the old-code V
contrast within each pair, then summarized. These exploratory intervals
are in microseconds. As with the other contrasts the bootstrap resamples
paired blocks for the mixed inputs and requests for the model.

## GPU preparation

Use a private venv and a free A100 at CUDA and NVML index zero on x86-64.
The runs used an A100-SXM4-40GB with NVCC and cuobjdump 12.8, PyTorch
2.8.0+cu126, Triton 3.4.0 and TileLang 0.1.6.post1. The second wheel
overlay changes the TileLang stack in a separate interpreter. It leaves
the main environment untouched. Disk caches affect compilation costs.
Use a fresh output directory to keep the archived logs intact.

```bash
python3.12 -m venv /tmp/dslpilot
source /tmp/dslpilot/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 \
    -r experiments/pilot/results/environment.txt
export PILOT_DATA=/tmp/dslpilot-data
export PILOT_ALT=/tmp/dslpilot-alt
export PILOT_VISION="$PILOT_DATA/vision/deps"
export PILOT_OUT="$(mktemp -d /tmp/pilot-run.XXXXXX)"
export TORCHINDUCTOR_COMPILE_THREADS=4 OMP_NUM_THREADS=2 RAYON_NUM_THREADS=4
python -m pip install --no-deps --target "$PILOT_ALT" tilelang==0.1.11 \
    apache-tvm-ffi==0.1.11 torch-c-dlpack-ext==0.1.5 z3-solver==4.15.4.0
python -m pip check
PYTHONPATH="$PILOT_ALT" python -m pip check
python -m pip install --no-deps --target "$PILOT_VISION" \
    --index-url https://download.pytorch.org/whl/cu126 torchvision==0.23.0+cu126
python -m pip install --no-deps --target "$PILOT_VISION" timm==1.0.20 pyarrow==21.0.0
PYTHONPATH="$PILOT_VISION" python -m pip check
python -m experiments.pilot.assets
python -m experiments.pilot.train_assets
# Optional CPU-only integration check with the downloaded TinyLlama weights
CUDA_VISIBLE_DEVICES='' python -m experiments.pilot.check_cached_model
CUDA_VISIBLE_DEVICES='' python -m experiments.pilot.check_kv
python -m experiments.pilot.score_assets
PYTHONPATH="$PILOT_VISION" python -m experiments.pilot.vision_assets
python -m experiments.pilot.published "$PILOT_OUT"
```

Assets are pinned in [assets.py](assets.py), [train_assets.py](train_assets.py),
[score_assets.py](score_assets.py) and [vision_assets.py](vision_assets.py).
No weights, images or text corpus are included. The additional benchmark scripts
load and execute the pinned third-party task and harness code locally.
Keep the checkouts clean. [sample.py](sample.py) rebuilds the checked-in
matrix.csv and exclusions.csv using only the workload declarations.
Run `python -m experiments.pilot.extension --generate` to rebuild
extension.csv after that. Its frozen input set reflects the two primary
entries that could not be run on this A100. Preserve all manifests when
auditing the archive. A new device or a different eligibility set will
need its own selection records.

The additional order experiment takes the archived 24 admissions as given.
`python -m experiments.pilot.schedule` generates schedule.csv from matrix.csv
and results/baseline_checks.csv. The three random orders per PR are distinct
draws made before timing. They can overlap the deterministic orders.
The main analysis in policy.csv uses all 120 possible random orders per PR
with fixed observed costs. In deadlines.csv each order has its own observed
costs. The caught column counts alerts by the deadline, eventual includes
a late last result, and paid_s includes any overrun. Use localized and
localized_final to require a match on the confirmed failing workload.

## Compile with no device visible

The following commands build the two anchors and an additional release scan.
Use the same environment variables as above. A large fragment may take
several minutes and over 10 GiB of host RAM to compile. The release scan
installs independent wheel directories under PILOT_DATA with --setup.
The NVRTC and CUDA runtime 13 dependencies of one historical wheel are
used only during its CPU lowering step. All timed binaries use the same
NVCC and the same A100 CUDA driver.

```bash
for stack in "" "$PILOT_ALT"; do
    for stage in lower layout score_lower; do
        CUDA_VISIBLE_DEVICES='' PYTHONPATH="$stack" _LSE_REEXEC=1 \
            python -m "experiments.pilot.$stage" --out "$PILOT_OUT"
    done
done
bash experiments/pilot/build_releases.sh --setup
bash experiments/pilot/build_edges.sh
python -m experiments.pilot.evidence --out "$PILOT_OUT"
```

## Measure serially

Use separate processes. The log files are opened exclusively. A failed
partial run needs a new output path or explicit archival before retrying.
For rapid setup checks, model, training, vision, group_norm, decode, shapes and kv accept
--smoke. Rounding accepts --sweep. Use a separate temporary --out for these checks.

```bash
set -e
python -m experiments.pilot.embedding_check "$PILOT_OUT/embedding.json"
PYTHONPATH="$PILOT_ALT" python -m experiments.pilot.embedding_check "$PILOT_OUT/embedding_new.json"
python - <<'PY'
from pathlib import Path
import os, runpy, sys
sys.path.insert(0, "ViperBench")
import test_utils
test_utils.RESULTS_DIR = Path(os.environ["PILOT_OUT"])
runpy.run_path("ViperBench/embedding/test.py", run_name="__main__")
PY
for i in 0 1; do
    python -m experiments.pilot.reductions --run "$i" --out "$PILOT_OUT"
done
for i in 0 1; do
    for name in qwen tiny; do
        python -m experiments.pilot.model --model "$name" --run "$i" --out "$PILOT_OUT"
    done
done
export OMP_NUM_THREADS=2
for stage in version_test release_test linear legacy ln_probe store_probe locality linear_scaled training rounding gradient fp16 edges scoring attention_check; do
    for i in 0 1; do
        python -m "experiments.pilot.$stage" --run "$i" --out "$PILOT_OUT"
    done
done
for job in old0 new0 new1 old1; do
    stack=""
    if [[ $job == new* ]]; then stack="$PILOT_ALT"; fi
    PYTHONPATH="$stack" _LSE_REEXEC=1 python -m experiments.pilot.runtime \
        --run "${job: -1}" --out "$PILOT_OUT"
done
for i in 0 1 2; do
    python -m experiments.pilot.external --run "$i" --out "$PILOT_OUT/external"
done
for stage in group_norm vision paged decode diagnose shapes kv; do
    stack=""
    if [[ $stage == vision || $stage == shapes ]]; then stack="$PILOT_VISION"; fi
    for i in 0 1; do
        PYTHONPATH="$stack" python -m "experiments.pilot.$stage" --run "$i" --out "$PILOT_OUT"
    done
done
for i in 0 1 2; do
    python -m experiments.pilot.extension --run "$i" --out "$PILOT_OUT/extension"
done
for i in 0 1 2; do
    python -m experiments.pilot.pad_probe --run "$i" --out "$PILOT_OUT"
done
for i in 0 1 2; do
    python -m experiments.pilot.awq --run "$i" --out "$PILOT_OUT"
done
for i in 0 1; do
    python -m experiments.pilot.specialize --run "$i" --out "$PILOT_OUT"
done
for i in 0 1 2; do
    python -m experiments.pilot.fixed --run "$i" --out "$PILOT_OUT/fixed"
done
python -m experiments.pilot.literals --collect --out "$PILOT_OUT"
for i in 0 1 2; do
    modes=(repeat vary)
    if [[ "$i" == 1 ]]; then modes=(vary repeat); fi
    for mode in "${modes[@]}"; do
        python -m experiments.pilot.repeated --run "$i" --mode "$mode" --out "$PILOT_OUT"
    done
done
python -m experiments.pilot.budget --out "$PILOT_OUT/budget"
for i in 0 1 2; do
    python -m experiments.pilot.alarm --run "$i" --out "$PILOT_OUT"
done
python -m experiments.pilot.verify --out "$PILOT_OUT" --write --recompute
python -m experiments.pilot.figures --out "$PILOT_OUT"
```

The external and extension runners skip completed worker logs, so a command can be
resumed without re-measuring finished PRs. Both keep failed workloads as
outcomes. The budget runner accepts `--start` inclusive and `--end` exclusive
pair indices. It skips complete pairs. Archive both logs of any interrupted
pair before rerunning it with isolated directories. The GroupNorm and
attention follow-ups were selected using
their screening results. The diagnostic script uses a temporary,
shape-padded variant of an excluded task to localize a compilation failure,
and replays the six LayerNorm cases under graph capture. These measurements
are separate from the external denominators, costs and decisions.

In the static-shape follow-up, keep the TorchInductor cache until the
literals command finishes. For the rejection sampler, each new set of
Python token IDs can trigger another compilation within a timed interval.
The collection step regenerates the inputs on CUDA and matches all 768 IDs
to the values produced by the corresponding generated copy program. This
check depends on the lowering pattern of the pinned build. It evaluates
only an explicit set of constant and select expressions on the CPU and
does not execute cache files. To recheck the input generation of the
archive, run `python -m experiments.pilot.literals --replay` on CUDA with
the pinned benchmark available. The standard CPU audit compares against
the archived lists and needs neither CUDA nor the on-disk compiler cache.

## Provenance

The external sample and published H100 data are derived from IBM's
[SWE-KERNEL-BENCH v0.1.1](https://github.com/IBM/swe-kernel-bench/tree/d3c2fb0179f9de8ab242b6b83eeb4da96a1797b1),
credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The pilot selects workloads, adds geometry and rank fields and computes
new ratios. Original kernel implementations retain their upstream licenses.
The [harness](https://github.com/IBM/swe-kernel-bench-harness/tree/347c8188ab124311ecf535f81c43a86533cde012)
supplies argument cloning and result comparisons. The measurement protocol,
pairing, time budgets and decisions are specific to this pilot.
