# RTX 6000 Ada clock dry run

27 December 2026, revision `c01e91f`. Four 48 GB RTX 6000 Ada cards, 142 SMs
each, SM 8.9, 300 W each, driver 615.71.10. All four ran concurrently.

## Verification with the 675 MHz lock

**All four GPUs sustained 675 MHz graphics and SM clocks.** The user
applied the lock before this run. We checked it without changing it.
Memory read 810 MHz at idle and 9,501 MHz under load. Treat 9,501 MHz
as an observed compute-state clock. The memory setting was not changed.

Each GPU ran 120 seconds of FP16 GEMM followed by 120 seconds of BF16
GEMM. The checker recorded 3,798 samples across four cards after trimming
the edges of each phase. All showed 100% utilization, 675 MHz SM, 9,501
MHz memory and no clock event flags. The peaks below come from an
independent 200 ms logger over the matrix test.

| GPU | SM min–max (MHz) | Peak power (W) | Peak temperature (°C) |
|---|---:|---:|---:|
| 0 | 675–675 | 277.66 | 86 |
| 1 | 675–675 | 266.26 | 85 |
| 2 | 675–675 | 271.42 | 85 |
| 3 | 675–675 | 265.92 | 85 |

Each card then passed the same 244 graph and output checks and 34
endpoint rechecks described below, with 30 seconds each of Ferrum
and Foundry replay. The [independent log](locked-675.csv.gz) includes
all 6,136 samples from the matrix and study tests, including startup and
shutdown. All read 675 MHz for both graphics and SM. Memory read 9,501
MHz in every sample with at least 95% utilization. It also read 810
and 10,001 MHz outside that window. No power or thermal slowdown flags
were sampled. Check memory during active work when applying these
results to a new runner.

## Initial unlocked measurements

The initial test ran at default clocks. The lowest observed graphics
clock under dense GEMM was 720 MHz. We chose 675 MHz to provide three
15 MHz steps of margin. Keep one validated setting across all arms
of a comparison.

The [samples](samples.csv.gz) contain one row per card approximately every
200 ms, excluding the first two seconds and last 100 ms of each phase.
Times are relative to the start of that phase on that card. The initial
load follows [clock discovery](../../experiments/repro/lock_clocks.sh)
with a longer warm-up and sampling window. PyTorch 2.8.0+cu128 allocated
8192 square normal FP16 inputs with seed 27, a preallocated output, and
synchronized every 32 calls. Each GPU ran FP16 GEMM for 120 s, device
copy for 20 s, BF16 GEMM for 40 s and FP16 GEMM for 40 s.

For a separate workload check, the pinned Ferrum softmax and Foundry
top-k sources passed the transfer study's source checks. We used
`experiments.transfer.build.emit` and the timer compiler flags with
`-arch=sm_89` and NVCC 13.4.92. We called the study's `Batch` and
`suite.capture` on the smoke seed, then repeatedly replayed all arms
at the two primary endpoints of each case for 30 s. This uses CUDA
graph launch checks and numerical references. It omits the instrumented
probes and statistical timing protocol. The A100 archive used PyTorch
2.8.0+cu126 and NVCC 12.8.93. Keep the dry run separate from its results.

### What the four cards sustained without a lock

All 5,349 samples in the CSV had 100% reported utilization, P2, and
9,501 MHz memory. The driver listed maxima of 3,105 and 10,001 MHz.
The table shows minimum SM MHz, followed by median SM MHz in parentheses.

| GPU | FP16, 120 s | Copy | BF16 | FP16 retest | Ferrum | Foundry | Peak °C |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 720 (765) | 2610 (2640) | 735 (735) | 780 (795) | 2520 (2610) | 1650 (2265) | 89 |
| 1 | 765 (795) | 2625 (2640) | 765 (780) | 825 (825) | 2505 (2595) | 1740 (2310) | 90 |
| 2 | 735 (780) | 2625 (2625) | 735 (750) | 795 (810) | 2535 (2610) | 1740 (2340) | 89 |
| 3 | 765 (795) | 2670 (2685) | 750 (780) | 825 (840) | 2550 (2640) | 1710 (2355) | 91 |

During the first FP16 run, every card averaged 299–300 W and reported
software power capping (0x4) throughout. During Ferrum and Foundry, all
four also showed software thermal slowdown (0x20) at times. Review cooling
before long concurrent runs. Samples can miss short excursions.

Each GPU passed 180 Ferrum and 64 Foundry graph and output checks, then
18 and 16 endpoint rechecks respectively. These two cases alone cannot
establish a lock for the full study. An aggressively low graphics clock
will change the ratio of compute throughput to memory bandwidth. Record
that choice when interpreting comparisons with A100.

### Unlocked repeat checks

A separate 120 s per dtype run reproduced the 720 MHz floor. It failed
the utilization check because GPUs 1 and 2 each reported a 0% minimum
during FP16. The cause is unresolved. A 75 s per dtype repeat passed
on all four with 100% utilization in the checker's measurement windows.
The simultaneous [200 ms log](repeat.csv.gz) includes startup, the dtype
transition and shutdown. GPU 3 briefly read 70% at the transition.
Among full-utilization samples reporting a software power cap, the minima
in GPU order were 720, 750, 720 and 765 MHz. The checker and logger
sampled independently and can miss different short dips. Across the
initial CSV and this repeat the per-card minima were 720, 750, 720 and
750 MHz. Neither run exercised privileged clock setting.

## Before collecting Ada results

- Keep A100 data and validators intact. Give each physical GPU its own
  output path. Bind the CUDA process and NVML sampler by the same UUID.
  [locked.sh](../../experiments/merge/locked.sh) and
  [telemetry](../../experiments/pilot/common.py) use physical index 0.
  Setting CUDA_VISIBLE_DEVICES alone leaves NVML monitoring GPU 0.
- The [transfer runner](../../experiments/transfer/run.sh),
  [suite](../../experiments/transfer/suite.py) and
  [record reader](../../experiments/transfer/records.py) check A100-specific
  clocks or hardware. Add a separate Ada profile for the new data.
- Target SM 8.9 in [the build](../../experiments/transfer/build.py),
  [TileLang](../../experiments/transfer/tile.py) and
  [merge environment](../../experiments/merge/env.sh). Audit the 108-SM
  launch assumptions in [split.py](../../experiments/transfer/split.py)
  and [layout.py](../../experiments/transfer/layout.py). Distinguish
  keeping launch geometry fixed from adapting to the target device.

## Rechecking an existing lock

The [four-card checker](check_clocks.py) runs 120 seconds each of FP16
and BF16. On the reserved host, use `--expect` to check graphics, SM
and memory clocks against the exact targets without changing any
settings. Run from the repository root with the four GPUs free.

```bash
~/miniconda3/envs/triton/bin/python work/rtx6000/check_clocks.py --expect 675 9501
```

The checker skips the first 2 seconds and final 200 ms of each dtype
for validation, requires at least 95% utilization in each retained
sample and stops at 90°C. Keep sampling during the study.

### Temporary tests on cards starting at defaults

The separate `--lock` mode uses sudo to change both clocks temporarily
and resets them to driver defaults on exit. Avoid it when preserving an
existing lock. If that mode is forcibly killed or a reset fails, the
following commands restore the driver defaults on all four cards.

```bash
for gpu in 0 1 2 3; do
    sudo nvidia-smi -i "$gpu" -rgc
    sudo nvidia-smi -i "$gpu" -rmc
done
```
