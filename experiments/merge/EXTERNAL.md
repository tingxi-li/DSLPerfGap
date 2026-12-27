# Evidence available in the benchmark release

Descriptive supplement after seeing local A–E outcomes, the earlier pilot
and selected entries in the release. This was designed before computing
the external counts for the 60-change inference cohort. No GPU job changes.

Each task includes a [released timing record](https://github.com/IBM/swe-kernel-bench/blob/d3c2fb0179f9de8ab242b6b83eeb4da96a1797b1/src/swe_kernel_bench/entries/flashinfer-ai_flashinfer/2752/e0/results/target.json).
We use the entire local cohort, including the previously measured cases,
with its original dev/held split. These are external observations by IBM
SWE-KERNEL-BENCH contributors, CC BY 4.0. They are neither a device run
made in this study nor contemporaneous developer-side tests. The extraction,
run conditions and speed-based selection belong to the release. Do not treat
the difference between files as a hardware effect or compiler experiment.

1. For each of 60 changes and 642 unique workloads take the one full,
   successful external run. Require 10 correctness trials, both arms ran,
   no OOM and 100 timings per arm. Check the published medians against the
   upper central order statistic. Keep method names and timestamps. No
   pairing or interleaving assumptions about the two sequences. Calculate
   target median divided by source median. Also use average of the two
   central order statistics and the first/second halves as a diagnostic.
2. Mark a published warning above 1.20 and a development gain of ≥1.10.
   Do both signs occur for the same change in this **external** record?
   Also apply a full-grid geometric gain ≥1.10 and worst ratio ≤1.20 gate.
   Retain all rows whether or not they clear any gate. Report separately
   for the 48 PRs where IBM used a direct source comparison, since other
   baselines can differ from the one chosen by this study.
3. Using local A100 admissions and labels unchanged, ask whether the prior
   files for the same case warned of the local slowdown. Separately check
   the same PR at any other held input. There is one process per external
   task, with no independent replication available on that setup, so its
   warnings are point flags. Do not call a mismatch a false positive.
   Do not use any of these figures to select a policy or set a threshold.
   Use the records only to qualify the external validity of the screen.

The snapshot is a derived subset of the release, without the source
implementations. Recompute with the --source option using the pinned Git
checkout from experiments/pilot/assets.py. Re-run with --source --record
only to regenerate the subset in a measurement copy.
