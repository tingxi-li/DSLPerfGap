# Path-based attention sample

This additional arm mitigates opportunistic case finding. It was designed
after the initial screen on the released A100 tasks. We read title histories,
code and PR text (including previously reported losses) before freezing the
grid. We did not run either side on this grid before design. Use the same
admission, independent confirmation, clustering, sensitivities, budgets and
actual-order tests as for the other history arms.

* Enumerate git log --first-parent --follow at three pinned file tips,
  recording every row and the regex outcome in lineage_frame.csv. Target
  vLLM unified_attention and SGLang decode_attention_fwd / extend_attention_fwd.
  See lineage_design.py for exact revisions, paths and title stems. The
  population is performance-title changes along these specific file paths.
  Moves and naming choices can hide other changes. Do not generalize this
  denominator to all attention optimizations.
* Of 203 file-history rows, 34 distinct PRs matched the title and number rule.
  Review each. Remove items outside these APIs or the target device, the
  already counted vLLM #20308 and a compiler-version issue. The 14 remaining
  changes all have merged metadata matching Git. Several edit the same code.
  SGLang #56818 mentions a slowdown after #47410 under another workload and
  device. This is an explicitly known lead. Do not claim blind discovery.
* Preserve the original Git source and launcher. Use package shims only for
  runtime and platform imports, with actual CUDA device and SM count, default
  features, deterministic split control where indicated, ordinary attention
  paths with no optional score mod or Lean decode. Copy helper functions
  verbatim when the rest of a file would import the whole serving runtime.
  Use the SGLang #4553 scheduler for split counts in the new path. Exclude
  shared metadata preparation from the event. This is a dispatcher comparison,
  not a serving benchmark.
* Use contiguous token slots, 16-token pages on vLLM, all-visible prefixes
  on SGLang custom masks and causal visibility on suffixes. Use normal data,
  FP16 or BF16 as recorded. For INT8 per-head KV, quantize with actual absmax
  scales on each token and head, then compare against the dequantized logical
  keys/values. Caller-provided scratch is preallocated, old internal allocations
  are included. In vLLM, supply 16 segments and a threshold of 16 when the
  dispatcher permits scratch on short queries. This is controlled API coverage,
  not a reconstruction of the original scheduler policy.
* 13 inputs per PR. Dimension matches are partial, sometimes just batch,
  window, prompt length or head size. The exact match claims are in lineage.csv.
  Vary shape, raggedness, prefix and query lengths, grouping, split budget
  and masks where relevant. The path policy uses only advance metadata.
  Use a separate FP32, explicitly masked reference with the same logical
  histories and Q. Require all values and history tolerances in HISTORY.md.
  Log invalid and unsupported cases. Report the full grid denominator only.
  Compilation, static device resource limits and architecture guards may
  make a candidate unusable. Never bypass a guard to turn it into a positive.
