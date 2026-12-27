# New external projects

After the A100 screen for the released, FlagGems and FlashInfer arms,
add two different projects to test transfer. The initial inspection of
FLA GroupNorm and L2Norm titles and selected public PRs was available.
The bitsandbytes repository was chosen for quantization coverage from its
project description and file list. No timing from either project was used
for selection. Keep these arms separate in every report.

Use replication_frame.py for the file list, Git first-parent history,
title regex and PR identification. Deduplicate by repository and PR.
Inspect every matched change. Include A100 forward operator latency
changes that have a comparable public pre- and post-merge path on the
existing NVIDIA stack. Exclude changes confined to non-A100 backends,
optimizer or gradient code, numerical fixes without a performance path,
compilation/tuning startup only, pure refactoring, or new functionality
without a historical comparison. Do not use direction of published
results for inclusion. Record reasons and retain unsupported cases.

Same performance estimand, budget baselines, validity criteria, 13 rows
and paired three-process procedure as HISTORY.md. Freeze selection and
inputs before speed measurements. No new strategy fitted on this sample.
