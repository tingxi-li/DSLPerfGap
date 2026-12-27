# Numerical evidence in the 52 later PR records

Secondary audit after seeing I and J, some K timings and the L and M
correctness preflights. No new input or timing is selected by these
results. Apply the [body reading rules](EVIDENCE.md) to every attempted
change in I–M. These include 37 GitHub merges and 15 PyTorch landings
linked to closed PRs. Use the landed Git revision for the latter. Never
equate closure with an affirmative GitHub merge flag. Retain the llama.cpp
diagnostic and withdrawal in the sampling frame. No values are imputed.

Use the same archived public bodies that supported workload selection,
read on December 25, 2026. Record text digests both as returned and with CR
removed, line landmarks and original short annotations. Check the PR and
landing URLs, parent and child SHAs, the GitHub merge field for I, J and M
and the previously stored body hashes where available. M includes only
one author account. The same people, code paths or benchmarks can recur.
The annotations are from one pass and are not independent adjudication.

- Count textual before/after numbers separately from relative changes
  and from screenshots, scripts, linked issues or other evidence outside
  the PR body. Distinguish paired numerical levels at any level from two
  numerical values for the forward operator. For the latter require an
  attributable measured operation and exclude evidence in training-only
  contexts. A comparison spanning other changes in a large PR cannot
  establish the performance of the kernel alone.
- Keep a stricter set of body-to-input mappings. Use all printed numerical
  pairs for the selected operation and input scope that map to the
  existing grid. The mapping ledger identifies the field and direction
  (time, cycles, or throughput). Apply each frame's existing panel gate
  to the **A100** measurements of those dimensions. I uses the public
  tables, J the public gate, K the printed entries of #122970 and the
  standard panel for #46170 and #67977, L its panel. M has no qualifying
  paired operator values in the text. Preserve the 16 other inputs in
  every comparison. A documented size, a paired number and an observed
  A100 improvement are three distinct attributes.
- Never treat the published numbers as a replication run on this device.
  Preserve the measurement unit. For relative changes, convert decreasing
  measures to old/new and throughput to new/old. Geometric means across
  sizes use equal weights on distinct input cells. For repeats take
  geometric means within cell before crossing cells. For I use separate
  source-device groups and require agreement of all for the strict flag.
  A PR has only one A100 gate. Duplicate and multi-device reports never
  increase the count of PRs.
- Mark approximate statements (#67977, #9648), different named baselines
  (#97090 and #115013 compare a release, #103314 compares custom code)
  and inferred parameters explicitly. Exclude approximate statements from
  all numerical pass/fail decisions on published values. #67977 gives
  no precision. Keep the two local dtypes with one original statement
  and no double counting. #18343 quotes a separate fallback example,
  which is not the standard dispatch measured in I. It has no mapped panel.
  For #122970 the body prints ten widths. Use only those ten, with the row
  count and FP32 from the referenced tutorial. Do not fill in the omitted
  eighty-eight widths.
- Tabulate separately the effects of restricting the claims to paired
  timings in the text, matching reported sizes, passing the reconstructed
  full A100 panel, passing it in all runs, and requiring that the printed
  numbers also meet the same rule. Report each eligible PR and its two
  criteria, never just the set of failures. These are descriptive checks
  on historical evidence. A PR can explicitly disclose a tradeoff. No result
  implies that a project promised universal speedup or ran these gates.

[review_sources.py](review_sources.py) regenerates the ledger from a
JSON map of canonical URLs to fetched PR records with the original body,
number, URL, merge flag and merge SHA. The bundle includes the ledger,
line numbers and ratios derived from the text. It does not redistribute
the full PR bodies. The offline analysis checks all joins and reproduced
A100 decisions. Hashes alone cannot validate the human reading of prose.
