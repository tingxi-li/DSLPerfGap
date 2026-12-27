# Withdrawn FlagGems comparison

After history pass 0 and part of pass 1, before a second run on this PR,
we withdrew [#1174](https://github.com/flagos-ai/FlagGems/pull/1174).
In pass 0, case 10 (64 × 4096 × 64, axis 1, FP32, integer permutation
values) the old implementation agreed with the reference. The new one
disagreed despite passing the original one-seed check. The grid used on
the split path assumes 8 rows per program, while the NVIDIA configurations
allow 4 or 8. This is a plausible source of configuration-dependent
differences. We did not trace the selected configuration. In addition,
the [code](https://github.com/flagos-ai/FlagGems/blob/4d3584f8c115abb243a6f079ba1fc017bbca5e99/src/flag_gems/ops/argmin.py)
for a different branch (K=1) assumes full tiles. Several planned shapes do
not meet that assumption. Do not rerun the withdrawn comparison.

Retain preflight and screen records only to document attrition. No timing
or policy claim from any of its cases. The remaining launches resumed
at a PR boundary in new Python processes, under the same clock settings.
No grid or eligibility changes for other PRs. Updated the launcher to skip
this PR and offline analysis to keep the planned row with all cases
ineligible. New preflights will have 33 attempted changes, where the original
archive has 34. The files prior to this guard are stored for digest resolution
under provenance/before_quarantine.
