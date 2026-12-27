# Completing the comparator build grid

In the first controlled-panel smoke check at 03:27 UTC the CUB runner
could not load the 32-bit negative control on the first parent. The build
list had generated the 32-bit key library only for the PR base and head.
The frozen design already specified the contrast for the first parent
and merge as well. The smoke run stopped before timing the first case.
No production timing was used for this change.

* Extend radix_build.tasks() by those two libraries with exactly the
  existing wrapper and flags. Keep the prior manifest and builder in
  provenance/radix_control0. The new policy table contains the previous
  76 entries unchanged plus four rows (two values per revision).
* Check all 24 libraries needed by the three panels through their loader
  with CUDA execution hidden. Verify the grid in test_radix_coverage.py.
  Keep all negative controls, acceptance criteria, schedule and workloads.
* Repeat the two builds against the separate rehearsal cache. Preserve
  the original REBUILD_ALL.md audit of 251 files unchanged and collect
  the additions separately in radix_control_sizes.csv and
  radix_control_code.csv. The updated clean_extended --clean command
  performs both inventories in a fresh replication. In this run only
  these two records needed to be appended, using --controls-only.
  Verify each device section in rebuild_radix_control.csv.
