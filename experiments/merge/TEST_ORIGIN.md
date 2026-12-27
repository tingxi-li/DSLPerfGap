# Would timing an existing functional-test configuration be useful?

Post hoc. The entire A–E screen, all affected identities, QUICK.md and a
preliminary skim of input provenance comments were visible. This audit was
written before looking up the full set of test files across the 60 merges.
This is a source cross-check within A. No independent estimate of a new
method, CI coverage or additional PRs.

The [benchmark paper, Fig. 10](https://arxiv.org/pdf/2612.21630#page=21)
describes extraction from benchmarks, tests and changed code, with timing
withheld from the extraction self-check. We separate project tests from
benchmark examples. Published task names alone can overstate how many
functional tests could be reused. Inspect all 60 tasks in the IBM release.
Start from the provenance comments, workload lists, links and merge diffs.
Follow identifiable functional test files at the exact merge in merges.csv,
including tests cited in launch or benchmark scripts if they perform a
numerical check. This is targeted manual source review, not exhaustive
search of every test tree. Record a rationale even when no mapping is
found. Never use a current default branch in place of the merge.

* Mark a **tuple** match when the named default test, its fixture product
  or a checked explicit call contains the dimensions and mode values that
  describe this task input. Require compatible dtypes, layout, flags and
  grouping for fields represented in the task. Inspect exclusions and
  identify parameter derivations. Flattening batch and sequence to the
  same row count is acceptable for row-wise interfaces if every other
  exposed parameter matches. Keep the derivation. Inputs may differ in
  seed, generator, storage address, wrapper, unexposed settings, numerical
  checker and the revision actually tested in CI. Do not claim byte identity
  or actual project execution. Do not substitute a downstream model or
  a timing table for a functional check.
* Separately mark **related** rows built from functional tests but with a
  partial dimension match, incompatible dtype, crossed ranges, modified
  interface, changed shape or unverified complete parameter product. Include
  only if supported by a specific test or test provenance statement.
  A match to a function name alone is insufficient. Other rows have no
  confirmed link under this audit. Their presence in other tests is unknown.
  Keep a cross-reference to the independently coded development criterion.
* For all A and separately the 35 new PRs, hold the original development
  choice, numerical eligibility and labels fixed. From the additional inputs
  already measured, tabulate coverage and first-alert performance when using
  only the matched rows, then also the related rows. This requires looking
  up the test before timing. Keep zero opportunities visible with zero cost
  and no warning. Show whether confirmed losses would have been covered.
  Include PRs with only one kind of input. Show how many PRs have a choice
  and how many comprise a strict subset of the released rows.
* Compare the **same per-PR number** of tests under random selection,
  original index order, smallest, largest, alternating extremes, power-of-two
  boundary and path. Use every linked row (or cap at one or two additional
  tests per PR). Order linked rows by their original task index, no
  prioritization by measured speed. Also report the exact expectation over
  all permutations within the linked rows up to this same cap. Charge the
  marginal screen costs through the first alert, as in QUICK.md. No elapsed
  time for locating or porting test cases is included. This tests which
  input to time, not whether an existing test script is an accurate timer.
* Distinguish the original test source, the extracted workload and a direct
  re-execution. AIR_TESTS.md, FUNCTIONAL.md and RADIX.md test the third
  question separately on selected cases with different controls. They do not
  backfill labels in the archive analysis.

The source sketches and links are derived metadata. Workloads, indices and
identifiers adapted from [IBM SWE-KERNEL-BENCH](https://github.com/IBM/swe-kernel-bench/tree/d3c2fb0179f9de8ab242b6b83eeb4da96a1797b1)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
