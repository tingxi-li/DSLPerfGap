# Release ancestry and file persistence

Post-hoc source check of the 122 distinct PR URLs in EVIDENCE.md, the five
follow-ups, G, H and #19152. The eight affected A/B changes were already
known. We also retain the context-only reference to FlashInfer #5013.
This check does not alter the samples, eligibility, inputs or timing labels.
Keep all denominators by study. "Released benchmark" elsewhere refers to the
IBM task archive. The snapshots here concern each original upstream project.

## Reproduction

* Collect public release metadata and tag targets for the eleven repositories
  via the GitHub REST releases endpoint (per_page=100, from page 1 until a
  short page) and git ls-remote --tags. Filter to published before 2026-12-24
  23:10 UTC. Keep 931 ID, publication time, tag, draft/pre flag, URL and
  peeled commit records. No release text. ship_releases.csv is the immutable
  reference. The original raw JSON filenames for a metadata comparison are
  release_PROJECT_PAGE.json and tags_PROJECT.txt. Future public lists can
  change. Never silently replace a missing pin by the current ref.
* For each PR use its merge commit, including squash merges. Select all
  published at or after its GitHub merge time with three numeric components,
  optional v, no draft or prerelease. Compare the broader rule accepting two
  through four numeric components and optional .postN. Order by GitHub
  publication time then tag name. Take the first with the merge commit as
  an ancestor of the peeled target. Check all earlier qualifying tags too.
  Keep separate codes for no candidate and none containing that commit.
  ship_ancestry.csv is the union of visited pairs across both rules.
  Some package releases do not have a corresponding GitHub record.
* Record the target commit time separately. A current tag can point to
  a commit dated after the publication time. Its historical target and the
  packaged binary are unknown. Conversely, a matching timestamp is not
  proof of an identical historical artifact. Treat all tags as **current
  source snapshots**. Report counts with these time mismatches removed.
* Compare paths touched by the merge vs its first parent, excluding pure
  mode changes. Retain the full before/after and snapshot Git object IDs in
  ship_paths.csv. Include ancillary files, tests and generated tables.
  Renames become one deletion and one addition. Count unchanged postimages
  at the same path, skipping deletions. A single identical file can be a test.
  All paths being retained can be too strict if only a benchmark table changed.
  Neither test implies the current package calls the same kernel. Also compare
  one named implementation file per affected PR, chosen after seeing results.
  In #952 the operator file matches and the separately edited NVIDIA
  heuristics file has identical ASTs for all six argmax helpers and both
  argmax configuration entries. The --source option checks this separately.
* Run python -m experiments.merge.release_record after ledger. The offline
  default joins the three reduced tables, checks tag selection and recomputes
  ship.csv, ship_counts.csv and ship_sensitivity.csv. Add --source to verify
  each relationship with non-shallow local Git histories in MERGE_DATA,
  --fetch to retrieve missing objects from GitHub, and optionally --metadata
  DIR to verify the original input lists. The --record flag regenerates
  ancestry and blob records in a measurement copy only.

## Checks on interpretation

* The main implementation file is byte-identical for five of the seven
  A/B affected PRs with a matching tag. The five are Liger
  [v0.8.0](https://github.com/linkedin/Liger-Kernel/releases/tag/v0.8.0),
  FlashInfer [v0.6.7](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.6.7),
  vLLM [v0.8.0](https://github.com/vllm-project/vllm/releases/tag/v0.8.0) and
  [v0.9.2](https://github.com/vllm-project/vllm/releases/tag/v0.9.2), and
  FlagGems [v4.2.0](https://github.com/flagos-ai/FlagGems/releases/tag/v4.2.0).
  FlagGems #12859 was merged on the cutoff day with no subsequent
  qualifying [release](https://github.com/flagos-ai/FlagGems/releases).
* [TensorRT-LLM v1.0.0](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.0.0)
  contains the release cherry-pick #7068. The mainline #6818 appears in
  [v1.1.0](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.1.0)
  under the ancestry rule, with a changed file. These are related changes.
  See EVIDENCE.md and HOST.md before interpreting a timing result.
* [vLLM v0.9.0](https://github.com/vllm-project/vllm/releases/tag/v0.9.0)
  was published on May 15 2025. The current [commit](https://github.com/vllm-project/vllm/commit/58738772410c5e0d60b61db39538a9b313d2d7ad)
  is dated May 27. The unified attention file has changes since #16828.
  See LONG.md for the source replay and caveats. The other snapshots include
  [v0.8.5](https://github.com/vllm-project/vllm/releases/tag/v0.8.5),
  [v0.9.1](https://github.com/vllm-project/vllm/releases/tag/v0.9.1) and
  [v0.10.0](https://github.com/vllm-project/vllm/releases/tag/v0.10.0).
* FlashInfer [v0.7.0](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.0)
  has #4733's two implementation files exactly. The later
  [#5013](https://github.com/flashinfer-ai/flashinfer/pull/5013) merges before
  that publication but first matches
  [v0.7.1](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.1).
* For [cuML #5187](https://github.com/NVIDIA/cuml/pull/5187), the historical
  PR merge and a second object in the current history share commit time,
  subject and exact old/new blob pairs. Only the second is an ancestor
  of [v23.04.00](https://github.com/NVIDIA/cuml/releases/tag/v23.04.00).
  Preserve the original no-ancestor result. This one documented alternative
  illustrates a limitation of the test. No search for all equivalent
  patches is implied.
