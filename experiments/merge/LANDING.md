# Later review samples · first public source tag after the change

Post-hoc provenance check on all 52 changes in I–M, including the
withdrawn and diagnostic changes. Their A100 screens and the later
Tile repair were already known. This exercise cannot add a regression or
change a performance estimate. The comparable [A–F history](SHIP.md)
has a separate cutoff and cohort. Do not aggregate the two nominal tag
coverage rates.

## Selection

Use the actual Git landing, including PyTorch first-parent landings.
Freeze public references before checking ancestry. Use the unambiguous
primary implementation path from the change's existing revision table
(new path, the translation unit for the named operator in llama.cpp).
Compare the Git object ID at that path at parent, landing and selected
snapshot. Record missing files and equal old/new blobs, if any. An
identical postimage says something about that one file only. Headers,
dependencies, wrappers, calling conventions and build flags can change.
Do not claim that any package, build, application or user saw an A100
performance change from this analysis.

* ONNX Runtime, PyTorch and LMDeploy use GitHub release records available
  at 2026-12-25 11:20 UTC. Use nondraft, non-prerelease releases with three
  numeric components and optional v. Require publication at or after
  landing time (the Git commit time), after resolving time zones. Sort
  by publication date and then tag. Follow annotated tags to commits.
  Inspect every qualifying candidate through the first containing the
  landing as an ancestor. Record both publication and target time.
  Flag any target dated after publication. Exclude these in a sensitivity
  view by marking the selected result uncertain, without reassignment.
  Check that the first tested landing is included in each history. Use
  full history around these observations. The local ORT checkout also
  has an unrelated shallow commit from 2025. Require that no shallow
  boundary be reachable from the study tip or any tested release tag.
* llama.cpp publishes continuous b-numbered prereleases. Use a separate
  proxy, the nearest b-numbered tag by first-parent distance starting at
  the landing, including distance zero and ending at I's fixed mainline
  tip. Break ties by tag name. Use all currently advertised b-numbered tags
  on that path. Retain the path digest, distances and tag membership.
  Look up the selected tag's release separately. Never count this as a
  stable release. No claim that the chronologically earliest GitHub build
  was found.
* For ONNX Runtime #11053 check whether the later #11187 repair is already
  an ancestor of each considered tag, and whether the post-repair file
  is unchanged. This is a targeted mechanism follow-up, not a search for
  every possible repair or an estimate of the frequency of reversions.

## Audit boundary

The offline analysis checks PR and path identities, selection, joined
outcomes, denominators and file equality given the stored Git observations.
Reacquiring release metadata, Git ancestry and blob IDs requires network
or complete local histories. Do not infer inclusion by comparing dates.
Repository tags and publication records can move.

## Recheck commands

From the repository root, `python -m experiments.merge.landing` uses the
four CSV files and frontier output on CPU. For an independent history
walk with the same frozen references run
`python -m experiments.merge.landing_source --clones /path/to/clones --recheck`.
Use local repositories named after the four projects (the last component of
the GitHub slug). The histories must cover the studied tips and release
targets. Add `--fetch` to permit fetching missing tag commits. Partial
clones may also need network access for missing trees.

To compare a fresh upstream snapshot with the retained evidence, collect
`git ls-remote --tags` output for each repository as `tags_NAME.txt`,
and save GitHub's public REST `/repos/OWNER/NAME/releases?per_page=100`
JSON array for each conventional release project as `release_NAME_1.json`.
For llama.cpp also collect the REST response for
`/repos/ggml-org/llama.cpp/releases/tags/TAG` for each selected build as
`release_llama_TAG.json` (including the missing-release response). Use
`--metadata /path/to/snapshot` instead of `--recheck`. The source tool
fails if a conventional repository would require pagination or if
evidence has drifted. Only `--write` replaces the four recorded tables.
