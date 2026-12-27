# What can the public discussion tell us before a change lands?

A secondary review on December 25, 2026. Some threads were read earlier.
The gates, the early results and some later timings were known. This is a
descriptive search and sensitivity analysis. No changes, cases, versions,
thresholds or test orders are chosen using it. The 174 URL inventory and
the two separate main frames come from [ACCOUNTS.md](ACCOUNTS.md).
Chronology matters for the motivating example. A measurement in the
latest body might have been added after landing. Workloads may also be
measured and fixed on intermediate commits, or deliberately left as tradeoffs.

## Retrieved material

One GitHub merged discussion timeline per URL via the GitHub connector
(fetch_pr_comments, including inline comments and submitted reviews).
Of the 174 URLs, 171 returned entries. Keep the 2,658 distinct URLs.
Completeness beyond what was returned is unknown. Some content can be
missing, abbreviated, edited, external, in images or visible only to project
members. Keep a ledger of URLs, timestamps, roles, text lengths, search flags
and digests. Omit original text, login and user IDs. The submitting flag
matches the PR account. An account marked with a trailing [bot] is labelled
separately. Other includes collaborators, alternative accounts and
machine-generated messages. Do not infer human authorship or independence.

Compare with recorded merge time for 159 GitHub merges and with the time
of the landed Git commit for 15 direct PyTorch landings. The cutoff is
strict. Recompute all flags in UTC. A time in Git can differ from the
time an object became visible. Include 1,740 issue and inline records
created and last updated before this cutoff. Keep the 840 reviews with
submission times before the cutoff but no last edit time in a separate
group. Their current content cannot be established as pre-landing. Exclude
six records updated across the cutoff and 72 submitted at or after it.
Record review states as retrieved, never use them to infer a test passed.
Keep the separate 174 body snapshots from [EVIDENCE.md](EVIDENCE.md)
and [REVIEW_EVIDENCE.md](REVIEW_EVIDENCE.md). Verify each normalized body
digest and all overlapping entries of discussion.csv.

## Two searches

Both use deterministic screens and a single assisted reading of matches
after examining the data. See [timeline_source.py](timeline_source.py)
for the exact patterns. The rules are intentionally narrow and do not
measure either precision or recall of a detector. There is no independent
coding or inter-rater reliability estimate. [timeline_labels.csv](timeline_labels.csv)
gives the decisions on the screens. Treat hits as examples within the
retrieved text. Missing labels carry no implication about tests performed
or what anyone knew.

1. For discussion of losses use NEGATIVE on all snapshots and records
   eligible by creation or submission time above, including bots.
   It finds 49 bodies and 74 discussions. Examine context around matches.
   Record one or more flags and 1-based line landmarks. A template,
   positive result or label such as a CI job may trigger this search.
   Report a sensitivity excluding every PR this pattern touches, even if
   triggered by a bot, test name, unrelated comparator or an assurance.
2. For quantitative evidence search only dated issue and inline records
   with a known account and no bot suffix. Inspect those matching timing
   terms, the first search or numeric strings such as a decimal, percentage
   or speedup. Of 1,466 such records before keyword filtering, 259 pass
   the screen. Count positive evidence only if it describes a numerical
   forward performance comparison of this change or a version being
   considered against the earlier or replaced path. Include comparisons
   to main, an explicitly installed version with and without the patch,
   or to a named earlier implementation such as Triton for the CUDA
   reorder. Keep operator and model measurements distinct. A PR can
   support both. Require two numerical levels for pair. Allow a relative
   change without both levels for relative. Do not require a gain, a
   specific effect size, the final patch, or A100. Exclude quote-only
   repeats, accuracy figures, pass counts, distinct proposed alternatives
   and ungrounded baselines. Query, alternative, budget, single, unclear
   and other are outside the positive class. The non-positive tags are
   notes for examples only. A request answered in a reply may also be
   noted. Two contextual examples have a separate aside.
   Comments on visibly worse performance identified in this reading
   outside the NEGATIVE screen are separately recorded as additional.
   These are examples and there is no systematic search over numbers
   alone for adverse signs.

## Reading flags and limits

* **residual** means the retrieved body explicitly mentions a slower
  outcome of this change against an earlier path. Small or uncertain
  penalties count. **observed** concerns a reported loss in discussion,
  including a question about a plotted slowdown. It may be an early
  version, a single metric or a subsequently disputed observation.
  **revised** concerns a version or design alternative reportedly changed
  or avoided to address losses. **concern** covers a risk or request for
  checks. **clear** records an explicit assurance of no loss on a selected
  scope. These properties can coexist. Remaining categories cover
  unrelated text, performance of the previous code, comparisons with
  different references and uncertain cases.
* The field discussed keeps only dated observations. reported_slow joins
  those with undated reviews and snapshot residuals. caution adds concerns
  and changes to address losses. signal is the raw NEGATIVE selection.
  drop_both excludes the union of caution and signal. This is intentionally
  excessive. It cannot repair unknown coverage. Absence of a retrieved
  warning does not imply an undiscovered bug or a failed review.
* The pair, numeric and other_pair fields concern only the second search.
  One URL counts once for each property. A source change, model effect,
  CI result, published benchmark and A100 confirmation remain separate.
  The original development rule and confirmation workload are unchanged.
  Use review_panels.csv only for the separate restricted reported_pass row.
  Added textual evidence cannot turn a proxy into a developer test.

## Reproduction

Run the timeline verification stage for the offline joins. To audit from a
fresh public snapshot supply a folder to timeline_source --from-records
in a separate working copy. It writes a new timeline.csv. coding.json
and coding_more.json are maps from PR URLs to PR records with url and
body for the early and later sets respectively. timeline.json maps all
174 URLs to lists of dictionaries. Retain url and body and set created,
edited and state to created_at, updated_at and review, using empty strings
for missing values. Compute actor in the order unknown if missing,
submitting if the numerical account equals the submitting account,
marked_bot for the bot suffix and other otherwise. Check digests and
links before using the stored annotations. Raw digests are UTF-8 as
returned, normalized digests remove carriage returns. Reproduce the
searches from source text or verify the ledger offline. The latter does
not validate what the prose means.
