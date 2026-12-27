# Ranked selection inside a pretrained next-token filter

Question. Does the regression on the one-row sorted path of Paddle
#40941 reach a real consumer? Does removing a final sort still help
when the consumer's output must remain identical? This is a targeted
follow-up to the [framework study](FRAMEWORK_EXEC.md), fixed before
collecting outcomes. It does not change its PR inventory. The three
changes come from the same upstream project and share code history.
Count the models, contexts and parameter settings separately from PRs.

## Caller and inputs

Use the installed Transformers 4.55.4 TopKLogitsWarper. Pin its module
and class source. It uses only the kth score from a sorted TopK, masks
scores strictly below this threshold and keeps ties. Invoke that same
consumer body with a scoped replacement of its one topk call. Include
an unmodified PyTorch TopK arm, both historical sides of Paddle
#40941 and #45312, and #78409 for k above 1. Use the A100 standalone
forward bindings from the original study. Each change has a parent,
a duplicate parent using separate outputs, and the merged implementation.
Use contiguous FP32 logits and FP16 pretrained inference. The single-row
binding consumes the contiguous vector without moving data. This is
cross-framework substitution in a concrete consumer, not a claim that
the upstream model uses Paddle. The native arm reports the deployment
reference, in addition to comparing the historical code.

An extra arm asks the merged #40941 for a set and supplies its minimum
score as the threshold. At k=1 there is no reduction. This transformation
is specific to this consumer. The isolated call omits the reduction,
whose time is included in both the filter and the model result. The
unsorted call does not meet a general sorted selection contract.

Use five local public checkpoints with archived file hashes. Take
the first 512 observed tokens from 72 distinct LongBench documents
per tokenizer, using the same document IDs across all models. Use 24
each from gov_report, qasper and multi_news. Require enough tokens and
distinct prefix hashes for every tokenizer. Randomize per task, then
reserve a separate 18 documents for each of three processes and an
untimed commissioning process. Each process has nine two-document
groups, three per task. Batch 1 uses the first document of each group.
Batch 2 uses both. Smoke uses only the first group of its own fold.
Store IDs and digests, not documents or token sequences.

Prefill processes all 512 tokens, retaining the final logits. Decode
observes the first 511 tokens to build a real cache, then processes
the last token. Cache construction and data transfers are outside
the measured step. All models use both paths at batch one. On
TinyLlama and Qwen2.5-0.5B additionally decode two requests together.
K is 1, 2, 8, 16, 20, 32, 50, 64, 128 or 256. Use unscaled model scores
without other warpers. This measures the filtering endpoint, including
the full decoder in the last scope. It does not include sampling, token
transfer, queueing, multiple decode steps or server latency.

## Verification and time

Verify complete sorted score values against PyTorch and a full sort.
Accept different indices under ties only when distinct, in range and
consistent with every resulting value. Report changes of index set
and order separately. Require the model's unfiltered FP32 logits and
filtered scores to agree byte for byte with the reference. Check
inputs, sentinel regions and cached values. Compare on direct calls,
then before and after timed graph replays. Archive every failing
arm. Omit an entire setting from paired conclusions if any arm or
group fails. Record operators and launch geometry outside timing.
Require the model's graph minus its filter to have the same node
multiset across arms. Require the same for filter minus selection,
allowing the explicit minimum in the set arm. Graph-safe scalar
zero creation in the Transformers mask helper follows score_path_call.
Compare the captured outputs to eager references without this adapter.

Use fresh processes, random setting order within context and randomized
document order. Compare 15 paired blocks per document and scope, random
arm order per block. The operator alone and the filter receive the
actual logits of the same model and document, with a 256 MiB write
before the measured graph. For the full decoder use consecutive warm
graph submissions. This permits modeling the gap between an isolated
test and a warm deployment. Do not assume additivity. Retain original
event samples in microseconds. All conclusions concern fixed clocks
and one compiler toolchain. No counters are required.

## Decisions

Aggregate paired timing ratios and deltas first within each document
group, then across the nine groups. Report process 0 as a screen. Use
the two independent confirmation processes and both historical parent
denominators for release decisions. For each process use order ranks 2
and 8 of the nine group medians for an interval of at least 95% under
independent groups with a common median. Keep the least favorable
endpoints. For a more conservative check take the envelope of all 18
confirmation groups over both denominators. Under the same sign model,
at most 480 contrasts times three scopes, two references and two tails
give a union bound below 0.05 with extremes of 18. This sensitivity is
conditional on this corpus mix and setup. It does not account for
time dependence or selection of models. Never count repeated timing
blocks as distinct documents.

Call an isolated call or filter a loss if the lower bound exceeds 1.20,
or a gain if the upper bound is below 1/1.10. For these require both
parent duplicate medians within a factor of 1.05 or an absolute gap
under 2 microseconds. Report whether the model clears plus or minus
1%, and 2% and 5% alternatives. Require duplicate-parent median shifts
under 1% in both confirmations at model scope. A bounded effect needs
the entire interval strictly inside the margin. Unresolved and unstable
are separate. Cross-tabulate these outcomes for the original sorted
calls. Report the set arm versus both parents and separately versus
the merged sorted path, using the same stability check. Show coverage
of positions tied at the kth score, changes of index set and loss of
measurable speedup when the operation is only a small share of model
time. This study does not validate a learned dispatch rule.

## Reproduction

Regenerate the numeric token cache with experiments.merge.warper_assets
in the measurement environment. Validate assets and run
experiments.merge.warper with --model tiny, qwen, pythia, smol17 or
q25_3 and --run 0, 1 and 2. Use --smoke --out with another folder
for commissioning. Reconstruct offline with experiments.merge.warper_report.
