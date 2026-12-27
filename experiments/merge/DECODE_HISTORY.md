# D4. Does a later fix cover the same cases?

A longitudinal follow-up after observing the first two processes in
[D2](REVIEW_FIX.md) and the [D3](SPLIT_GRID.md) preflight. Keep D,
D2 and D3 estimates. Do not add a change, a new prediction site or a
version comparison of a compiler. SGLang [#56818](https://github.com/sgl-project/sglang/pull/56818)
reports fixing a performance issue after [#47410](https://github.com/sgl-project/sglang/pull/47410).
The issue concerns a loop with a single iteration, unlike the residual
positive-stride effects anticipated in D3. Test both hypotheses. Retain
negative replications and unavailable numerical modes.

## Source identity

Trace every intervening first-parent edit of decode_attention.py from
the parent of #47410 through v1.0.1, including
[#52726](https://github.com/sgl-project/sglang/pull/52726) and
[#54696](https://github.com/sgl-project/sglang/pull/54696). Replay the
five distinct versions. Check the parent side of every edit against the
preceding file. Verify that v1.0.0 equals the starting file and v1.0.1
equals the corrected file. Verify that the third postimage is the same as
both da2ffad9 from the report and the parent of the final fix. Check their
score helper and scheduler files. These tests concern a grouped decode
operator on fixed inputs in a common shell. Never infer the performance
or dispatch selection of an entire release. In particular the load
orientation change selects SM90/100/103, excluding SM80.

## Two panels

1. Use every [D2](REVIEW_FIX.md) setting and its original data. Compare
   both historical endpoints with D2 by output and partial-result digests.
   Skip the benchmark's eight-layer rotation on this panel. Time 16
   graph-linked copies of the same call as in D2. Measure stage one alone
   and the full call on the same captures. Identify how many D2 losses
   reconfirm and remain at the snapshot matching v1.0.1. Also compare
   v1.0.1 directly with its parent implementation and the #47410 postimage.
2. Reconstruct the operator workload in
   [issue #56817](https://github.com/sgl-project/sglang/issues/56817),
   [source of the public microbenchmark](https://gist.github.com/jwojciechows/993b726afc9cf0df3c053d6f5a6c4a3a/ed6110327f5cfc54e3fc4932d9f0bb5088e56cee).
   Reviewed as source only, no invocation of the external script. The
   reference command uses per-rank H=8, K=1, D=256, one query and 9,000
   KV tokens. Batch sizes 1, 4, 16, 64, 256. Page size one, slot zero
   reserved, contiguous int64 indices. Seed a CPU torch.Generator at zero.
   Draw one normal FP32 query tensor and eight separate pairs of full
   K and V pools in sequence. Cast to BF16, then cast cache entries to
   E4M3FN when requested. Standard scales and normal-mode scheduler with
   split cap eight. Driver launch dependent execution is off on SM80.
   The public issue specifies eight stage-one results on GB200, all five
   FP8 rows and three BF16 rows. Use BF16 at the other batches as extra
   controls. Add the positive-stride budget of 128 with 36 requested
   splits for batches 4, 16 and 64 in both cache dtypes. Use the same
   inputs for those comparisons. These last six rows check the PR's
   reported negative control. They do not enter the issue denominator.

Probe FP8 on the original device. If support fails in any of the source
versions, record the version-specific error and leave that mode empty in
every comparison. Do not emulate another GPU, convert a timing to another
dtype, or select a different compiler. Report any additional exclusions.
The upstream report concerns a different device, setup and sampling
scheme. Its numbers in decode_history_public.csv are attributed
observations, never local measurements. No throughput on the associated
LLM or inference server is measured.

## Measurements

Use seven captures including two duplicate endpoints, one for the starting
state and one for the final file. All five versions must share the same
arguments, pointers, input tensors, intermediates and resident cache pools
for a given case. Check data and metadata, actual launch and static
compiler attributes. Require numerical agreement with the D2 FP32
reference and starting version on every cache pair, replay and before
timing. Record exact matching of the output and active partials separately.
Check each capture before and after timing and each last timed output.
Report over all 31 D2 and 16 study/public settings, counting numerical
failures and unsupported settings separately.

One untimed preflight and three fresh timing processes with different
orders. As in D2, randomly interleave versions and both timer regimes
within each of 31 blocks. Sweep 256 MiB, warm up once, then measure
one event-delimited graph. In panel two this contains eight independent
layer calls on different K/V pools and uses their mean per layer,
following the public workload. All checks, preparation, and graph
creation occur outside the interval. This matches the operation and
working set, with our own pairing, intervals and order controls.
Include all source milestones to avoid attributing a cumulative change to
the later fix alone.

Report session medians and require the two confirmation intervals to
agree as in D2. Use >1.20 for loss, <1/1.10 for gain, also the 2 µs
absolute floor and the 1.05 near-parity factor. Include both endpoint
copies and retain unstable results, excluding cases with a duplicate
median ratio outside the 1.05 band and absolute drift exceeding 0.5 µs
in the same confirmation session. Compare a correction with its immediate
parent as well as the starting file to distinguish the effect of a
commit from recovery. Include TTIR loop counts and binary digests as
static evidence only. Do not infer latency from assembly or generalize
to unsupported FP8 on this device.
