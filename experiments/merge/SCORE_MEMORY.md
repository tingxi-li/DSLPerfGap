# K3c amendment before formal timing

The first [FP32 preflight](attempts/score_memory) ran out of device
memory while capturing independent Qwen3 graphs for 128 new tokens at
9,217 keys on the 40 GB card. No timed observations came from that
attempt. Retain the original code in [provenance](provenance/score_memory).
The grid, eligibility, estimator, inputs, order and number of arms stand.

For Qwen3 FP32 with a prefix of at least 8,000 tokens (five settings)
preallocate one output per K/V tensor per layer and pass it as the out
argument to the ordinary two concatenations on dimension −2. Each full
graph overwrites every entry. No other graph reads these destinations.
Replays are serial on one stream with the original random permutation.
Every graph has its own private memory pool, independent first-layer
scores and separate logits. Live inputs, including the prefix, remain
disjoint from append destinations. No global graph pool is shared.

For every affected full arm at the first request, capture the original
graph independently and compare every appended K and V tensor and every
last logit after poisoning the new destinations and replaying. Also check
the shapes, strides and signatures of the kernel launches, including
the dispatch histogram and digest of other commands. Release the original
graph. Retain the direct unchanged references before and after timing on
every request. Abort on any discrepancy. Require new preflight on all
four FP32 series. No replacement or relaxation of failed logit checks.

Allocation of K/V outputs differs across precision for these five
settings. Mark them in the matched tables. Do not interpret a timing
difference between these precisions as the effect of arithmetic alone.
The baseline and intervention in each contrast always use the same
placement. The feature does not alter the primary K3b runs.

## Preflight amendment for the prefix operation

The first attempt with explicit destinations stopped before timing.
The assertion about the number of concatenations counted the initial
bindings of the prefix as well. In the pinned Transformers version,
DynamicCache.from_legacy_cache uses DynamicLayer.update once for each
incoming K/V pair, then the model uses it again to append the suffix.
The first call only binds the incoming data. It must retain the native
operation. The earlier code and the second preflight are retained under
[provenance](provenance/score_bind) and [attempts](attempts/score_bind).

Check one original prefix binding and one append per layer on both calls
to warm up and on the captured call. Require identical prefix object
identity and the checks above on all appends and replays. The auxiliary
[CPU check](score_memory_cpu.py) exercises all fifteen labels with the
real cache class, three layers and a mocked capture. It checks the
binding and update paths only. Repeat the full GPU preflight on all
four FP32 series before timing.

## Preflight amendment for temporary reference graphs

The third preflight reached the paired captures and ran out of memory
on Qwen3 FP32 with 128 queries at 9,217 keys. PyTorch reported 28.21 GiB
allocated and 10.67 GiB reserved but unallocated. No timing rows resulted.
See [code](provenance/score_release) and [attempt](attempts/score_release).
For these five settings only, synchronize, collect garbage and release
unused cached blocks **outside** the replay interval before building
each pristine validation graph and after it has executed. Retire that
temporary graph as soon as its replay completes. Keep all its output
tensors live through the comparison, check every element, then drop the
temporary references. Print memory availability before each capture.
No allocator configuration, input, schedule, sampling or gate change.
