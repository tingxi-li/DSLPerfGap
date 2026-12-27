# K2c. Does parameter exposure survive beyond the first models?

Use [the locked class selection](FAMILY_SELECTION.md), [21 pinned sets
of weights](family_weights.csv), [the observed offsets](family_sites.csv)
and the historical ATen change in [K](ATEN.md). In a CPU feasibility
pass with synthetic images each of 697 registered modules was invoked once,
with exposed affine parameters at 138 calls in the packed layout. Freeze
this GPU protocol before K timers and any K2 GPU trials. The replication
addresses selection of deployed architectures, conditional on this one
optimization. It reuses the process-specific image sets, precisions
restricted to FP32 and reference tolerances from [K2b](FLAT.md).
Use timm's pretrained input transform and checkpoint filters. For GCViT
use the official weights linked in the [pinned registry](https://github.com/huggingface/pytorch-image-models/blob/v1.0.20/timm/models/gcvit.py),
with file hashes and weights-only CPU loading. Use safetensors for the
remaining 19 models. Do not archive checkpoint bytes or input pixels.

## Intervention within one timing block

Declare all three distinct labels old, duplicate old and new in each of
native and packed layouts. Add a seventh arm for the packed network,
using the historical old implementation wherever scale or bias would
violate the new four-element address guard, and the new implementation at
every other eligible site. This static mixed assignment is known before
capture. It never forces an unaligned vector load. It is a counterfactual
under the original layout. The timer excludes the Python decision and
does not estimate the deployment cost of changing a library.

Keep both allocations live in one process. Change storage by rebinding
the same parameter objects. Verify against the actual PyTorch vector
utilities. Capture seven separate full graphs (input already on device to
1,000 logits), then interleave all seven in every randomized block with
one common, refreshed input address. Use 21 blocks per request, 7 requests
per batch size, B=1 and 16, in three processes per model. Check all seven
replays against direct calls before and after the timer, record the module
sequence, strides and pre/post-contiguity alignment, and compare coalesced
and two-kernel dispatch counts. Check the original affine weights without
extra copies during execution. Log the digest of the remaining graph node
types, launch dimensions and symbols as a control. A changed digest may
reflect a library choice, and an equal digest cannot prove identical data
movement. No hardware counter dependence. A GPU preflight in a different
process exercises every setting once without timing.

Numerical acceptance requires agreement with the original stock model and
the old implementation in the same layout. For cross-layout contrasts
require agreement with unmodified native inference as well. Check every
request in all three processes with absolute and relative tolerances of
0.001 each. Report exact and 0.0001 checks, output fingerprints, maximum
error and top-class agreement separately. Record all numerical exclusions,
capture faults or unsupported models. Baseline changes under packing can
arise elsewhere in the network.

## Endpoints

Keep r0 as screen and r1, r2 for confirmation. Compare new with old and
duplicate old with old on each layout. Also report packed mixed versus
old, packed mixed versus new and the direct effect of packing on each
historical implementation. Take within-request paired medians, then the
median across the seven requests. Use exact empirical percentile limits
over requests as in K2b. Report paired differences in microseconds and
paired ratios, process-specific estimates, and the mean of the two later
process medians. Require both later intervals above 1.01 or below 0.99
with the duplicate-old median ratio within 1% at the relevant layouts.
For the mixed versus new contrast use the packed duplicate-old check.
Show inside, unstable, unresolved and ineligible separately. Also show
2% and 5% thresholds and a more restrictive check requiring every one
of the fourteen held request medians to clear the threshold.

Primary mechanism contrast for every block is the new-minus-old time in
the packed layout less the same difference in the native layout, with
the same estimator and interval relative to zero. Compare the analogous
duplicate-old contrast and the contrast after the mixed assignment in
the packed arm. Expect a positive excess cost most clearly when many
calls lose vectorization. Report every selected pair and both batch sizes,
including null and reversed effects. A one-block median in signed units
need not equal the difference of marginal medians. Compare the ten paired
classes but avoid a population or independence interpretation. These
intervals are descriptive at the specified workloads and clocks. No
parameter-count control can equate a different architecture's latency.
