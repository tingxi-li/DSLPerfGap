# K2b. Parameter placement and model inference

This protocol tests one historical optimization [#107287](https://github.com/pytorch/pytorch/pull/107287)
on the fixed [K stack](ATEN.md). Freeze separately from the [structural
census](FLAT_CATALOG.md). Choose models from the first eight inspected
architectures on the basis of potential intervention strength and controls.
No results on performance informed the choices or the analysis rules.
This is an experiment under explicit deployment conditions. Ordinary model
loading is one of the controls. A result under parameter packing does not
establish that a particular application uses this layout.

## Intervention

Load [six pinned image classifiers](flat_resources.csv) strictly, using
the timm 1.0.20 checkpoint adapters when needed. Keep the original weights
and the result of the unpadded PyTorch parameters_to_vector and
vector_to_parameters round trip in the same process. Retain both storage
allocations throughout all interventions within each dtype. Verify values,
parameter order, offsets, byte addresses and element count. The first bad
offset is the cumulative size modulo four. Track the address of both scale
and bias. LayerNorm vectorizes over four elements, not four bytes.

The installed model continues to use its own architecture and other
operators. Replace the registered affine LayerNorm calls listed in
[the site manifest](flat_sites.csv) with the same old or new ATen binding
as in K, keeping the original epsilon, affine parameters and input dtype.
Make input contiguous as required by the binding on both sides. Explicitly
check the activation layout, address divisibility and real invocation order.
Require each selected site exactly once. Use the default framework operator
as a separate control. Record the CUDA graph node counts by function and a
digest of all other node types, symbols and geometries. These are launches,
without estimates of occupancy or memory traffic.

- **Native** keeps every original parameter.
- **Packed** uses every flat parameter.
- **Restored** keeps the packed addresses except at the exposed modules'
  affine parameters, which take their own original addresses.
- **Isolated** keeps every native address except those same exposed
  parameters, which take their own flat addresses.

The latter two are used in the four exposed networks. Swin-Base and
ConvNeXt-Base retain both native and packed as unexposed controls. Pair the
two histories at each layout. Only the packed and isolated layouts in the
exposed models should lose vectorization. Predict an additional moments
and an affine launch replacing one vectorized launch at each such site.
Compare the cost of the change in packed versus restored, and in isolated
versus native, holding other parameters' addresses fixed in each contrast.
Also estimate packed versus native. This last contrast by itself does not
separate the effects of placements elsewhere. Model capture can vary the
addresses of intermediate buffers, and unrelated operators may choose
different implementations. Report these limitations.

## Inputs and placements

[The data loader](flat_assets.py) selects 336 disjoint image indices from
the pilot's deterministic permutation of the 3,925 Imagenette validation
rows, positions 3,500 through 3,835 inclusive. These positions follow the
earlier image studies. Use 7 batches of 16 per process, the leading image
of each batch for batch 1 and the same rows in all networks and layouts.
Apply each pretrained model's own validation transform. The B=1 and B=16
series are nested, and layouts, model families and precisions are not
independent draws. Hash model files, image source, processed inputs,
local inputs and logits. Compare stock output under each layout with
the unmodified native model on the identical request.

Randomize the layout × precision × batch product in each of three
independent processes per architecture. FP32 is primary and FP16 a
sensitivity analysis. There are 80 settings. Each uses old everywhere,
a separately captured duplicate of old, new everywhere and stock everywhere.
In native and packed runs also change only the first invocation or the
first floor(N/2). In exposed packed runs also change only the exposed sites
or their complement. Materialize each substitution in the real network.
Time a full forward to 1,000 logits with inputs already on device, in eval
mode without gradients. Within each setting capture one CUDA graph per arm
and reuse the same input buffer for seven requests in shuffled order.
Time graph replay with 21 randomized paired blocks per request. Also time
11 paired blocks of synchronized host elapsed time for all-old, duplicate
old, all-new and stock, on native and packed FP32. The eager sensitivity
includes common Python substitution machinery. It excludes the mark
operation which assigns the chosen implementation to the call sites.

For local timing use the first occurrence of each distinct tuple of shape,
stride, input, scale and bias addresses modulo four elements and epsilon
on the first request by identity, with old everywhere. Keep original
strides including noncontiguous layouts. Preserve the conversion cost
inside the timed function. Keep the actual multiplicities. Use 31 paired
blocks of old, duplicate old and new. Distinguish single graph calls
following a 256 MiB scratch fill and 16 calls per graph with no fill.
Charge the whole local process-zero cost from activation verification
through both timers, excluding model construction and call tracing. State
these exclusions for cost comparisons.

## Checks and analysis

A smoke pass tests one request for every setting and every replacement with
no reported timing. Poison outputs before replay and verify every captured
arm against direct execution before and after each timer. Verify unchanged
inputs and parameters. Require finite logits and record equality, maximum
error, relative L2, a strict 1e-4 absolute and relative check, nominal 1e-3
(FP32) or 0.03 (FP16) absolute and relative checks and top-1 agreement.
For a contrast to count require both arms to pass against stock and old
on the same layout for every request in all processes. Report native
agreement and stricter checks separately. For local comparisons require
old and new to pass against stock and each other. Keep failures visible.
No claims about accuracy on labeled data.

Use process zero as screen and both subsequent processes for confirmation.
For a request take paired medians of ratios and microsecond differences over
blocks. For model estimates take their medians over the seven requests with
exact empirical percentile bootstrap intervals over request identities.
Require both process intervals past +1% or −1%, with median duplicate-old
ratios within 1% of one, to claim a direction. Keep inside-band, unresolved
and unstable results separate. For the paired layout contrasts subtract the
two per-request time differences in microseconds and use the same interval
rule relative to zero, retaining process-specific estimates. Report the
individual intervals as descriptive and conditional. The model settings
are a designed comparison, without a population significance claim.
Compare signed time differences to additive forecasts from single and
repeated local calls and to first-site extrapolation. Avoid dividing by
a near-zero observed difference.

The local alarm is a process-zero ratio over 1.20 and its confirmation
requires both later 95% block bootstrap lower limits above 1.20. Also show
the 2 µs absolute, stable A/A and simultaneous one-sided bounds as in K,
counting both local timers and both held processes in this panel. Run the
first-alarm query comparison at budgets 1, 2, 3 and 5, with uniform sampling
without replacement, earliest site, minimum, maximum, alternating extremes,
most frequent signature, total elements over its occurrences, and changed
guard first then total elements. Break ties by observed call order. Work
on distinct signatures at equal query budgets. Report locating the actual
slow signature separately from predicting a confirmed all-new model
slowdown. The latter uses FP32 native and packed settings with exact
directions, disclosing ambiguous cases. A local alarm in a model with a
small effect can be a correct local observation. These are correlated
deployments of one change. A policy that reads the dispatch predicate
requires source knowledge and does not constitute a general new technique.
