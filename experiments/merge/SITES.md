# Invocation and replacement scope

This is an external validity experiment, separate from all PR prevalence
samples. The selection is purposive. We have seen the old pilot and first-pass
screen on released workloads. Real model traces and the repeat estimates
below have not yet been measured. Never add a model, call site or input shape
to the PR denominator. Keep all A100 data, including null results.

## Trace study

* Liger #1112 GroupNorm on ImageNet ResNet-50 GN (224 and 288), BiT ResNet-v2
  (448), and Google DDPM CIFAR10 unconditional denoiser (one t=999 step, no
  image generation). Preserve activation and drop in the BiT GroupNormAct.
  Replicate a frozen size guard from the prior pilot, new for span <=8192
  and old otherwise. The ResNet-50 geometry was seen before. BiT and the U-Net
  are new. Do not infer any model accuracy guarantee from matching outputs.
* vLLM #20331 dynamic symmetric per-token INT8 on all MLP expansion and
  contraction inputs in ConvNeXt-B, Swin-B and Pythia-410M. Use a controlled
  W8A8 inference implementation with pretrained weights, per-channel symmetric
  weights, FP32 activation inputs, torch._int_mm, FP32 dequantization, and
  unchanged surrounding operations. Compare identical quantized pipelines.
  The unquantized model is included as an accuracy reference only. These are
  controlled substitutions, not a deployed vLLM engine or an accuracy study.
* FlashInfer #8935 LayerNorm uses the two committed dispatchers on BF16
  activations and FP32 affine parameters in the same two vision transformers
  or ConvNet. Limit replacement to last-axis LayerNorm. Exclude channel-first
  LayerNorm2d wrappers. Scope is all eligible sites.
* Trace each network in the all-old configuration. For every invocation, log
  the name, shape, dtype, stride, size proxy, operation parameters and call
  order. Group identical operator geometries, replay a real tensor from the
  first site of each signature for each request. Changing input content is
  not a change of signature. Independently time all-old, another identical
  all-old capture (A/A), the first invocation only, first quarter, first half,
  last site only and all eligible sites. Single-site and wider scopes have
  **identical unmodified sites** on the old path. This removes the difference
  between the old one-site baseline and old all-site baseline in the pilot.
* Three fresh processes per model and change. Use six disjoint requests
  or batches per setting and process. Some requests recur across models or
  settings. 31 randomized paired blocks per isolated signature, evicted and
  repeatedly touched, 11 per graph-level forward. Initial builds, collection
  and captures are outside steady-state time. Keep application-visible model
  outputs, compare with all-old and the stock model, retain exact matches,
  finite relative norms and top-1 where relevant. Count as a timing comparison
  only if old and new outputs are finite and equal elementwise within
  1e-4*(1+abs(old)) and top-1 matches at every request. Separately check exact
  pair equality. For isolated GN check all three tensors including statistics.
* Report the median paired effect by request, then the median over requests.
  Use request-cluster resampling within process to avoid treating replay blocks
  as independent inputs. For a material model change, require both held-out
  processes' intervals above +1% or below -1% and an A/A median below 1% in
  absolute value. Report smaller directional changes and instability explicitly.

## Low-cost call-site guidance

* Treat the screen process as a set of candidate short tests. Hold out the
  other two processes and their inputs for labels. A test is one distinct
  signature with the same repetitions for all rules. Omit cases with no
  choice (one distinct signature). No selection uses measured latency.
* Compare first occurrence, smallest work proxy, largest, alternating extremes,
  boundary (same ordering as COHORT.md), highest frequency, and largest
  aggregate work proxy (frequency times elements). Break ties by forward
  occurrence except for the original boundary rule. Use uniform draws over
  distinct signatures without replacement. Enumerate combinations for small
  grids. Budgets 1, 2, 3 and 5. Also report elapsed calibration costs. Keep
  per-model descriptive results. Aggregate equally by PR after averaging
  settings within model and models within PR.
* Predict the change in full forward latency as the sum of per-signature
  (new minus old) median time multiplied by actual call count, assuming zero
  contribution from unmeasured signatures. Primary input regime is evicted,
  repeat-touch is a sensitivity analysis. Compare absolute error in percentage
  points using the observed held-out all-old forward as common denominator,
  include a zero-change predictor, and report sign decisions for material
  shifts. This is a test of an additive approximation, not an oracle.
* Also report independent detection of a site with confirmed local slowdown
  >20% (paired 95% lower endpoint in both validation runs) and material
  full-forward harm separately. Results from one operator family must not be
  portrayed as an independently validated general testing technique.
