# Follow-up on the GroupNorm intervention

The 8192-element microbenchmark and the first ResNet-50 tests are already
known. Specializing two arguments preserved exact outputs in the large
microbenchmark. The original patch took longer in all four initial
single-site tests and one of the four all-site tests. This follow-up
checks the intervention and the role of site frequency. It does not
supply a further independent patch.

* Use the same pinned pretrained network and FP32 configuration. Take the
  next 320 distinct Imagenette images after the first study and its setup
  requests. Use two disjoint runs and ten batches of 16 per run, with
  subsets of the same batches for B=1,4. Retain 224 and 288. Test 256
  with the 224 preprocessing settings except for image size. This adds
  five batch and resolution combinations. Use Gaussian activations for
  selection and separate images for setup. Reverse run order in run 1.
* Collect the sequence of 53 shapes from one native forward. Take the
  first layer for each unique input shape, group count and epsilon.
  Check independent outputs, means and reciprocal standard deviations.
  Interleave 21 randomized capture-replay blocks per shape and preparation.
  Sum per-shape medians weighted by the number of occurrences. Compare
  predicted and observed changes in microseconds. The forecast omits
  interactions with surrounding operators, including caches. Use the
  measurement after touching 256 MiB as primary and immediate repetition
  as sensitivity. Freeze choices before observing full-graph times.
* In addition to all old, all new, stock and the existing shape guard,
  test the new version with two shape arguments specialized, the new
  version with BLOCK_SIZE capped at 8192, and an old/new lookup table
  that requires exact agreement and a 1.10x local speedup over the old
  version after cache preparation. No per-model tuning. Keep a separate
  one-site old, one-site new and one-site specialized comparison. Include
  independent A/A captures for both the one-site and all-site baselines.
* Use nine randomized full-graph blocks per request. The strict gate
  requires exact logits versus the appropriate old deployment, agreement
  at isolated sites (all three outputs) and finite relative L2 <= 0.002
  versus stock. Also report the relative L2 criterion on its own and the
  count of identical top-1 predictions. Retain all times, even for an
  ineligible candidate. Keep the 1% threshold and A/A interval check in
  GROUPNORM.md. Compare the all-new arm to each stated alternative, and
  all deployments to stock. Report warmup and setup separately. Do not
  claim a prospective time budget for this selected diagnosis.
