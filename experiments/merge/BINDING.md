# Verify the arguments at the timed call

During a post-hoc review of public evidence we found that the microbenchmark
driver in [SGLang #17305](https://github.com/sgl-project/sglang/pull/17305)
constructs a dictionary of lambdas using a loop variable. It times them
after the loop. The performance of nine released inputs, the reported
outcomes and the instrumented callback trace were already known. This
extension adds zero PRs and never changes the original input selections.

* Trace lines 114–151 of the normalized description, after checking a
  SHA-256 digest. Make the tensor and timer calls return only the actual
  input shape. Preserve the control flow, closure environments and callable
  order. Then bind the input by default argument in each of the three
  lambdas. Compare the trace with an independent minimal reconstruction.
  Warmups in this script visit every tensor and are distinct from timed
  use. The width is read before the outer loop advances. The input is read
  after the inner loop completes. A reported label alone does not identify
  the executed input. We cannot recover the script run at the time of merge.
* Use the 122 distinct PR bodies in A–F to bound the search. Examine
  unindented triple-backtick blocks with an empty, python, python3 or py
  language tag and a nonempty Python AST. Count pairs of for-loop targets
  and enclosed lambdas with at least one matching loaded name that is not
  a lambda parameter. Include nested pairs. This is a syntax filter after
  seeing the case. It has no coverage guarantee and does not establish a
  defect rate. Keep body digests (CR removed), scrape counts and aggregate
  public timing ranges. The function hash uses LF joins and no trailing LF.
* On A100 recreate the 3 × 9 sweep. Use independent normal BF16 inputs
  [2^10 … 2^18, 40, D], D in {32,64,128}, the same tensors and weights in
  both schedules. Check all four implementations against FP32 normalization
  rounded to BF16, tolerance .02 × (1 + absolute reference). Log error
  maxima, finite and exact results. Three pre-warm calls. Recreate the
  three displayed comparisons using the A100 Triton graph timer (20 ms
  default repetition target, .5/.2/.8 quantiles). Include a fourth
  historical control. Shuffle bound and late-bound schedule order and
  implementation order to reduce drift. Keep first, middle and last
  sequence sizes for smoke tests where indicated.
* As in the PR use the FlashInfer rank-3 operation, one-pass Triton and
  PyTorch RMSNorm. Use [the pin in the merged tree](https://github.com/sgl-project/sglang/blob/cc410a1088355ecfaa71d2b5134ddcfc73e2b8ac/python/pyproject.toml#L31-L32)
  for the [FlashInfer dispatcher](https://github.com/flashinfer-ai/flashinfer/blob/cc1a362ff936f4803835d0ca87d3cab3e726528f/csrc/norm.cu#L22-L80),
  extracted verbatim, compiled on the study stack with PDL off. Verify the
  AST of the one-pass kernel and launcher against the merged tree. The PR
  comparator is separate from sgl_kernel, used by RMSNorm before the PR.
  Use the released pre-change sgl_kernel extraction as the fourth control.
* Repeat in three processes. For each actual shape, also compare the old,
  duplicate old, new and FlashInfer paths in 31 paired blocks after scratch
  fill and after a repeated touch. Keep the same independent confirmation
  rule as COHORT.md. Distinguish coverage errors, latency distortions and
  a possible change to the sign of a speedup. Never infer an actual timing
  failure from a closure mismatch alone.
