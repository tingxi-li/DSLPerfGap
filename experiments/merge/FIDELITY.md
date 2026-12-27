# Which side missed a model-output check?

After seeing several complete model panels, including a reference
mismatch at SmolLM2 length 2048 with two query tokens, audit every
full-forward comparison covered by BASELINES.md. This is an explanation
of exclusions and sensitivity to numerical gates. It adds no measurements
and never rescues a performance claim when the original local
criterion fails. Call the original criteria study-specific rather than
common tests of model quality. All measurements here are inference.

* Join the all-old control, duplicate all-old and each measured candidate
  by request in each of the three processes. Keep the exact original
  output indicator on each side, including reference errors that already
  occur under old. Check against valid, screen_valid and valid_all of
  model_baselines.csv. Count an affected setting once per original PR and
  source, including repeated settings on different input routes. Do not
  pool over settings to estimate a per-change risk.
* Keep the screen and each confirmation separate. Classify a failed
  timing comparison by the failing outputs (old and its duplicate,
  candidate, both). The original pair comparison uses old and candidate,
  and A/A has a separate old and duplicate comparison. A failed check
  against a reference need not imply that old and new disagree with one
  another. Timing stability of the duplicate is a separate check.
* Report equality by the corresponding elementwise test and exact value
  equality (no bit-level claim). In SITES.md the tolerance relative to
  the old pipeline is 1e-4 × (1+|old|), plus top-1 when applicable.
  In LM.md the main full output rule uses relative L2 at most .005
  against the old candidate. In ATTENTION.md it uses relative L2 at most
  .005 against the native SDPA reference plus the declared parent checks.
  Also inspect elementwise agreement at .001 × (1+|old|) for both LM
  and attention. For AIR.md compare the renormalized probabilities at
  .0001 × (1+|reference|), the original mass and sign checks, agreement
  with both parent and sorted reference, and matching input logits.
  AWQ.md uses exact old-pipeline matches, keeping the independently
  unpacked dense path separate. Lookup measures exact agreement with
  stock, so infer exact old/new equality only if both match stock.
* Retain maximum relative errors and separate units for logits, denoiser
  outputs and probability vectors. Report integer comparisons of maximum
  probability or maximum logit indices at actually checked prediction
  locations. For attention the top-1 comparison is to native SDPA.
  Do not derive a parent top-1 decision from it or impute unobserved
  top-1 decisions. For simulated INT8, dense versus quantized is a
  separate contrast. No task-level quality assumption.

The output sensitivity table uses the all-eligible arm only. First use
valid comparisons on both confirmation processes. Next require all three
processes. Independently add one condition to this latter gate, over
all requests: elementwise tolerance, exact equality, unchanged top-1
against old, or unchanged top-1 of both old and new against the separate
reference. A missing comparison stays missing. Keep the original ±1%
two-baseline time decisions, including any unstable A/A. A different
outcome under an extra condition does not change the main decisions.
