# Localize the observed gradient sensitivity

Supplementary check on the same twelve Pythia documents used in the
gradient diagnosis. The gradient difference grows sharply across the last
two attention layers. A CPU inspection of one short setup example showed
very large dot products in those layers. This test is conditioned on that
observation. It does not use a new validation sample.

* Extract contiguous Q, K, V and the incoming attention gradient from the
  actual native SDPA computation at blocks 4 and 5. Hold all four fixed.
  Use 64, 320 and 2048 positions, an exact causal mask and zero dropout.
  Record the backend from autograd. Compare the native result, memory
  efficient SDPA with an explicit additive mask, the same call with the
  row maximum subtracted in the mask, and PyTorch math SDPA. Compute a
  separate explicit FP64 reference for forward, dQ, dK and dV. A shift
  constant per valid row preserves exact softmax and its derivatives.
  The dense bias is an intervention, not proposed as an efficient repair.
* With a constant score of 131072 from exactly representable Q and K,
  inspect the gradient of a single scalar attention output w.r.t. V.
  All 64 source positions have probability 1/64. Compare the sum of these
  derivatives to one before and after centering. Record the normalizer
  returned by the efficient backend as an additional diagnostic.
  Do not infer a precise failure inside the library from timing alone.
