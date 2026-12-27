# Adapter and logging changes before measurement

The original manifests remain intact. The offline audit resolves archived
files in provenance by SHA-256. Inputs, old and new code and cutoffs stay
fixed. Smoke replays are disposable functionality checks. They are never
folded into the three production rounds.

* In the #13321 MoE validation, comparing the old buffer with itself triggered
  the upstream shared-storage guard. Compare it with the separate A/A output
  instead. No changes to either implementation.
* The stock Swin forward expects its LayerNorm affine parameters in BF16
  when the entire model runs in BF16. Preserve those values and prepare
  identical FP32 copies outside timing for the two FlashInfer implementations
  in the two vision models. A stock comparison remains separate from the
  performance contrast.
* The logical reduction's trailing extent originally used the reserved log
  key inner (number of calls per event). This overwrote the extent in the
  smoke timing row. Log inner_width for that workload dimension. The event
  still contains one invocation.
* Group INT8 checks for #56478 and #55330 had discrepancies at the integer
  truncation boundary when using scalar division by 127 in the PyTorch
  formula. Use a tensor divisor for FP32 division, which is what the
  unchanged CUDA implementations request. Use the same division for the
  scale output of the two dynamic INT8 comparisons. Preserve initial_native
  and redo the entire preflight under check_native. oracle_check independently
  computes both divisions with double arithmetic rounded to FP32 at each
  step, and compares scalar division, explicit reciprocal multiplication,
  and the corrected reference. The integer output criterion remains exact.
