# Discrepancy replay

The strict identity check on SGLang #25775 rejected three of the 40
512-expert configurations although the weights matched within tolerance.
Regenerate every 512-expert input from all three rounds and repeat the
untimed comparison. Require identical diagnostic values to classify a
discrepancy as reproduced. Count rows with a permutation, rows with changed
membership and individual discrepant choices. At affected ranks compare
original logits and softmax probabilities using both FP32 and FP64.
Rounding can affect tie-breaking, but two different expert IDs can cause
different execution. Do not recode the affected cases as passing.
