# Linking extracted changes to a model

Exploratory matched case studies chosen before any A100 pair runs. The
published H100 results and the inference embedding diagnostics were known.
Use the two FP32 Liger-Kernel changes in the sample for embedding (#135)
and LayerNorm (#169). Both offer their own autograd Function with a direct
PyTorch equivalent in [Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m).
This checkpoint's hidden width of 512 also matches a short LayerNorm workload.
Keep Pythia's trained weights and epsilon of 1e-5. The extracted synthetic
LayerNorm tasks use 1e-6. This is a model integration study, separate from
the six-workload tests. No claim about the original application's traffic.

At batch 1 and 64, 320 and 2048 tokens, use the first or second disjoint
group of 16 sufficiently long GovReport documents from the complement of
the inference length filter. Use ordinary next-token cross entropy and
compute gradients of all parameters, with dropout and KV cache disabled,
FP32, no TF32, no optimizer update. Compare the original and one replacement
at a time in the full forward and backward. Use the second native graph for
A/A. For LayerNorm change only the input to the MLP of decoder block 3
(zero based). For embedding change only the initial input lookup.

Record upstream activations and incoming gradients from the unmodified
model. Use the extracted source and target wrappers for a matched forward
and backward with real saved tensors. Additionally replay synthetic inputs
at the same operator shape, with fixed model parameters, randomized ID or
activation, and random upstream gradient. Use 21 repeat and 21 cache-scrub
blocks per request for each isolated pair, and 11 blocks for the full
model. Interleave within each block. Use the upstream checker on the
isolated results. Record loss error, relative L2 of logits, aggregate and
per-parameter gradient error. Require finite values, absolute loss error
at most 1e-4 and relative L2 at most 1e-4 on logits and on the joint
gradient. Report separately any violations of stricter elementwise checks.
Use the same 1% practical budget on latency with paired request intervals
and the A/A check as in inference. Estimate each ratio independently of the
external screening decision. A slow target that is already rejected on its
development workload is not a missed regression.
