# Gradient diagnosis

Follow-up after the Pythia training runs. The extracted LayerNorm passed
the isolated checks but showed a large gradient discrepancy in the model.
The primary result remains as measured. Use six new documents per run
(indices 60–71 of the Pythia list) for a diagnostic. No optimization step.

Compare the same scoring loss and gradients outside graph capture at
64, 320 and 2048 tokens, with native and substituted operators. Compute
a native repeat. To separate errors introduced by forward values from
errors in the backward formula, feed the exact output values of one
implementation downstream while routing gradients through the other.
As a sensitivity control, perturb native outputs by one representable
FP32 step toward positive infinity with an identity derivative. Record
the forward and backward discrepancy at each transformer layer. Include
separate eager attention runs and the normal SDPA backend. Inspect
the counterpart embedding change on the same requests. The aim is to
localize what is sensitive to the perturbation, without attributing any
behavior to current upstream software or changing acceptance thresholds.
