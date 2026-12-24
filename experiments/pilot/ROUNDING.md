# Supplementary numerical intervention

Added after observing strict logit mismatches in the initial experiment.
No reselection of the original winners. The same 1024-column Triton kernel
has three arithmetic modes. The first evaluates the gate with sigmoid in
FP32, multiplies by the other input and rounds on output. The second also
rounds after SiLU. The third keeps that intermediate rounding and uses a
libdevice exponential with round-to-nearest division. Compare against the
stock two-step FP16 computation. First check all 63,488 finite binary16
gate inputs with multiplier one and another 15 random bounded multipliers
per input. This cannot prove equivalence on all operand pairs or platforms.

Use seven additional documents per run, ranks 96 through 109 (zero based)
among the original length-eligible documents, excluding the four earlier
folds. Check all three variants at the operator and module. Test the third
variant in one actual MLP and then in **all** MLPs in separate forward
graphs. Compare logits and timing with the incumbent and an A/A replicate.
Use Qwen at 128, 2048 and 8192 tokens, TinyLlama at 128 and 2048. Report
agreements, observed differences and paired intervals separately. This
supplement is exploratory and does not change the primary single-site study.
