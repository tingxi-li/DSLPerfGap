# U2. An additional PR and full model for the workload-composition test

After the first Qwen3 process in [M2b](BACKEND.md), before either
confirmation, record the two held predictions. The complete first process
showed the largest short-input percentage loss at total length 65 among
64, 65 and 128. Choose 4096 as the longer endpoint, a material gain and a
length with enough unused contexts, and disclose this choice. Compare
only LMDeploy #3510, one-token decode in Qwen3-0.6B FP16. This is a
deliberately selected extension and is to be reported separately whether
or not the underlying two longer-run confirmations agree. A failed equality
check on the inactive path in another model does not involve this change.

Freeze [predictions](mix_decode_forecasts.csv) from process zero only.
The new minus old durations at 4,096 and 65 tokens are −485.38 and
+122.88 µs, respectively. Predict the first adverse zero crossing
between 6/8 and 7/8 short-history calls. Do not revise if later
measurements move those numbers. Take the first 96 [other VCSum
documents](mix_decode_inputs.csv) in the same stable ID order with
at least 4096 Qwen3 tokens and distinct first 63 tokens. Exclude all
15 M2b documents and prefix matches. Require unique document text and
tokens at both lengths. Each short input is the corresponding prefix of
a long input. The token and the actual model states at the last position
can therefore differ. Use disjoint sets across processes in round-robin
order.

Repeat the 14 sequence schedules per assignment and all four arms of
[U](MIX.md) without retuning. Independent schedule seeds, separate
cached states for each of eight input slots at both lengths. The layouts
of old and new are compatible here. Use the exact M2b decoder and page
paths at all 28 layers, including write and reduction at every layer.
Verify the split is 4 for both old captures and 64 for the new, including
all repeated launches. Verify the native reference, direct calculation
and captured outputs for each request, unchanged cache prefix, suffix
writes, finite values and direct equality of duplicate old. Use M2b's
0.005 relative L2 threshold against the native and parent logits.
Any mismatch invalidates the corresponding competition. Use the same
unit, array of four input groups per process, timing contracts, strict
comparison envelopes and mixed-order controls as in U. Do not infer
the direction of a 65/4096 service from a mixed microbenchmark, assume
equivalent historical results for other devices, or infer availability
of either attention branch in other models.
