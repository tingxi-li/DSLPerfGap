# M2c. Why did a negative control produce different logits?

The [original failure](BACKEND_RECORD.md), [second numerical
preflight](BACKEND_TUNER.md), source and GPU launch records informed
this design. A control for confounding at fixed compiler versions.
There is **no change** to pagedattention.py between the two parents of
the comparison #3465. This experiment is outside the optimization sample
and cannot establish a regression due to the PR. The historical autotuner
searches over thread counts, not scientific evidence of the frequency of
a particular configuration. Do not change the PR admission, validity
thresholds or any labels in the primary experiment.

Cross both source modules with each of the three historical thread-block
configurations of the unchanged decoder. Preserve the Triton functions.
Supply a single existing configuration at a time with 4, 8 or 16 warps
and two stages. Verify historical source identity and graph launch records.
Keep the same active attention prefix and H, K, D of each model.
All three one-token decode settings in M2b for the unmodified path,
64, 1024 and 4096 total tokens, on Qwen2.5-0.5B and Qwen3-0.6B. Use
exactly the same 15 documents, five per process. No new deployment count.
Each invocation includes the historical paged-cache write, grouped split
and reduction. Time the first actual layer separately from all layers.

1. The two modules and a second old capture at **matched** configuration
   should be bit-identical, even if old and new with different block
   sizes would differ. For every input retain direct results against
   native attention and logits, and old at both that configuration and
   four warps. Check prefix integrity, suffix finite values and request
   fingerprints. Replay after poisoning, repeat after timing and check
   outputs from the final timed call too. A nonmatching arm cannot support
   timing inferences at that setting. Keep any failures.
2. On different configurations compare outputs, including a separate
   direct trace of the input and output of every attention layer. Report
   both changes in these results and final logits, the first affected
   layer and whether that layer received equal Q, K and V. Compare
   within-source 4 to 8 first, then 4 to 16. Preserve differences
   below the pre-existing 0.005 relative logit tolerance. Exact differences
   are not synonymous with a change of top prediction. Test whether the
   second preflight's two observed fingerprints at Qwen2.5 length 64,
   request 1, can be reproduced by changing the warp count alone. The
   initial failure with no saved logits cannot be reconstructed exactly.
3. As in M2b use paired CUDA graph events, 31 local and 15 full-model
   blocks per request. Randomize all nine arms, within-process requests
   and settings. Use all three processes for exactness and preserve the
   first as screening for timing. For the time comparisons report the
   envelope over the two later runs under available duplicated controls.
   Use within-request medians then request medians with the five-request
   percentile intervals. Require same-configuration duplicate stability
   at both endpoints and all relevant requests valid at every process.
   For local timing retain 20% loss or 1.10× speedup, for whole-model ±1%.
   Time the realistic 4-vs-8 mismatch and its reverse, the same pair
   in a single source, and matched configurations in both source packages.
   Numerical preflight is untimed. No extra correctness reclassification
   from the earlier confirmations or preflight rows.
