# The cost of adopting GroupNorm from a stock model

This is an exploratory reanalysis after seeing SITES.md, including speed
relative to a common all-old baseline. The practical question is what a user
who starts with the pretrained network would see. Do not infer this by
dividing tabulated aggregate estimates. Recompute ratios and time differences
inside each timed block of the same request.

Keep the eight #1112 settings including BiT and one U-Net denoising step.
Compare the four full-forward policies (old, new, guarded, specialized)
against the unmodified stock implementation, plus the last two versus the
unmodified PR target at every site. Keep old-to-new and old-to-stock ratios
for an internal check and report all eight comparisons per setting. Keep
the existing ±1% endpoint and two held-out folds of six requests, including
conditional cluster intervals, plus leave-one-request-out and all-request
sensitivity. The original old/old control is still available. There are no
duplicate stock captures, so the stock comparison cannot check for drift
between stock captures as in BASELINES.md. The same applies to using all-new
as denominator. No tuning against this comparison or new measurements.

Require the model output checks in *all* three original processes for the
old duplicate, stock, old and both compared policies, against both old and
stock. Use the original elementwise tolerance and top-1 check where logits
exist. Keep exact equality with all-old separate. For the two comparisons
of modified against unmodified PR targets also require both participants
to have zero maximum absolute difference from old. Exclude a run if the two held-out old/old
controls do not meet the original ±1% stability requirement. These stricter
rules are descriptive of this additional comparison alone. Do not treat
adherence to a numeric tolerance as an accuracy result. Do not extend
the stock comparison to INT8 pipelines with different numerical contracts.
