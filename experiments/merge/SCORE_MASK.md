# K3b. Capture-safe scalar construction

Before any K3b latency trials, each of the four first untimed processes
failed during graph capture. In [Transformers 4.55.4 eager_mask](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/masking_utils.py#L458-L505)
the CUDA scalar built from a Python float triggered a disallowed copy.
Keep the failed attempts under attempts/score_mask and the two original
files under provenance/score_mask.

In the context of each instrumented forward, restrict a proxy to the
masking_utils module. Make exactly the 0.0 scalar with a zero-dimensional
device fill at the requested dtype. Keep mask generation and the selection
inside all eager graphs. Apply the same context to the SDPA arms. The
unpatched comparisons still call original eager and SDPA. Require exact
logit agreement of each instrumented stock path with its unpatched
counterpart and exact replay agreement for each label on each request.
Do not reuse any failed attempt. The frozen inputs, timings, interventions,
negative control and acceptance criteria are unchanged.
