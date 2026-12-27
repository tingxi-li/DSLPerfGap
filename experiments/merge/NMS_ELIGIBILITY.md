# Which comparison fails the stock checks?

This is a descriptive follow-up to [the detector experiment](NMS_MODELS.md)
after the preflight and process zero for Faster R-CNN, Faster R-CNN Mobile,
Mask R-CNN and RetinaNet. Some comparisons on Mask R-CNN failed to match
the intermediate retained indices despite identical final tensors. Some on
RetinaNet also differed at the output. Do not relax or rerun the original
analysis to recover any timings. Use the same masks for every budget.

For the five changes and all-site replacement, cross-check each PR-level
gate against the individual historical arms and the model's stock arm.
Use one request per (PR, detector, configuration, image). Require both
parent copies to agree with stock. Keep stock failure and disagreement on
the pass status of the two parent copies separate. Across the other
requests distinguish all four possibilities of parent and merged
implementation matching the reference. Do this twice, once on final
tensors and once using the predeclared full test. For the latter include
an input-level pass in every local replay, independently of the final
tensors. Count hidden exclusions where final tensors agree but stricter
checks fail. Also report whether stock inputs, intermediate retained sets
or local replays differ. These failure tags can overlap.

Only a match or mismatch to the common reference is available for each
model result. When both versions differ from stock, the observations do
not establish whether they agree with each other. A mismatch with a
contemporary implementation is not proof that a historical PR introduced
a defect. Different PRs may share arms and all configurations reuse the
same images. Keep the counts descriptive and distinguish request records,
unique image IDs and settings with at least one mismatch. This diagnostic
does not use timing outcomes, add independent samples or change the
decision rule.
