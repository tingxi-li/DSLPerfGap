# Three controls from one NMS history

Open the two figures and run one independent reader. These are follow-ups
within Torchvision. Do not add the changes to the primary PR denominator.
In the project, full audit archive or extracted NMS archive, run

~~~bash
python3 -I -S experiments/merge/check_nms.py
~~~

No external packages, CUDA, network or weights are needed. Run on Python
3.12, with assertions enabled. The [reader](check_nms.py) takes 44 raw logs
and checks the calculated values against four exported tables.

- [#8766](https://github.com/pytorch/vision/pull/8766).
  [Host boundary](../../work/nms-boundary.pdf). Derive each of three fixed
  allocation thresholds from the bytes required by adjacent mask sizes.
  Check the native processes separately. Reconstruct all 108 estimates
  (four settings, nine inputs, three contrasts). Start with 23 matched
  blocks, validate both controls, then average the two confirmation medians.
  Check both ordinary and 864-tail envelopes against
  [the exported results](results/tables/nms_heap_effects.csv).
  The old times include the return to host. The copy diagnostic is measured
  separately. The intervention identifies a host-side dependency on this
  system. It does not imply a universal size limit.
- [#1704](https://github.com/pytorch/vision/pull/1704).
  [Paired image figure](../../work/nms-study.pdf). Read the full 36-image
  comparison in RetinaNet and FCOS, keeping the score threshold at 0.001
  while varying the per-level proposal cap. Recompute and match
  [each observation](results/tables/nms_model_requests.csv) and
  [the endpoints](results/tables/nms_model_effects.csv). Each thin line
  represents one matched confirmation image. The thick line joins the
  averages of the two 12-image confirmation medians. This compares savings
  at both settings, each against its own parent.
- [#8925](https://github.com/pytorch/vision/pull/8925).
  Use the original seven-detector logs and a new image sample in Faster
  R-CNN to select every recorded input in the path-change interval
  (5,000, 25,000]. Match input and output digests to an independent replay
  and check the [counts](results/tables/nms_offset_counts.csv).
  For each set difference, the CUDA before/after decisions were logged for
  a two-box reduction. Verify the two stored boxes and their offsets.
  Recompute intersection over union on the represented coordinates, first
  as exact fractions and then with a separate scalar arithmetic check.

## A tie in the comparison

There are 44 changed sets among the 343 calls with unmodified coordinates,
scores and groups. All 44 have a witness crossing the cutoff even with
exact arithmetic on the saved coordinates. Only 7 show a different final
output. These are invocations, with image reuse across configurations.

There are 54 more changes in 684 synthetic comparisons. For 52, the
represented coordinates alone straddle the threshold. The other two are
the same two boxes from image 236426 under two score assignments. After
translation, the exact ratio is about 0.699999990485. Rounding after each
arithmetic step gives 0.699999988079, equal to the binary32 threshold.
Suppression requires strict inequality. The reader's arithmetic model
agrees with the actual CUDA decisions on all 98 pairs. This agreement on
stored inputs does not identify the compiled instruction sequence.

These checks cannot re-execute a historical kernel, recover raw images,
verify accuracy against ground truth, or validate the provenance of a GPU
run on their own. The full audit includes source identities, all selection
rules, the original numerical rejections and additional controls. No
comparison is reinstated because the final outputs happen to match.
