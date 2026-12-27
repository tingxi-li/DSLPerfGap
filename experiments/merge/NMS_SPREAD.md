# Moving the boxes in the public NMS generator

This exploratory follow-up was designed after run 0 of [NMS](NMS.md), including
the batched grid, while run 1 was under way. It is motivated by a gain
on the public generator in the first round and a more expensive result
in some separated settings of the synthetic grid. Those two panels do not
have identical box counts, class assignments, coordinates or score draws.
Here we join to the exact bytes of the local public replay. We cannot recover
the authors' random seeds. The two landed changes share a history. Neither
is a new independent sample. The existing panel, its confirmations,
the [star control](NMS_RANK.md) and the model study are unchanged.

## Five reported settings and one intervention

Use **every public row with 5,000 < N ≤ 25,000**. This is precisely the
interval where the two historical #8925 branches actually differ. It
gives four batched rows at 10k and 20k with 10 or 80 classes. Apply the
same size restriction to the ordinary #8766 rows, retaining 10k. This
extension addresses those five settings only. The full public replication
has no such restriction.

* For each of three new processes regenerate the original FP32 boxes,
  scores and class labels of the corresponding public replay. Require
  identical hashes, order and CPU oracle at the anchor. Preserve
  the original input row order, threshold 0.7, dtype, device and timing
  API. No changes to the PR wrappers or CUDA kernels.
* Put the first N boxes in g grid cells, assigning row i, zero-based, to
  cell i modulo g. The cells have origins (16 x,16 y) in row-major order
  in a grid ceil(sqrt(g)) cells wide. Add the origin to both corners
  in FP32. Use g = 1, 16, 256, 1,024, 4,096 and N. One cell leaves the
  original coordinates unchanged. Different cells cannot intersect since
  each original coordinate lies in [0,11). At g = N all boxes must survive.
  Preserve scores, labels and threshold for all g. Translation is exact
  geometrically, but rounding the FP32 additions can slightly perturb
  width, height and IoU. Record maximum coordinate and side-length
  perturbations relative to exact translation, check positive area, and
  gate on actual index order. The class-offset method also uses the largest
  coordinate, so its floating-point offsets may change. Do not attribute
  all changes to the count retained.
* The public generator can have ties. Recompute every case once more
  with scores replaced by unique multiples of 1/32768 preserving the
  stable descending permutation. This second series controls the
  dependence on score ties while changing score values as well. It never
  substitutes for a failed public case. Use the same expected sequence for
  both. Verify CPU greedy NMS per class and cell in stable order. Check
  the entire sequence against installed Torchvision and each historical
  implementation. Log different sets separately from order mismatches.
  Preflight g = 1, 256 and N on a fourth draw with no formal timings.

## Measurements

Every full experiment consists of 5 × 6 × 2 calls to the paired runner
per process. Randomize all 60 cases, then arm order within each of
31 measured blocks after three warmups. Include parent, duplicate parent
and landed, the **actual** PR endpoints only. Use synchronized wall
time per call. Trace native branch and class sizes and check exact indices
before and after. Record peak allocation separately. Keep all data,
including undefined comparisons, in their intended cells.

Apply the ordinary NMS validity, duplicate drift, initial screen and
two confirmation rules. Recompute the conservative ratio sensitivity
jointly over both series and all five settings (6 levels × 2 series ×
5 settings × 2 confirmation processes × 2 denominators × 2 tails).
Compare each g>1 with its own g=1. A reversal requires a confirmed gain
(≤1/1.10 new/old) and a confirmed loss (>1.20), in opposite endpoints
of this pair. Do not infer a reversal when either endpoint is ineligible,
unstable or undecided. Report the extra >2 µs criterion for losses.
Also report agreement of the reproduced g=1 label with the original
paired replay, which interleaved additional diagnostic arms for #8925.

Expect a reversal at 10k ordinary and 20k with 10 classes in at least
the strictly ordered control. Report all null and negative observations.
This is a constructed family with a known endpoint, neither a distribution
of real detector inputs nor a way to optimize detector parameters.
