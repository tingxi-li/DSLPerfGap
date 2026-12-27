# Multiplicity and caller comparisons in the next-token study

The [frozen description](WARPER.md) quotes an upper bound of 480
contrasts before expanding by scope, reference and tail. This covers
the four possible choices against the historical parents (three PRs plus
the set variant). The wording omitted the **additional direct comparison**
of set against sorted on the merge. It has a single denominator. We
correct the arithmetic below without changing any intervals, decisions,
settings, binaries, logs or original protocol digests.

* There are 120 settings, of which 12 have k=1 with no #78409 pair.
  Of 348 historical comparisons, all pass the recorded checks. Set
  against parent adds 120. These 468 each have two references. Set
  against the sorted merge adds another 120 single-reference contrasts.
* Including all three scopes and two tails gives
  (468 × 2 + 120) × 3 × 2 = 6,336 one-sided ratio statements. Their
  union bound using extrema of 18 independent confirmation groups
  with a common median is 6,336 / 2^18 = 0.02417. Including the same
  number of absolute-delta statements yields 0.04834. Even counting
  the twelve omitted pairs as tested would give 0.04944 for both.
  Multiple direction thresholds on identical intervals do not require
  new bounds on the underlying medians. No such simultaneous guarantee
  is attached to the primary ranks (2, 8) of nine per process.
* Dependence across models, thresholds and alternatives does not require
  assuming independence in a union bound. Dependence *within* a set of
  18 groups, differences between process medians, task stratification,
  drift or timing quantization can affect the per-statement assumption.
  This is a stringent sensitivity analysis conditional on those
  assumptions. The A/A stability filter is a diagnostic.

A post-hoc descriptive check holds model and execution path fixed while
varying k over all measured values. Count one model/path combination if
at least one k meets the all-groups faster criterion and another meets
the all-groups slower criterion for whole-forward time. Check that the
hashes of document IDs, unfiltered logits and cache tensors agree at
each document slot across k. The words kept can change across k. Within
a given k, the same threshold semantics and reference output are required.
The model/path counts can share models and requests. They are not
additional optimization changes or a distribution over product settings.
