# Decomposing the measured change at a fixed request

This analysis follows CACHE.md. It was specified after seeing pilot
results, pass zero and some pass-one results. It adds no measurements,
and does not replace the primary timing summaries or identification rules.
Its purpose is to quantify each available contrast and check interactions.
The paired block contains all arms for the same query and logical history.

Let O denote the original algorithm, K and V changing just the corresponding
cache layout with this algorithm, B changing both layouts while retaining the
algorithm, H the new algorithm with new K but old V, and N the complete new
path. A duplicate all-old graph supplies the control. There are no measured
arms for the new algorithm with the old K layout.

* Estimate the effect of new V with the original algorithm and old K as
  V−O, with original algorithm and new K as B−K, and with new algorithm
  and new K as N−H. The last difference is also the effect removed by
  reverting V from the merged configuration. The read-only contrast
  excludes writes. In the model, writing to that layout and reading it
  are both part of the intervention.
* Estimate the effect of the algorithm conditional on new K as H−K with
  old V and N−B with new V. Report the paired interactions (B−K)−(V−O)
  and (N−H)−(B−K). A large difference undermines any claim about a
  layout penalty independent of the rest of the kernel.
* For every paired block, N−O = (K−O) + (H−K) + (N−H). Also traverse
  O → V → B → N and O → K → B → N. Report both the median paired
  differences (which need not add) and a mean decomposition in µs that
  must add exactly. Keep the direction of **new minus old**. The fraction
  (N−H)/(N−O) uses the means at full-forward level and is defined only for
  positive mean penalties in numerically valid settings with stable A/A.
  Leave estimates outside [0,1] untouched. This is a conditional effect.
* Three sites per layer study (first, middle, last). Report read-only and
  update-plus-read separately. The measured sites are not all layers.
  Compare their per-layer median N−H times the number of layers to the
  directly measured full-graph N−H. The residual includes other calls,
  cache state and context. Do not convert it into a hardware metric.
* For each fold take the median within a request then the median over
  requests. Preserve the exact six-request percentile interval and both
  confirmation runs. Report differences in percentage points relative
  to the all-old forward as well as ratios relative to the local baseline
  of each comparison. Use the existing within-algorithm bitwise checks
  and native-reference norm limits from CACHE.md. Treat valid all-layer
  effects as material if both intervals clear the ±1% margin and both A/A
  medians are within 1%. Retain the evicted, isolated read-only and
  update tests as explanatory measurements. Report each of the 24 settings.
