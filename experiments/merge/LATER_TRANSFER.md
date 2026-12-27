# Additional PRs with matched local, single-site and complete replacements

Follow the [earlier definitions](TRANSFER.md) on the J–M end-to-end
interventions that have three directly matched scopes, two old
implementations (a separate duplicate capture or binding) and both
post-optimization arms. The new model integrations use different
measurement contracts. Report separately from the first study. Do not
combine the model denominator with RQ1, regard a new precision as a new
PR, or interpret counts as prevalence for a deployment. Secondary design.
J is complete, results through process zero were available in K and L,
some first confirmations in K and a successful preflight on M's historical
backends before this synthesis. Outcomes did not select the conditions
within those records.

| PR | Conditions | Single-site match | Scope and limitations |
| --- | ---: | --- | --- |
| [ONNX Runtime 11053](ZOO_REPLAY.md) | 32 | First executed Tile with measured input | Model includes synchronized dispatch. 20 T5 rows are decoder scoring only. For one call, use its all-replaced result directly. |
| [PyTorch 107287](FLAT.md) | 48 | First registered execution of LayerNorm | Native or packed weights in six models. No single-site branch for the two additional address controls or the separate architecture replications. |
| [PyTorch 46170](GUARD.md) | 20 | First GroupNorm | Include stress crops and registered sizes. The simultaneous Liger reference does not have a second first-site arm. |
| [PyTorch 122970 and 144679](SCORE_PATH.md) | 152 | First-layer operator with the model's conversions | Explicit eager path only. Original 40 and additional [36 FP32](SCORE_FP.md) requests per PR. The SDPA bypass is neither an eager-path loss nor a new success. |
| [PyTorch 43354](GAT.md) | 4 | First CSR pointer conversion with measured degrees | Full Cora and disjoint replicas. The eager forward includes synchronization. Adapted checkpoint. No independent local timing for the sampled subgraphs. |
| [LMDeploy 3465 and 3510](BACKEND.md) | 58 | First-layer historical attention backend including cache writes | Include 14 known bypass settings as negative controls. Same endpoints at the first or all layers. Not a server latency test. |

Use the first observed signature, not the most affected. Preserve each
source's input validation and assigned warmup, timer and precision. Prefer
single-call local timing with the buffer preparation used by the original
experiment. For K3 and M use the warmed operator, not the narrower bare
kernel. No subtraction of unlike clocks. Include only the same PR history
at both scopes. Keep full-model invalidity, old-duplicate instability,
inactive paths and undecided directions separate. A numerically failing
request in any process invalidates the related comparison. Do not include
unrelated restoration arms in that gate. The GAT body-level gate and
ONNX exactness requirements apply as originally defined.

## Common effects

Use paired ratios for the first observed local operation and within
the model for the first site and all sites. Record old against duplicate
and repeat both primary contrasts relative to that duplicate. Keep the
total latency of all-old as the denominator for the incremental question.
Compute (all-new minus first-new) / old × 100 in each paired block and do
the same using the duplicate as denominator. Do not subtract separately
estimated ratios. Use request medians, then medians over requests. For
one measured request use the original block percentile interval. For
multiple requests take the exact empirical median percentile interval
across requests, including the endpoints when there are only three
requests. Report the mean of process estimates 1 and 2 and the envelope
of both intervals and denominators. This descriptive envelope represents
only the specified requests and conditions, not a confidence region over
PRs or a guarantee over future inputs. The small request counts limit
resolution. All measurements remain in the record, including process 0.

Require a stable duplicate in each of the two confirmation processes.
Use absolute model drift strictly below 1%, and for local timing allow
a factor of 1.05 or an absolute discrepancy strictly below 2 µs. Require
local gain or loss at 1.10× or 20% respectively under both denominators.
A local effect can be diluted if the full forward changing that single
site is bounded within ±1%. Accumulation requires the single-site result
inside the band, a material complete replacement, and an incremental
difference exceeding one percentage point in its direction. Separately
count continued growth if the first replacement already has a material
effect and the incremental contrast passes the same test in its direction. Keep local
to complete and single-site to complete reversals distinct. Unresolved
intervals do not imply dilution. A sensitivity analysis applies a 2 µs
local floor to both later point estimates under both denominators. A
second analysis reruns the model decisions at ±2% and requires at least
two percentage points for accumulation. One PR can contribute to several
different phenomena across inputs. Show matched implementations per PR,
and distinguish frozen RQ1 admission, held losses and verified model effects.

Sizes, placements, precisions and histories can repeat across protocols.
Report 314 settings, eight additional PRs, three repositories. Only use
the 300 active paths for transfer analysis before validity exclusions.
The registered query lists in RQ1 need not contain the first model
operation. No conclusion about missing a deployment effect on exactly
the same input follows without a separate match.
