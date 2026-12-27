# Does the deployment reversal survive using the original Liger source?

We know the eight [site study](SITES.md) outcomes, the [A100
reproduction on Git code](TRANSPORT.md) for nine workload records of
Liger #1112, and the all-Git full-scope comparison in [K4b](GUARD.md).
Of the two primary model panels, #1112 was the only change with confirmed
opposite single-site and all-site effects at the 1% margin. We do not
know the outcomes on the new inputs in this protocol. This design precedes the first
extension timing. This is a selected case with a
specific replication target. Do not add a new PR, model or case to the
original counts.

## Hypotheses and controls

1. The first invocation's loss and all-invocation gain on ResNet‑50 GN
   at 288 × 288 and batch one persist with the actual parent and merged
   GroupNorm calls on new requests. Test all eight original GroupNorm
   settings and both source pairs, with the same affines, epsilon,
   precision, site order, placements and tensor inputs. Include failures.
2. On a common old baseline, the contribution of the other sites is
   sufficient to outweigh the first. Measure the two disjoint sets
   separately, jointly and using an A/A duplication, then estimate the
   factorial residual. Neither negating a separate first-site estimate
   nor multiplying it by the number of layers tests this hypothesis.
3. The first invocation penalty in the selected configuration is sensitive
   to the merged loop's runtime channel indexing. Change only the compile
   time information supplied to the first merged kernel, holding its tile
   and launch rule fixed. Try baking in the divisor (the number of spatial
   positions per channel), and separately declaring both geometry scalars
   as constants, as in [GROUP](GROUP.md). Also run the latter on every
   invocation. Record generated text fingerprints and registers. Compiled
   code may change in several ways, so a gain is evidence of sensitivity
   to supplying that information, not a hardware attribution. These
   controls do not vary compiler versions.
4. Compare every prefix of the landed Git code in actual forward order.
   Inspect the first beneficial prefix, the first after which all longer
   prefixes are beneficial, and whether a later loss can occur following
   a gain. Test how well a frozen additive estimate using only the original
   screening data predicts the full schedule. Do not assume monotonicity
   or select the fastest prefix as a validated routing strategy.
5. Repeat the main scope contrast using synchronized eager calls. A model
   deployment can have different host submission costs, and the direct
   Python bindings also differ. No graph versus eager subtraction is an
   estimate of kernel execution time.

## Fixed data

Use the two classifiers and the unconditional U-Net denoiser from SITES,
the eight settings and counts in [the original trace](rollout_scores.csv).
Use eleven requests per setting in each of three fresh processes per
model. For Imagenette use the same seeded shuffled index, folds 11–13 of
site_assets.image_indices, starting at positions 3264, 3456 and 3648.
Take a contiguous prefix of each 192-entry window, grouped into batches.
The same images recur across sizes, batch conditions and classifiers.
No image or encoded byte digest may overlap the earlier GroupNorm
SITES, ROLLOUT or K4b inputs. Also check image IDs against the mixed
forward windows. For U-Net use distinct seeded latents from SITES'
generator for these folds and diffusion index 999. Keep the request
identity and payload hashes. Smoke data use the start of fold 14 only.
GPU timing order is independent of request identity.

## Methods

Use the same pretrained models, FP32, device clocks and forward-only
configuration as SITES. The historical files and first parent are pinned
by group.load_api, the two extracted functions by the SITES provenance.
Both forms take contiguous inputs. Keep conversion inside each replacement
where necessary. Use only the output in the model. Preserve BiT's post
operations. Record model, input axes, invocation order, tensor stride,
dtype, groups, epsilon, group width and call count. Check every signature
against SITES. Observe each distinct compiled kernel on one real activation
outside timing. Record its cubin executable section digest. Compute and
check the three local results (including moments) against the original,
against each corresponding implementation from the other source and
against FP64. Report discrepancies separately. Only final model checks
enter the primary model gate.

Create separate CUDA graphs on a common input buffer. For both sources
time all-old, an independent all-old, only the first new, all except the
first new, the first quarter and half rounded up, and all new. Also run
the Git specialization controls and all other nonempty Git prefixes.
Do not time an alias a second time. Include unmodified stock. Check the
actual number and grid sizes of GroupNorm device nodes, and record the
multiset of remaining node labels and launch geometry. Time 15 randomized
blocks per request after warmup, no explicit cache flush for the model.
Within the eager comparison, prebind the same selection callback on all
sites. Time the two sources at all-old, duplicate, first, remaining and
all, plus stock, using 11 randomized blocks, after two warmups. Each
interval spans one forward from a synchronized stream to synchronized
completion. No monkey-patching, graph construction, validation or input
upload in a timed interval. Separate preparation and timing.

For all graph variants (using the last timed output for the post-check)
and for the pre-specified eager subset, before and after timing, require all finite outputs,
elementwise absolute difference ≤ 1e−4 × (1 + absolute old), relative L2
≤ 1e−4 and unchanged top-1 of each image where applicable, against the
corresponding all-old. Require the two old arms to agree exactly. Check
captured against uncaptured output, against stock and between source
origins separately. Keep the numerical status of the actual chosen pair
distinct from unrelated failed controls. Record how many results are
exact, and retain each failed comparison. A failure in one prefix does
not remove another from its planned position. Also require bitwise stable
graph outputs across the two checks and close captured and direct results
for the arms in the decision. Keep the per-request mismatches regardless
of timing eligibility. Validity covers the screen and both confirmations.
When both release and Git are used in a difference, require both checks.
Use the matching duplicate-old denominator for both sources together.

## Analysis

Report request medians over paired blocks, then the median and a two-sided
95% distribution-free order interval over eleven requests, separately in
each process. Give the mean of the two confirmation medians. The main
decision requires agreement of the intervals in both confirmations with
each of the old denominators. Classify a clear loss above +1%, gain
below −1%, bounded inside ±1%, and unresolved elsewhere. Repeat at 2%.
Require duplicate-old median drift strictly below 1% in each confirmation.
Use process zero only as a screen. Also show conservative pooled bounds
for the 22 confirmation requests across all eight settings, two sources,
first and all, both modes, both denominators and both tails. A sensitivity
check includes every planned Git graph prefix (one source, one mode) instead of only those two scopes.
Use exact order statistics and Bonferroni adjustment under independent
requests within an experiment, without treating calls, PRs, conditions
or overlapping images as independent population samples.

For the disjoint-set contrast, compute (all − first − rest + old) / old
in each matched block, separately with each old denominator. Also estimate
the first contribution holding all others new, the remaining contribution
holding the first new, and the contemporaneous difference between the
two sources' relative time changes. Divide both conditional increments
by the unchanged old latency. For the source difference subtract the
release percentage from the Git percentage within the same block. Distinguish a bounded residual from an
uncertain one. Timing rows for failed checks remain in the output but
are excluded from directional claims. For specializations also compare first-new directly to
each intervention with the original first-new graph as denominator.
For prediction use the sum of release pass-0 per-site microsecond
differences in [rollout_scores.csv](rollout_scores.csv), regardless of
sign, divided by the Git old pass-0 forward latency on this new sample.
Use the same forward baseline to try multiplying the first isolated
difference by the number of replacements. Compare with every eligible
held-out Git prefix in percentage points. Forecast errors are descriptive
and cannot separate differing activation values from capture and context.
