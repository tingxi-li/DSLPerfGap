# Independent check of the 40-change extension

Run `python3 -I -S experiments/merge/check_framework.py` from the
study root. No imports from the study, numerical packages, CUDA or
source checkouts are needed. Memory and CPU time are the only resources
used by this reader. It checks measurement integrity and decisions. It
does not execute GPU kernels or identify correctness defects that the
original reference and guard tests could have missed.

The reader follows the three frozen grids, the original PR metadata and
[90 transcribed numbers](fw_public_numbers.csv) into 60 raw logs in
framework, burst, properties, geometry and fw_dispatch. Report tables
serve only as cross-checks. Captured names, block dimensions and shared
bytes determine the observed paths. All source examples and all measured
arms have to agree with the recorded checks. Three incomplete PRs stay
out of the release gates. A set of 32 inputs in Paddle #39596 passes the
numerical tolerance even though duplicate historical outputs differ in
some low bits. They remain visible in the release and do not produce an
additional confirmed regressing PR.

Use the first run only to simulate release and alarms. For each other
run, sort its 31 paired ratios. The exact discrete 2.5% and 97.5%
bootstrap quantiles for the median are observations 11 and 21. This is
an independent calculation of the endpoints picked by the original
seeded resampling, not a percentile interval across PRs. Simultaneous
checks instead use one-sided binomial order bounds with the predeclared
family sizes. In the induced PR decision, both confirmation lower
limits must exceed 1.20 for the same input.

In budget replay the first alert must reproduce **at the selected
input**. Uniform ordering is integrated exactly over the first alert
and all preceding subsets with no alarm. Cost includes the preparation
of all 16 inputs before ranking by observed paths. Other deterministic
strategies pay for visited inputs only. An alarm after the cap earns no
credit. This reader checks confirmed detections under each cap. It
does not use the original dynamic-programming implementation.

For the intervention tables, both the original and an unmodified
recompilation must reproduce the loss against both old references.
For recovery the upper endpoint must fall below 1.20 against the old
references and below 1/1.10 against the recompiled control. The reader
checks these criteria separately from cases simply lacking a confirmed
loss. It also checks query replacement, matched value hashes and the
fixed-kernel branch diagnostics. Full reconstruction of the other
endpoints, explanatory tables and model applications uses the offline
verifier. See the archive README for its exact stage list.

## Downstream checks

Use [check_consumers.py](check_consumers.py) with Python 3.12, isolated
mode and no site packages. It uses no project imports. Its ten stages
can run separately with the flag --only followed by any of the following
names.

- **local** reads 48 logs for Gather, scales repeated events by their
  invocation count and reconstructs decisions on each position.
- **full** reads the 48 classifier jobs by panel and keeps requests paired.
  It checks complete score agreement and reconstructs the four interval
  comparisons for each historical decision and the direct comparison
  of each candidate intervention against the merge. The same reader checks
  the local and full-forward input fingerprints, paired batch contrasts,
  process-zero forecasts and their confusion counts on both panels.
- **vision** enumerates 15,728 activation comparisons from the site list,
  including missing and numerically ineligible trials. It reads the
  54 activation replay logs and checks first-pass warnings, the two
  confirmation processes and the simultaneous analysis. It also checks
  all 2,496 matched inputs against their controls on each schedule
  using within-block ratios and both parent references.
- **lm** checks the 15 decoder jobs and computes decisions from separate
  per-document medians for the operation, next-token filter and full
  model. It keeps the k=1 exclusion for the third PR and treats the
  unsorted alternative as a separate intervention.
- **tails** verifies sorted reference score hashes, four distinct input
  hashes, recorded numerical checks, all version decisions and paired
  effects of changing the excluded value order in 18 TopK jobs. It
  independently compares the time ratios and both order bounds. The
  offline verifier additionally regenerates all input and index hashes.
- **choices** reconstructs version and interaction effects from all three
  trials of [the #45312 specialization switch](TOPK_SWITCH.md). The
  factorial interaction compares products of event times for opposing
  corners of each crossing, independently of the reported ratio order.
- **ranks** checks 69 inputs at three ranks, including an unchanged
  matrix path and a historical comparison. It reconstructs all 414
  effects from both timing schedules and the held processes.
- **numerators** checks the fixed-graph comparisons of tiny normalization
  inputs across all three trials of the [division experiment](SOFT_ROUND.md).
- **penalties** reads 24 Swin replay jobs to reconstruct historical
  effects and within-graph interventions on the Softmax inputs. It
  checks 7,192 conditions, 14,112 paired effects and both first-pass
  warnings and held-out decisions. A separate calculation using exact
  fractions checks the 1,920 shape decisions and 50 policy totals.
- **shift_full** checks 24 classifier jobs with a fixed set of shifted
  windows, independent images and two different mask magnitudes. It
  reconstructs all 144 effects from per-image medians, retaining both
  parent captures and both confirmation processes.

These checks recompute outcomes from archived times. They rely on the
recorded numerical and identity checks. The full verifier independently
rebuilds the secondary tables, checks roster membership and binds the
measurements to the source and model records. No image or document
content, token sequences or checkpoint weights enter the analysis archive.

## Preparing another measurement directory

In a new copy with the measurement environment active, use
`python -m experiments.merge.framework_prepare --fetch` to fetch the
two full first-parent histories and pinned headers if absent. Omit
`--fetch` for local verification. The default source preparation includes
these dependencies. Existing checkouts remain untouched. Use
`python -m experiments.merge.prepare build --only framework_build fw_properties fw_geometry fw_dispatch_build bias_build pd_rank_build soft_round_build`
to limit builds to this extension. The measurement protocols bind CUDA
versions and output digests for this A100 run. Preserve this archive
separately. A future architecture will need its own manifests, environment
record, calibration and checks. No GH200 or RTX 6000 Ada timing enters
this release.
