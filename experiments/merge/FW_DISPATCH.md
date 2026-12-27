# Interventions on three framework changes

The three changes come from the [two-framework study](FRAMEWORK_EXEC.md).
This is a mechanistic follow-up after examining its results and their
[schedule sensitivity](BURST.md). Do not count these changes twice, use
the new shapes to change the initial screening decision, or infer a
population prevalence from these panels. Source revisions, flags and
framework-adapter limits remain the same. All measurements are forward
calls. Only the A100 panel is scheduled.

## Design fixed before intervention measurements

Use the generated and checked fw_dispatch_grid.csv, 672 inputs. Run each
unmodified parent, a second copy of the parent with separate output,
the merged binding, a controllable recompilation in its default state
(twin), and every listed host-side override. The controlled binary is
regenerated from the pinned source after checking the original translation
hash. Within each comparison new/twin/overrides use exactly the same
outputs and workspace. Require an identical multiset of captured launch
descriptors for new versus twin, and bitwise identical ordinary outputs
between them. Check matching launches for every route that reproduces the
observed default. For each example collect the full input x hash before
timing. Recheck affine inputs, outputs, auxiliary statistics, sentinel
regions and launch parameters.

* Paddle #38602 introduces a non-last-axis softmax path for an inner
  extent above one. Ask whether reducing the number of columns assigned
  to a block mitigates losses on long reductions. Cross leading rows,
  reduction lengths, inner dimensions and FP16/FP32. In the volume subset
  hold the leading dimension, dtype, flattened data and vector volume
  524,288 fixed while varying the two trailing extents. Include the
  two author configurations with shape 1 by 128 by 32,768. The other
  two author configurations use inner 48 and are outside this intervention.
  Control the same kernel by reducing block.x from 32 to 16, 8, 4 or
  1 at fixed block.y=32. Then, for block.x=4 only, increase block.y to
  64, 128 and min(256, reduction length). Keep the original grid formula,
  including the cap derived from the device. All test widths are divisible
  by 32. The last two conditions coincide at reduction length 128.
  Study all interventions, with x4 the focal contrast. These changes
  affect work and memory access geometry. Do not infer occupancy or
  cache efficiency from the launch count.

* Paddle #78321 adds a compatibility route inside the generic LayerNorm
  path for non-powers of two above 1,024. Ask if bypassing just that
  condition recovers the parent behavior at widths 4,095 and 4,097
  while sacrificing the improvements on other widths. Use 8 and 1,024
  rows, FP16/BF16/FP32, offsets -4, -1, 0, 1, 4 at eight centers, and
  the remaining public inputs. Disable the new route inside the default
  outer dispatch (bypass). Independently force outer dispatch to generic
  with its default inner test (generic), always compatibility (compat),
  and always the legacy reduction (legacy). The default outer selection
  can use a specialized kernel. Expect the same descriptors on bypass
  and parent, including when specialization is retained. The change
  also addresses accuracy. No inference on untested numerical ranges,
  or recommendation to remove an accuracy path, follows from a rescue.

* Paddle #78409 uses row count and width to select single- or multi-block
  TopK. Test the seven cutoffs and both sides of each row-count transition
  with exact rank inputs, sorted indices and values in FP32. Use only
  k above one and below one quarter of the width as implemented by both
  source paths here. Hold the input fixed across k. Preserve the final
  sort while independently forcing each branch. Compare natural with
  the opposite branch. In particular check the 512 by 2,999/3,000
  and 4,096 by 1,024 cases, k=16. An improvement in both forced paths
  over a third algorithm cannot be inferred merely from a boundary jump.
  Run both paths on either side. The need for more than one block per
  row is not assumed to follow from a specific value of k.

## Measurements and reporting

Use one untimed commissioning pass with seed group 3 before any
timings. Then repeat with seeds 0, 1 and 2 in new processes, case
and arm order randomized. Independently measure one replay after
256 MiB of writes and one immediately after an identical replay.
Use 31 interleaved blocks and retain all raw samples. Check each arm
on direct and graph calls and after each measurement condition. An
invalid arm, a changed input, corruption, or a disagreement between
duplicate outputs disqualifies the entire configuration. Report all
invalid configurations. As for the earlier study, high precision
references and both known conventions for auxiliary normalization
statistics are used. Separately count ordinary-convention and softmax
mass/relative-error checks. TopK must be exact. Require independent
confirmations in processes 1 and 2. Report a median across processes
and the two confirmations' least favorable paired bootstrap endpoints.
Require the parent duplicates to agree within a factor of 1.05 or a
difference under two microseconds in both confirmations.

For a rescue, require both new and twin to have lower bounds above 1.20
relative to both parents. The override must have an upper bound below
1/1.10 relative to twin and below 1.20 versus both parents. Report
additional losses and lost confirmed gains. Repeat with simultaneous
order-statistic bounds. Use at most 1,000 inputs, two schedules, two
confirmations, nine arms after the parents, three references and
three bounds per comparison. Report the primary grid as one case
per input and schedule. Treat all contrasts as mechanistic evidence,
including failed interventions. Do not count them as independent PRs.

Run experiments.merge.fw_dispatch_build for the new binaries and
experiments.merge.fw_dispatch_design to check the grid. Use
experiments.merge.fw_dispatch with --pr 38602, 78321 or 78409 and
--run 0, 1 and 2 in separate processes. Smoke mode additionally needs
--smoke --out and a separate output directory. The analysis module is
experiments.merge.fw_dispatch_report.
