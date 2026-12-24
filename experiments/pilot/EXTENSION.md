# Coverage after the six-workload screen

This follow-up was specified after seeing the primary results. It keeps
the primary decisions, policies and costs unchanged. It asks whether six
workloads were sufficient. It also checks the ten PRs that had just two to
five released workloads, separately. No published performance is used for
this selection. The existence of previously published H100 results should
be considered when interpreting the pilot.

## Remaining inputs on the same PRs

For all 32 entries with a valid primary matrix, enumerate every workload
of the same extracted variant that was left out. Two have no more inputs.
For each of the other 30, measure the original development case first as
a check, followed by all the remaining cases in a fresh random order.
Keep the original screening decision, including the original development
point even when a larger omitted input exists. Use the original baseline
for every added test. If it becomes invalid, report missing coverage
without substituting a different comparator. Retain the direct comparison
as a separate sensitivity check.

Count newly found regressions on previously omitted inputs, both as
workloads and as distinct PRs that were admitted but not already flagged
by the six-case analysis. Require the same two independent confirmation
rounds and the same threshold as the primary experiment. Count potential
misses at screening separately. Report incomplete coverage explicitly.
More tests increase the opportunity to find a large ratio. Do not use the
expanded sample as a new validation of the original choice of six.

## Short series

For all ten first eligible PRs excluded solely for fewer than six workloads,
run all 39 released workloads. Select the development workload by the same
largest-scale convention with ties broken in manifest order. Use the
standalone baseline and eligibility rules of EXTERNAL.md. These are fresh
PRs in already represented repositories. Differences in the number and
variety of workloads preclude pooling rates. Keep failures and report both
admission and confirmation.

## Execution

Use the original measurement routine with 21 timed pairs, 10 comparisons,
same attributes, torch.compile for PyTorch sources, and preserved costs.
Use three processes per entry, one for screening and two for labels. Change
seeds. The first workload is always development. Preserve attempts even on
failure. Use a higher recompilation limit for entries with up to 50 declared
workloads. Check per-PR eligibility and per-workload confirmation against
the original 1.10x admission and 1.20 elapsed-time thresholds. Include all
new data in the audit. No H100 or cross-GPU claims are made.
