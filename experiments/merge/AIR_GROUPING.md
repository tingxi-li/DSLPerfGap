# Correct grouping for the crossed probability checks

A static review before collecting the full unit-test grid found calls to
the shared grouping function with the wrong argument structure. The
original code would have tried to collect all blocks in a single group
and then would have halted before publishing any counts. The report
now uses tuples for block, distribution and fixed-seed status, and phase.
Verify each of the ten logged block numbers appears in each seed condition,
and that both execution modes receive the exact same input at that number.
No changes to what is timed, the distribution of inputs, the seeds, the
estimators or inclusion. The old reporting script is preserved under
provenance/airtest0.
