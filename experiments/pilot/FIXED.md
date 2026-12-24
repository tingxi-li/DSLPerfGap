# Static-shape compilation sensitivity

The AWQ order probe exposed a case in which default compilation across
different shapes changes a comparison. This is a follow-up on the
comparator, after seeing the original outcomes. Retain all 16 evaluated
PyTorch-source PRs, including three originally using eager fallback.
Re-run all six primary workloads in the same order, using the original
seeds, in a fresh process per PR and round. Request dynamic=False when
constructing the compiler wrapper. Keep every other measurement option
and the original 21 interleaved pairs with 10 numerical comparisons. Disk
caches can persist, as in the original experiment. Do not infer a cold
compilation cost difference from these runs.

Apply the original rule preferring the compiled source when it worked on
all six cases and all three rounds, otherwise eager. Report fallbacks,
changes in development admission, and PRs with repeatable regressions.
Also report outcomes against the direct implementation as a measurement
control. The 16 Triton-source PRs have no PyTorch compilation arm and are
unchanged. Keep this sensitivity analysis separate from the 24 primary
admissions, from the extra inputs and from the ordered budget evaluation.
Original and sensitivity processes reuse the input seeds, are measured at
different times and may encounter different disk caches or graph breaks.
