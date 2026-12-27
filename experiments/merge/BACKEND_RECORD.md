# M2b. Retain strict checks when a process has an off-path discrepancy

After the numerical preflight and Qwen3 pass zero, the first Qwen2.5
pass-zero process stopped at the exactness assertion on an **inactive**
#3465 path. The benchmark checks the unmodified decode branch at total
length 1024, query 1, request 4 in the first fold. The check applies to
the entire model, after the duplicated old comparison. Its historical
decoder code is identical across the two revisions. The assertion did
not identify the differing arm or the magnitude of the difference.

The [incomplete recording](attempts/backend/qwen-0-partial.jsonl.gz)
and [failure](attempts/backend/failure.txt) are excluded from the timing
tables. The independent [diagnostic](backend_probe.py) used the same
five inputs, four direct and graph replays per input, without measuring
latency. None of the 20 repeats differed for the six historical assignments
or between the corresponding eager and captured assignments. The input
and output digests of all 24 attention layers agreed across eight further
instrumented executions on each input. See the [probe](attempts/backend/probe.jsonl.gz).
The initial event is unexplained. Neither test isolates a kernel defect.

Keep the failure even if the retry agrees. Conservatively mark **all six
historical full arms** invalid at the original request. This invalidates
those contrasts at this setting. It was already one of the 14 off-path
controls, outside the active transfer denominator. Preserve the remaining
negative controls. Rerun the entire interrupted process, never splice
times. Keep all other completed measurements, including Qwen3 pass zero.
Do not select times by agreement with an earlier result.

The [updated driver](backend.py) records the strict checks for every arm
as data in place of stopping at the first unexpected equality result.
It retains the same workload list, inputs, launches, permutations, code,
numeric thresholds, and reference calculations as the [initial
driver](provenance/backend_initial/backend.py). Any failed replay
comparison or required exactness fails that arm, even with small
relative error. Both old arms must still pass for any contrast. Timers
run even on a failure, and such observations cannot confirm an effect.
The direct input, finite cache values, write, trace and prefix checks
remain mandatory. Repeat the untimed first-request preflight on both
models. The original and updated scripts and their SHA-256 lists remain
in the archive for independent inspection.
