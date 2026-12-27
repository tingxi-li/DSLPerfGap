# One more workload or more repetitions?

Exploratory extension of ORDER, written **after** seeing A–E results
and before the first actual-order job. All checks, seeds, measurement
orders, 31 blocks, warmups and original outcomes stay unchanged. No
learning from labels or extra launches. Historical code before the
additional timestamps is in provenance/prefix0.

* Use the same development pass, initial admissions, independent
  confirmations and fixed strategies as ORDER.md. The analytical replay
  uses observed pass-0 timing pairs, and the usual exact average over
  permutations for uniform. The second experiment uses the actual input
  sequences and paired blocks from the three new execution rounds. Never
  use validation times to pick a query or eligibility. Keep complete,
  admitted PRs, as in ORDER, separating sources.
* Allow 34 paired old/new invocations **after development**, including
  three untimed warmup pairs per workload. Compare 1 × (3+31) and
  2 × (3+14). A measured pair includes one invocation of each revision.
  Both arms check the first ten outputs per input. A change with only one
  additional input gets 31 measured pairs in both. Even-length medians
  use the mean of the two central order statistics. Report both equal
  spend (run the whole allocation) and early stop (stop after the first
  flagged workload). Use the 1.20 latency rule. A separate screen also
  requires the median absolute increase to exceed 2 microseconds, with
  **unchanged** confirmation labels for an opportunity cost comparison.
* Compare PR detection, localization (the first alarm itself is labelled),
  first alerts on unconfirmed PRs, and number of checks used. For equal
  spend also report whether **any** alarm on a confirmed input was found.
  A real speedup on the development shape remains a prerequisite, held
  fixed throughout. Report changes per PR, not just averages.
* In each future actual-order worker record two perf_counter differences
  per test input. Start immediately before creating timer events. Stop
  at the ends of measured blocks 14 and 31. The last event has already
  synchronized. The two preceding telemetry samples, warmups, validation,
  argument generation and dispatch are included. Exclude final serialization,
  final telemetry, process imports and the common development input. Do
  not impute these shorter times from a fraction of the full runtime.
  The main ORDER accounting continues to use the whole original cost row.
* The shorter run is a **prefix replay** with measured elapsed times.
  The first workload actually runs its remaining 17 pairs before the
  second begins. Cache state, overhead and tests under a real truncated
  schedule could differ. Worker startup, total paired calls, distinct
  arguments, measured GPU time and end-to-end time are not interchangeable.
  This comparison fixes a count of calls, not a deadline. It cannot test
  fresh compilation, deployment correctness or the value of 14 as a
  universally optimal repetition count.

The purpose is to separate within-input repetition from between-input
coverage. In particular, an extra workload can increase the chance of
either a true warning or a false alarm. Detecting a problem anywhere in
a change is distinct from identifying the actual regressing input.
