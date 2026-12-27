# Can complete coverage of observed launches still miss a slowdown?

This diagnostic uses two menus. The first is retrospective on the
[additional 40 changes](FRAMEWORK_EXEC.md). The second was specified
after commissioning the classifier replays and before collecting
their times. It uses the same changes and new inputs, and does not
increase the number of independent PRs. Previous synthetic outcomes
and the numerical status of the preflight were known.

## What coverage means

Treat a test suite as a set. Do not stop at the first alarm. Group tests
separately for each PR and only within a stated menu. Define equality
without using times, alarm status, outcome or predicted performance.

1. **Proxy** is the pre-measurement stratum already used in this study.
2. **Functions** is equality of the pair of observed multisets of
   (kernel name, block dimensions, dynamic shared bytes) for the parent
   and the change. Include non-kernel nodes by kind and multiplicity.
3. **Grid** adds each launch's grid dimensions.
4. **Grid and proxy** requires equality on both criteria.
5. In the classifier menu also group by exact flattened dimensions.
   This uses only shape and precision within an operator and change.

Use process-zero graph records throughout. A new capture with the same
record need not have the same arguments, data, launch order, addresses,
control flow inside a function or cache state. This is a test of the
observable equivalence relation. It makes no claim to branch coverage.
Check repeatability in the other processes and count non-invariant
labels. An absent signature gets its own singleton. Count a tested
but ineligible input against the budget.

## Menus

For the historical study take each of the 22 graph admissions with
its 16 held tests. Also show all complete changes. First require a
representative from each class on the held menu. As a separate release
scenario, count the development test as already run. It satisfies the
coverage requirement for its own class. It cannot identify a held loss.
Use the primary graph endpoint and separately the robust loss endpoint
(both references, simultaneous ratio and absolute bounds, duplicate
stability). Match against the independently confirmed gains from that
study. For the robust analysis use its simultaneous gain bound and the
same stability check. Charge supplemental screening using first-process
records as in FW_BUDGETS.md. For observed launches include the setup
of *every* held point. Do not classify by run time. For an unobserved
policy charge just the tested points. A random baseline needs the same
per-PR list length, which itself might require observing the grid.
Report its cost both when told the length and when paying to determine
it. Exclude time to confirm. This is an accounting replay.

For [the classifier menu](VTRACE.md) use the complete set of real
batch-one calls, including repeated shapes. Keep each PR and precision
separate. Give every such combination the same weight. Show admitted
and all changes. Use the primary and simultaneous endpoints separately,
on both schedules. Include all failed sites. A combination with no
confirmed losses and incomplete observations remains unknown. There
is no free anchor here. Report comparisons at the same counts only.
Time includes a paired activation experiment, often shared with
other treatments, so avoid attributing it to a single call.

## Exact quantities

Retain the full partition and the input indices for verification.
Within each class count losses, gains, first-process alarms, and joint
detections where the same site alarms and is later confirmed. Record
each class with both a confirmed loss and a confirmed gain. Separately
measure what happens when one selects **one** test per required class.

- A detection can be guaranteed only when some required class has
  exclusively detecting representatives. It is possible if any
  required class has at least one. Also ask if there is a complete
  selection that triggers no first-process alarm. Record one example
  of each possible miss. Existence checks may inspect outcomes.
  They bound what the coverage requirement entails.
- For independent uniform choices inside each class, the chance of at
  least one detection is one minus the product over required classes
  of the fractions without detections. Count alarm, loss and joint
  detection separately. Use the earlier recorded order for one fixed
  representative, irrespective of time or outcome.
- Compare to uniform draws without replacement from the entire menu
  using the same per-change count. Sum probabilities to give expected
  numbers of affected changes or PR-precision pairs. For a second
  control also report the lexicographically first distinct indices
  (ledger order). Ignore cost when choosing classes. Covering every
  class is a diagnostic, not a proposed optimization or proof of
  testing sufficiency. A loss on a realized workload can remain
  unmeasured even with a perfect description of all host launches.

Do not pool menus, schedules, or endpoints for inference. Held shapes
are curated. Experimental timings on one GPU cannot give a population
miss rate or predict how frequently workloads will arise.
