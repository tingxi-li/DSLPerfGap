# Sensitivity and denominators

Additional diagnostics specified after the released comparisons and the
first correctness probes. Other studies must retain the original primary
rules. This is a local, exploratory record.

1. At fixed admission, apply extra lower bounds on the absolute change of
   0, 2, 5, 10, and 20 microseconds. Also check both randomized execution
   orders separately, and require numerical equality in addition to the
   published tolerance as a sensitivity. For a conservative alternative
   use the one-sided sign order bound at .05 divided by twice the total
   number of planned nondevelopment inputs in A through D, including
   excluded inputs. Compare both validation processes to that bound.
   No assumption of independence between PRs, timings can still be serially
   correlated within a given process. Show the primary results with the
   documented inputs, repeated gate and interval gate separately.
2. Reassign the one development case in pass 0 to every candidate, always
   testing all other inputs against passes 1 and 2. Show how often it is
   possible to admit the change and get a confirmed slowdown elsewhere.
   The expected counts give equal weight to PRs, uniform draws *within*
   PR. Compare with the largest, smallest and original criteria. This is
   sensitivity to the test choice with the original timing order retained.
3. Show project and operator concentration and leave-one-project-out
   bounds. Never infer a sampling variance from replaying many workloads.
   For removals match recipient repository by URL. No mixing of cohorts
   to estimate risk.
4. Separate test selection from the noisy pass-0 alarms. First ask if any
   labelled query occurs in the budget, ignoring screen noise. Then apply
   the actual stopping rule. For fixed case counts compute the discrete
   distribution of the number of harmful changes detected under independent
   per-PR random permutations. This is randomization of a decision on fixed
   measurements, not sampling inference for future PRs. Count ties and
   better outcomes together. Report policy cost concentration and median
   as well as total. Include cases where policies choose identical inputs.
5. Report the two repeat gates for multiple benchmark rows and the number
   of positives on other documented and undocumented rows. Differentiate
   no opportunity to test another input from observing no slowdown there.
6. Keep every failed check and each frozen identification in the published
   tables. A negative means no confirmation on the tested inputs.
