# An externally chosen short list

Post hoc comparison, after seeing A–E, on all 60 A comparisons. The
[IBM release](https://github.com/IBM/swe-kernel-bench/tree/d3c2fb0179f9de8ab242b6b83eeb4da96a1797b1)
includes a QUICK_WORKLOADS list in each task. The
[pinned driver](https://github.com/IBM/swe-kernel-bench-harness/blob/347c8188ab124311ecf535f81c43a86533cde012/src/swe_kernel_bench_harness/driver_utils.py#L1266-L1270)
can choose this list. See e.g. the [FlashInfer task](https://github.com/IBM/swe-kernel-bench/blob/d3c2fb0179f9de8ab242b6b83eeb4da96a1797b1/src/swe_kernel_bench/entries/flashinfer-ai_flashinfer/2752/e0/infra.py).
This is a third party's list. Do not conflate it with a developer's CI,
a random sample or a preregistered baseline. Its designers may have seen
the full task or speed measurements on another stack.

* Execute `python -m experiments.merge.quick --extract` in the measurement
  environment. Require an exact dataclass match, including the name and
  all parameters, to one member of FULL_WORKLOADS. Require no repeats.
  Use the full published order in quick.csv (adapted IBM workload metadata
  under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
  The offline analysis uses this metadata, without running downloaded code.
* First treat the quick inputs as additional tests after our single-input
  screen. Remove the development case if present. Retain any zero budget
  and do not fill it in. Compare each strategy at this exact per-PR number
  of inputs. Stop on the first pass-0 alarm, costing it and earlier cases.
  Use exact uniform expectations. Also show coverage with perfect labels
  ignoring alarms. Labels stay fixed from the independent confirmations.
* Next use the entire quick list alone as a multi-input gate and reserve
  everything else for evaluation. Require geometric mean speedup at least
  1.10 and worst ratio at most 1.20. Show repeatability, no remaining test
  opportunity, and labels on either side. This is our gate applied to the
  released inputs. No claims about elapsed quick-mode invocation cost or
  the developer's decision rule.

## What does a rejection mean?

Repeat a third comparison with no default developer input and no subtracting
it from the budget. Allocate exactly the length of the published quick list
for each PR across the entire input pool. Compare the unchanged release list
to the preexisting size, boundary and path rules (no path initially visited)
and enumerate all uniform subsets. Use the pass-0 geometric mean gain alone,
or with a veto for any pass-0 median ratio >1.20. Always run the full list.
The independent outcome is at least one confirmation anywhere in the whole
grid, also partitioned into in-set and out-of-set locations. These two
locations may overlap at PR level. This analysis counts a detected case
wherever it occurs, with no early stopping.

An unflagged rejection can reflect insufficient mean gain. Report it
separately from a located alarm. Count as a benefit proxy a PR with no
confirmed regression, whole-grid screen gain >=1.10 and no whole-grid
screen ratio >1.20. Report how many of these a small test would reject.
This proxy is defined in terms of our screen, not user benefit or truth.
Show the two risk and opportunity counts jointly with the time charged.
The same observed screen costs are used for every selection, no swap
in ordering costs. The extra comparison was specified after seeing the
quick results. It is not a validation of a new detection method.
