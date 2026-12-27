# N. Can we reuse the correctness menu as a performance test?

[SUITE_CI.md](SUITE_CI.md) records the job evidence. The I, I2 and I3
results are known. We register the experiment and the new menu before
its measurements. This is a retrospective within-change comparison of
two types of input menus. No new selection of PRs, no claim of a tool
generalizing to unknown changes. Outcomes and timings of N have no effect
on the earlier comparisons.

## Inputs

1. Select all 533 logged TOP_K entries and 60 logged BF16 RMS_NORM
   entries for the two corresponding changes. Deduplicate only exact
   parameter tuples, giving 528 and 60 cells. Retain all log rows.
2. Use all the repository performance entries for those operators and
   dtypes on their landed commits (171 and 4 distinct cells), plus the
   anchor, public sizes and 16 additional inputs of I. Count the anchor
   once in the full performance panel if present. Exclude it when scoring
   additional queries after an anchor. Overlapping cells share one
   measurement. Correctness and performance inputs are coupled within
   a supplied operator. This is **not** an application-frequency sample.
3. Reconstruct the source distributions, parameters and layouts using
   local seeds. Use the same tensor for old, duplicate old and new.
   TOP_K uses independent permutations of FP32 integers starting at zero.
   Repeated inputs use integer division by max(1,min(10,k//2)). Infinity
   inputs use shuffled distinct negative integers with k//2 entries set to
   positive infinity and every third remaining position on the original
   zero-based grid set to negative infinity. Shuffle again. The repository
   perf entries have no ties flag. The same extents use the same initial
   shuffle across k and whether ties are requested. Use float64 random keys
   to produce permutations. The original I had signed inputs. Do not import
   its timing labels. Exact historical random draws are unavailable.
4. RMS uses uniform values between −1 and 1, converted to BF16. Use
   printed epsilon for tests and the runner default 1e-6 otherwise.
   In I the launcher used 1e-5 and normally distributed data. The 25 view
   cases halve each original extent using floor division and keep parent
   strides. For the single in-place case use disjoint copies, restoring each
   input before warmups and before the cache eviction outside the event
   pair. No repeated normalization of the previous output enters timing.
   No epsilon, precision or implementation changes are made between arms.

## Measurement and decisions

Use I2's graph-enabled unmodified launcher objects (CCCL pinned) for TOP_K.
Rebind only the RMS arguments and view metadata to the CUDA objects from I.
Use the same compiler, runtime, clock, target and device. Preflight every
case without timing. For each operator use three fresh processes with a
randomized order of conditions, direct and captured phases, and 31 paired
blocks of the three labels in random order after eviction. Include a
numerical check after the first direct invocation and the first graph
replay, and again after each timer. Compare with direct outputs for
each label. Repeat the preflight seed in run 0. Check surrounding output
sentinels and preservation of out-of-place inputs. For TOP_K require
in-range, distinct indices and exact sorted selected values, including
infinities, against independent PyTorch topk. Preserve set and order
differences across arms. RMS uses I's 0.008 absolute and relative tolerance
against a double-precision calculation **and** old. Record unsupported,
failed or missing cells separately. Retain every attempt.

Keep direct timing as the primary comparison and graph replay separate.
Each menu reports its geometric mean speedup and worst ratio. Use I's
same screening rule (at least 1.10 and at most 1.20) and held confirmation
(two separate lower limits greater than 1.20). Report absolute costs,
duplicate controls, and the stricter adjusted and +2 µs decisions.
Classify only the intersection of correct, fully measured inputs.
Never let an incomplete panel count as passing. Preserve the original
I admission separately. Compare launch signatures available in the
captured graphs without attributing a counter value or assuming that
direct execution takes the identical path.

## Reuse

Ask which losses would be flagged when the same change is assessed on
the CI inputs, the perf inputs, their union or I's extra 16. Always show
the full panel as well as the additional tests. Compare equal budgets of
1, 2, 3 and 5 **additional** tests on each menu, stopping at the first
alarm. Use the frozen minimum, maximum, extremes, boundary and path rules
from I, with the previous I anchor, plus exact uniform sampling without
replacement. Use operator dimensions after applying views and the I
strata for each case at 108 SMs. The tiebreaker is the frozen grid index.
Start with original I indices, then previously unseen CI cases in log
order. Compare with the first distinct source entries as well. For a
shorter menu cap all policies at its size. Report screen cost, alarm rate,
first confirmed witness and first unconfirmed warning. These numbers
describe detection on each finite menu even when the whole PR would
not pass the development gate. Do not interpret them as PR-level recall
or an estimate of population sensitivity. The +2 µs variant applies its
additional condition in both screening and confirmations.
