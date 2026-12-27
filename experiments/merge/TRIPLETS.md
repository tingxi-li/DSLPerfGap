# Do powers of two earn a place in a three-test budget?

A prospective workload comparison on existing changes. This protocol
follows the first [single-argument sweep](NEIGHBORS.md). Its outcomes and
the earlier 16-input outcomes were known when we proposed this question.
Two PyTorch changes had a confirmed loss in those sixteen inputs and none
among the new single-argument inputs. The edit rules in that sweep tried
one neighboring binary scale per argument. A lack of losses in that list
does not establish that two arguments must change or that other binary
scales would fail. This experiment is a comparison of strategies conditional
on a sampled setting. It does not search adaptively for the missed cases.

We had numerical preflight results, but no local timing outcomes on
[LightLLM](LIGHT.md), when fixing the new inputs and contrasts. No triplet
timings or preflights were available. Retain the 9 later changes, 8 Paddle
changes and 5 paired LightLLM changes in three separate panels. Exclude the
approximate #1846. Also report the LightLLM changes that pass their own
public and local primary gate. Neither the number of workloads nor the
number of panels is an independent PR count. Do not add the triplets to
the original test menus, re-evaluate the admission threshold, select a
method after seeing its results, or pool repository-level claims.

## What is matched?

For every [public example](triplets_origins.csv) reuse the same axis list,
storage type, layout and validity domains as the two earlier studies.
Hold everything except one integer input coordinate fixed in the descriptor.
For a power of two **B ≥ 16**, the three centers are

* 3B/4, the lower comparison,
* B, the power of two,
* 5B/4, the upper comparison.

Around each center include its predecessor, the center itself and its
successor. Require all nine values legal and no larger than the original
coordinate. The three sizes flanking B and the average of those in the two
comparison triples have the same arithmetic mean. All three centers are
divisible by B/4. Both controls can be hardware or software boundaries.
Neither a common input tensor nor equal wall time is implied. These are
three equally spaced round numbers in a deliberately constructed menu.
The study cannot observe a candidate drawn uniformly over all legal inputs.
Do not infer that a change crossing a mathematical boundary crossed a CUDA
execution branch. Record actual launch names separately without inferring
a memory-system mechanism from timing.

[Construction](triplets_design.py) enumerates these nine-input sets.
Deduplicate within PR and retain the first generating origin in ascending
source order. A set with any descriptor existing in the primary source
grid or the perturbation study, or the recorded LightLLM grid for its
PR, goes to a separate *overlap* stratum. All other sets are *fresh*.
The novelty test covers only those input inventories. It does not rule
out related examples in other diagnostics or upstream projects. Retain
the [candidate ledger](triplets_candidates.csv), including rejected
proposals. Within PR and stratum use a seeded permutation per coordinate,
then visit available coordinates in randomized cycles. Select at most
eight sets per PR per stratum. Skip sets that would repeat any selected
descriptor, visiting fresh sets first. Numeric selection uses neither
screening outcomes nor knowledge of confirmed loss locations.

* [Primary frame](triplets_frame.csv) has 156 fresh sets and 1,404 inputs.
  All 17 original changes contribute eight fresh sets each. Four of the
  five paired LightLLM changes contribute 20 more. #1853 has no eligible
  fresh set. Keep its missing opportunity visible.
* The secondary overlap frame has 159 sets and 1,431 inputs on all 22
  changes, including 329 previously seen descriptors. Remeasure every
  input in the [fixed list](triplets_grid.csv). Do not substitute old
  measurements for repeated descriptors or count these as new PRs.
  The grids and orders are frozen before GPU work on the study.

## Execution

Follow the original operator-specific validation, compilation and timing
procedures. No compiler change, gradient, model fine-tuning or hardware
counters. Use slot 8617 for input draws, different across processes.
Inputs of different shapes need not have corresponding elements. Record
untimed preflights for every PR, then one screening process and two
confirmation processes per PR. Randomize PR order in each pass and all
inputs within a PR. Preflight failures block timing until addressed and
documented. Keep timed failures. An invalid input consumes its slot and
cannot confirm a regression.

Only the declared primary clocks contribute. Use a direct call for
llama.cpp and single graph replay on the other projects, with 31
interleaved paired CUDA-event blocks and a separate 256 MiB write per
arm. Keep the secondary clocks for audit. Charge the entire process-zero
input attempt with both clocks, or all three for LightLLM, same convention
as the original perturbation and LightLLM studies. This includes work
inside the input routine, excludes startup and the separate validation
and confirmation processes. Do not compare absolute costs across unlike
runners or treat replayed costs as predicted standalone CI latency.

## Decisions fixed before these measurements

1. Alarm at a valid process-zero median new/old ratio above 1.20.
   Confirm loss only if all passes are valid, both confirmation A/A
   checks pass and all four rank-11 lower bounds exceed 1.20. Each of
   two confirmation processes compares to both the old and duplicate
   old implementation. A/A requires a factor of 1.05 or absolute median
   gap below 2 µs. Confirm gains when all four rank-21 upper bounds fall
   below 1/1.10. Record ambiguous and unstable cells. Use separate
   sensitivities for an additional 2 µs loss floor and for joint ratio
   bounds at ranks 3 and 29 over 2,835 inputs, two confirmatory processes,
   two references, two tails and ratio or gap. This latter calculation
   allocates 0.05 over 45,360 sign tails assuming independent blocks.
2. Use the first alarming test as the review decision. Require that exact
   input to have a confirmed loss to count as a location. Retain alarms
   without confirmation, misses, no exposure, oracle coverage without
   stopping, tests started and cost. The primary budget is three.
   Secondary budgets are one and two. Replay the observed times in
   the designated order. No wall-clock truncation or fresh order claim.
3. Compare the B-centered triple with the symmetric control that selects
   a lower or upper triple with equal probability. Within any of these
   triples test the center, +1, then −1. Also show both controls individually,
   ascending and descending logical size, alternating extremes starting
   at the small end, and the existing path strategy prioritizing a new
   static stratum in that alternating order relative to all public strata.
   Break size ties by increasing slot for ascending order. Uniform orders
   sample without replacement over all nine inputs. Use exact expectations,
   including the probability of first hitting an unconfirmed input.
4. Each PR gets exactly one randomly chosen nine-input set within the
   specified stratum. Average over the available sets uniformly within
   each PR, then sum those expectations, one vote per PR. Report the
   number of PRs with any eligible set, any slowdown anywhere on these
   sets, and the expected number with a slowdown inside the randomly
   chosen set. Compare the opportunity given that set with the actual
   test policies. For the power and symmetric controls, also report
   how often their success indicators disagree on the matched set and
   the sign of each PR's difference. Report cases where the center
   gains and a neighbor loses, and the reverse, separately by center.
   Retain explicit PR identifiers for every positive case.
5. The estimates are conditional on a limited constructed workload
   design. The positive denominator can be small or zero. Preserve null
   findings. Equal counts need not have equal cost. A successful policy
   on this list alone cannot establish method superiority or expected
   performance on another device, future PR or real traffic.
