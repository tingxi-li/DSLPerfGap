# Same full replacement across two workloads in the same model

A descriptive extension of [the matched panels](TRANSFER.md) and
[the later panel](LATER_TRANSFER.md). The effect of **changing the
workload** is a separate question from changing how many sites use the
optimized code on one workload. The three original changes with both a
gain and a loss were already known, as were screens in the later study
and the choice of the four mixed forward experiments. This is a census
of comparable pairs in those panels, not a prospective holdout claim.

1. Take the [12-PR view](VIEWS.md) and the additional eight PRs
   separately. Use all-replaced vs all-old on each setting, and match
   two settings only within the same PR, implementation, model, dtype,
   placement and assigned timing method. Hold operator, graph placement
   and layout fixed. Include the alternate score precision extension
   with the original score panel within the same dtype. Flag pairs that
   cross the two collections. Do not compare a sparse decoder with a
   dense encoder or two different checkpoints. An inference setting
   can be a decoder scoring pass or an adapted model as described in the
   original protocols.
2. Vary one recorded workload coordinate at a time. Include batch (or
   disjoint graph replicas), image size as one square-edge parameter,
   diagnostic crop width at fixed height, prefill length, number of
   tokens including history at a fixed query length, query length at
   a fixed total, and explicit Top-P. Varying query length changes the
   history and may change the branch. A complete prefill trace can be
   compared with a chunk at its same total. Keep cached and prompt
   panels separate when their corpus or deployment contracts differ.
   Full inputs with two independent shape changes do not form an edge.
   Workload levels may use different input values. These contrasts are
   descriptive, not single-instruction causal interventions.
3. In each such group sort the entire *planned* list, before ruling out
   any setting. Compare neighboring levels first, then all possible
   pairs within the group as a sensitivity check. A failed middle
   point never makes its two neighbors adjacent. Neighbors can be
   widely spaced, so record literal one-unit changes separately.
   A line requires at least two planned levels. Keep all unpaired
   deployment settings visible in the node table.
4. Require both settings eligible for all three matched scopes at the
   original stability and numerical gates. Record missing, unstable
   and bypass reasons. Also repeat with just active valid stable full
   forwards. Define a reversal by opposite material directions at ±1%
   under the two denominators and both confirmations. Repeat at ±2%.
   Inside and unresolved are distinct. An extra simulation asks if the
   first-process all-replaced time is at most 1/1.10× the old time at one
   end while the other end has a confirmed loss. Record separately
   whether the screened gain itself confirms. This simulation does not
   change RQ1 membership.
5. Report counts of *distinct PR URLs*, settings and pairs. Edges share
   workloads and models, and the same change can have several lines.
   The four selected pairs in [U](MIX.md) and [U2](MIX_DECODE.md) have
   separate new-input measurements. The other pairs have no such claim.
   No prevalence, serving latency, production frequencies or independent
   edge significance tests follow from this comparison.
