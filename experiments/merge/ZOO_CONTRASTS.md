# J3c. Paired T5 length and batch contrasts

The endpoints, triples and equal-output controls were specified in
[the deployment design](ZOO_REPLAY.md). We added this estimator after
partial inspection of process 0, before processes 1 and 2. These are
secondary contrasts within one model and change, with the same data as
the deployment panel. They provide no additional independent PR evidence.

1. For each decoder request calculate the median paired change in microseconds
   across the 21 randomized blocks, separately for the merge, repair and
   old/old comparison. The baseline is always the pre-merge implementation.
   Within each matched request subtract this change at the neighbor from
   the change at the power of two. Compare 511 and 513 separately against
   512 and 1023 and 1025 separately against 1024. Both batch sizes use the
   same request IDs within a contrast, the same encoder suffix origin and
   decoder prefix origin. The two token windows grow together. This tests
   a change in the code penalty, not the time to score an extra token.
2. For equal output count use the penalty at B4 length T minus that at B1
   length 2T for T of 128, 256, 512 and 1024. The first document is shared.
   The three additional documents and the rest of the decoder can have
   different costs. This matches the total output of Tile and does not
   match the total work of the model.
3. Also report the change in the percentage penalty (percentage points),
   and the difference between the model and the two local projections.
   The local input is the same across requests at that size. Never use
   the seven requests as seven replications of that local cost.
4. Use exact median percentiles over the seven matched requests within each
   process. Report the mean of the two later medians and the envelope of
   their limits. Require the median per-request maximum absolute old/old
   drift at the two lengths to be under 1% for both processes. Use direction
   only if both intervals exclude zero on the same side. For sensitivity
   give a two-sided sign test with ties against either sign and Bonferroni
   over all 36 contrasts on the 14 held requests. This test supposes
   independent requests conditional on the environment. Shared process
   effects could violate that assumption. It cannot replace the two-run
   rule or justify inference across models, providers or hardware.
