# M2e sensitivity to the numerical tolerance

Defined after observing the first two processes of [M2e](DECODE_HEADS.md).
All geometry interventions satisfied the original gate through process
one. At length 256, some padded heads did not project **exactly** onto
the original output in two confirming requests. This supplement retains
the earlier estimates and gates. It checks the size of B, the first-stage
minus second-stage cost, before and after restricting comparisons to
exact results. Hold H at 16 and compare the two widths 64 and 128 at
each fixed KV head count and layout.

* Count output equality and SHA-256 equality separately. Always use the
  original request and source identifiers for each result. Never select
  arms, width, layout or jobs based on their individual numerical or
  timing behavior.
* Strong restriction. Keep the width contrast only if both widths
  project exactly on all 15 requests. Do not change the estimate.
* Sensitivity. Within each length keep only the intersection of
  **all fourteen** configurations with exact numerical projection on
  a request, separately in each process. Require three or more such
  requests in every process. For those same inputs recalculate B and
  paired B changes using the original within-sweep differences. Recheck
  duplicate drift on that subset and also require original stability.
  Preserve the original min/max confirmation rule. Record the size of
  the shift in estimate. A range excluding zero in all requests trivially
  excludes zero in any nonempty subset, so subset agreement in direction
  alone gives no new evidence. There is no rounding technique selected
  here and no replacement benchmark.
