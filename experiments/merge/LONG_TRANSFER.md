# Can a repeated attention call predict the 8K forward?

Secondary analysis after all three local processes and the first completed
model (Qwen2.5-3B). Those data motivated this check. This is a descriptive
extension of [SITES](SITES.md) to [LONG](LONG.md). It is not validation
on unseen changes. Do not pool it with estimates from other samples.

Use all ten contrasts for each model, including an A/A pair. Distinguish
actual first-parent edits, the bounded loop control and the other sampled
file states. Use **only process zero** to form two predictions.

* Transfer the isolated time ratio minus one directly.
* Multiply the paired median extra time of one invocation by the number
  of layers and divide by the baseline full-forward median in process
  zero. This baseline uses the denominator executable of that contrast.
  Keep the implied original time share, even when it exceeds one.

The operator has synthetic inputs with matched full-prompt geometry.
Each local invocation includes the cache update plus attention.
The complete forward has one such invocation per layer and includes other
work. The layer counts come from the raw log for the matching model.
This is a time accounting approximation. Input values, tensor addresses,
cache state, timing preparation and layer context can differ. Do not
interpret the synthetic time share as profiled activity or utilization.

Require the local and model process-zero validation and drift gates in
LONG and full two-process confirmation checks. Keep failures visible.
Compare predictions to the mean of the two confirming per-process model
ratios and their conservative interval envelope. Report errors in
percentage points, absolute timing effects in microseconds, and the
1% decisions from LONG. Show each confirming request separately for
inspection. Document folds share source material across the three
models, and their tokenizers can differ. No request or layer is
counted as another PR. Contrast-level performance intervals do not
supply uncertainty over new PRs.
