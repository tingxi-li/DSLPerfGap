# U3. Check the failed probability reference in the mixed panel

One Qwen2.5 batch in the U preflight failed the primary numerical
comparison at Top-P 0.8. Both historical assignments and the duplicate
differed from the sorted reference at one support position. The first
timed run reproduced the log. Keep every original decision. This is
a separate untimed diagnostic of the reference and data on the same
fixed stack. No new PR, valid setting, throughput or performance label.

Replay all 1,536 GovReport windows at batch 16 by their recorded slot
assignments across three processes. Use the original decode and
renormalization graphs. Compare their logits after poisoning the outputs
with the eager call and the output probabilities with separate direct
calls to both original implementations. At 0.8 check the batch summaries
against the six saved before/after observations and the last outputs.
Record disagreements even if the active support is identical.

On the resulting FP32 softmax probabilities compare four choices of
support. The original CUDA reference sorts the FP32 rows, constructs
the FP32 cumulative sum and retains every item at or above the first
value for which that cumulative sum reaches the supplied binary32 p.
Both original kernels are evaluated independently. For the fourth
comparison keep the same binary32 probabilities, inclusive tie rule and
threshold but sum the relevant sorted prefix as **integers**. Multiply
by 2^52 and check that every included input becomes a positive integer.
Check bounds on the cumulative sum, the crossing inequality and the
extent of the equal-probability group. Record how the result would
change if the cutoff itself were rational 4/5. This checks one source
of numerical sensitivity without treating any new oracle as the gate.

Repeat with p moved one, two and four neighboring binary32 values
in either direction. Include a reversal of the vocabulary ordering
on every row at every threshold. Undo the permutation when checking
outputs. The order control preserves the values, threshold and tie
groups. Count support differences per row and distinct windows, with
separate totals for the original inputs. Neither the additional
thresholds nor the permutations enter the mixed estimate.
