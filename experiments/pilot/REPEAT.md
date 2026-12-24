# Token values and compilation inside an event interval

This diagnostic follows the first static run of vLLM PR 14930. On the
256-request development input the static comparator has several orders of
magnitude more elapsed time than the default one. Generated code for a
copy has no input pointer and contains token values. Check whether this
affects steady-state comparisons.

Retain the original data, including all long intervals. For each static
development call, regenerate its pinned Python list on CUDA, find a
matching output-only program in the Inductor cache, and decode all 768
outputs from the literals and selects. Save just the relevant function
body with the list. Presence in a shared cache alone does not establish
when the function was generated or how long it ran.

Repeat the static development test twice per original round in new
processes on the same machine, retaining the disk caches used for the
static runs. In one process regenerate the original sequence of 24 inputs
with the same seeds. In the other, reset the generator to the first seed
before each input. Both processes generate fresh tensors outside the
timers and use the same three warmups and 21 randomized blocks. Keep the
original order within every block. Repeat first in rounds 0 and 2 and
change the values first in round 1. Record compilation metrics between
calls, outside each timed interval. Verify each list against the archived
inputs and check that all outputs satisfy the original tolerance.

Compare the number of timed blocks with a recorded graph compilation and
the median event time per implementation. Also report the original
varying-input intervals. Changing the generator seed changes token
values and the corresponding logits together. The repeated-value arm is
an intervention, not an alternative estimate of serving performance.
Neither arm changes the original decisions. A CUDA event interval can
include an idle GPU waiting for the host to submit work. Do not interpret
a ratio dominated by host compilation as a kernel speedup.
