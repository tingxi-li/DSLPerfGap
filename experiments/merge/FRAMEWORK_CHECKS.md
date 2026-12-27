# Commissioning the additional framework bindings

No elapsed kernel samples were collected in these checks. Every attempt
used seed index 3. The 900 descriptors and gates in the grid protocol
stay fixed. Smoke logs are in [attempts](attempts) and superseded sources
are in [provenance](provenance). A few interrupted JSON streams end
before the normal terminator. These observations describe the standalone
bindings running on this GPU.

1. In [the first pass](attempts/fwfirst), reading a cuDNN graph node
   through the runtime API returned 98. Switch to the same driver metadata
   API as in [the earlier tests](GRAPH_DRIVER.md). A separate normalization
   process stopped on an unlaunchable configuration. Record synchronous
   launch refusals for every arm before any timing. Stop on unrecognized
   errors or on a poisoned context.
2. In [the next pass](attempts/fwdriver), #46535 at FP16, 32 rows and
   width 100001 returned a device misaligned address error. The cleanup
   assertion from cuDNN was secondary. Source inspection found unconditional
   accesses through a 16-byte aligned vector at each row's own base in
   the new matrix path. Guard that path on both precisions whenever the
   second row's address fails the alignment contract. Check the old
   bindings separately. Keep both affected records invalid, with distinct
   row strides of 200002 and 400004 bytes. Only the first case was seen to
   fault. The other is rejected by the same alignment check. The single-row
   case at the same width and all aligned examples stay on the list.
3. The CUDA half alias does not inherit Paddle's specialization for
   numeric limits. First bind the sentinel in the padded lanes to the
   documented infinity value. [Two supplemental FP16 comparisons](attempts/fwlimits)
   in #38992 still failed. The conversion functor also checks a type
   parameter named Tx for infinity, so this affects exact zero inputs.
   Reproduce Paddle's 0x7c00 value at every T, Tx and Ty use of infinity in
   these templates. This is a binding correction, separate from PR effects.
   Audited the other type-dependent constants. Add a diagnostic on probability
   Softmax, checking both row mass and relative L2 within .002. Retain the
   protocol's primary elementwise test.
4. Repeat all 900 cases with the corrected bindings. Verify all driver
   traces, invocation parameters, guards, output checks and the failure
   ledger with [the CPU reader](framework_check.py). The [complete pass](attempts/fwready)
   has five invalid configurations. In addition to the two alignment
   records, #43226's width 2048 produced incorrect means, variances and
   normalized values in both versions at both tested batch sizes.
   #65711 returned CUDA error 1 in both versions at width 32768 in FP32.
   Its launch requests 131072 bytes of dynamic shared memory without a
   matching opt-in on this path. No alternate launch is substituted.
   Twenty-six valid cases use an inverse standard deviation auxiliary
   buffer on at least one side. Actual graph names identify the fast V2
   path on those sides. The ordinary variance sensitivity keeps them
   separate.

Before collecting primary samples, fix the additional reporting details.
The simultaneous sensitivity uses a family of 900 inputs, two timers,
two old denominators, two confirmations and three one-sided comparisons
(loss, gain and absolute increment). Use 31 paired blocks. For the
count policies report budgets 1, 2, 3, 5, 8 and 16. Charge the observed
dispatch policy for all held-input setup and correctness checks before
paying for timings on selected inputs. Also show the extra cost relative
to the static ordering on the same inputs. The end-to-end timing of an
actual CI job is a different quantity.
