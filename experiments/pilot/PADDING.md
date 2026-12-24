# Whole padded outputs on a 40 GiB device

This selected follow-up was prompted by a memory failure on FlashInfer
PR 1025, workload bs47_len8011_d4096 in round zero of the extension.
Keep that attempt and the remaining extension rounds as measured. Do
not replace any primary, extension or policy record with these results.

Run the same unmodified source, compiled baseline and Triton target. Use
the same first workload as in the extension, then the failing case. Keep
all workload dimensions, output allocations, timers and 21 pairs. Outside
the events, validate all elements of both returned tensors with the
original checker in chunks of at most 8,192 rows. Also require exact
agreement in shape, dtype and every value. Check for aliasing between
the full outputs before slicing. This changes the peak temporary memory
needed for verification, not the timed work. Use three fresh processes
and seeds. Keep the original compiled comparator. Require two independent
lower bounds above 1.20 on this case to record a supplemental regression.
