# A screening alert on the scale-layout conversion

The ordered experiment's pair 62 (PyTorch AO PR 2894) flagged an input
that was negative under the original ordering. This follow-up was chosen
after seeing that alert. All primary labels and deadline accounting stay
unchanged.

Keep the original development case (index 4, 16 groups of 8192 by 160)
and the flagged case (index 0, one group of 8192 by 160). The first arm
runs those two cases consecutively. Insert one additional case (index 5,
one group of 5120 by 256) in the other arm. The intervening case has the
same number of scale bytes as the flagged one. This compares the two
prefixes of the random3 and few_rows policies. Use three new seeds and a
new process and empty local compilation directories for each prefix and
seed. Keep the input seeds and randomized execution order identical within
each common workload and round. Measure all cases with the original
21 paired blocks and ten numerical checks, including the default compiler.
Record compiler metrics after each input. Count records with a graph input
count, including zero. The compiler may also report non-graph events.

Finally capture the three implementations of index 0 on the same fresh
input. Require byte-for-byte equality with the direct implementation.
Measure 31 interleaved blocks after touching the scratch buffer, with one
graph replay per timing. Separately average 32 consecutive graph replays
after one unmeasured replay. This last setting reduces timestamp
quantization but also reuses the same input and warm cache. It does not
replace the original latency definition. Check for new compilation during
capture or replay. Report the same median paired ratios and bootstrap
intervals as in the original test. For each prefix compare run 0 with the
alarm threshold and apply the original confirmation criterion to runs 1
and 2. No pooling between arms, no change to the other workloads.
