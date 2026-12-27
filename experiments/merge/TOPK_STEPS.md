# A source-level check of list refills in Paddle #45312

Post hoc explanation of the two large widths in [the specialization
test](TOPK_SWITCH.md). Use the measured FP32 permutations and k from
1 through 9 with block width 512. No separate GPU data. Use the merged
source's KeMatrixTopK, ThreadGetTopK, GetTopK and BlockReduce logic to
count passes in a simple selection model. The specialization comparison
in the measured binary directly changes the thread-list capacity.
This simulation helps interpret the timing pattern but does not separate
every effect of the C++ specialization.

A thread starts with its best min(k,capacity) elements in a stripe and
the block selects one winner per output. All top indices are in the
last 256 elements. They therefore belong to distinct threads. Verify
this and the digests of the full vectors and ordered outputs. With a
one-element list, each chosen thread needs another stripe scan to fill
its head before the next selection, except after the last output. A
list of five never empties for these k, even if k exceeds five, because
no thread supplies a second winner. The script extracts the winning
heads, replenishes them and checks every choice. It also counts accepted
list admissions on the initial pass in each thread and records the
number of candidate visits in the modeled extra passes.

These are counts in an algorithmic model. They are not hardware
performance counters, estimates of cache misses or dynamic instruction
counts. Rescans alone do not predict the response. In particular at
k of one there is no rescan and the two compiled capacities can still
have different latency. Inference is limited to these distinct,
structured inputs. The script asserts the conditions, failing on
vectors that violate them.
