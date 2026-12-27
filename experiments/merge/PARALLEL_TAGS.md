# Reading the two meanings of inner

The initial [reader](provenance/parallel_inner/parallel_report.py) stopped
before creating any result table. It expected every record in a block to
contain the same tensor dimensions under the same field names. In the
timing records the shared [sampler](../pilot/common.py) writes the call
count per timed sample to `inner`, overriding the session tag. Every
timed sample here contains one call. Other records retain `inner` as
the product of dimensions after the reduction axis.

Across each of the three files, this affected the initial assertion for
62 timing records of width 256 and 59 of width 128. The corrected
[reader](parallel_report.py) requires the repetition count to be one in
every timing record and checks every other design field on those records.
It also requires the original tensor width on every numerical check,
launch plan, input draw and placement layout. The summary uses the width
from the cross-checked design. Inputs, timings, pairing, plans and
thresholds in [the original protocol](PARALLEL.md) are unchanged.
