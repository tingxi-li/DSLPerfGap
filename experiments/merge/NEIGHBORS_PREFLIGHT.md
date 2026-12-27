# Correction to one proposed minimum width before timing

The first complete untimed preflight in [NEIGHBORS](NEIGHBORS.md) on the
A100 finished with one binding failure, on Paddle #40941. Input 6 was
the shared lower-width target of three origins with k = 5,000. Width
5,001 gives a nonempty complement but violates the historical extracted
branch. Both parent and merge of #40941 and #45312 require k < 0.75 n
when n >= 128 in [framework_paddle.py](framework_paddle.py). The error
code −900 comes from the binding's guard. This is a limitation of the
replay, not evidence of upstream failure. No timed neighbor run had begun.

The valid minimum for k = 5,000 is floor(4k/3) + 1 = 6,667. Enforce the
guard in both width and k proposals. There is one change in the grid
(#40941 index 6), the three corresponding minimum proposals and one
logical size in the order file. All order indices, all public and unit
edits, the entire public-first schedule, original edit counts and
overlap counts are unchanged. The 16 successful preflights keep their
original inputs, which match the final grid. Rerun the entire #40941
preflight on the corrected grid. No changes to the wrapper, comparison,
timing, decisions, seeds or execution paths are made.

[Original files and hashes](provenance/neighbors_preflight_v1/),
[failed preflight](attempts/neighbors_guard/preflight.log) and its
[partial log](attempts/neighbors_guard/40941-3.jsonl.gz) are retained.
The original files may have other dependencies in the main study folder.
