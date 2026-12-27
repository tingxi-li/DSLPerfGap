# M. Page-table amendment before timings

During the first preflight, 62 of the 125 KV insertion conditions
failed the byte and scale check. All 62 used a one-row table with more
than one page. The old and duplicate-old outputs failed. The new arm
passed. No other operator had an invalid first check. Keep the inputs
and original measurements of correctness in [attempts](attempts/lm_stride)
and the previous code in [provenance](provenance/lm_stride).

The original harness transposed a page-major table and called contiguous.
That preserves a singleton row stride of 1, although its logical shape is
1 × P. The [old fill launcher and kernel](https://github.com/InternLM/lmdeploy/blob/1a859f4c8a39d82e9f0a25f8c4d12835a660abe5/lmdeploy/pytorch/kernels/cuda/fill_kv_cache.py#L195-L202)
use the row stride as the width for clamping the page index. For one
row this maps each page to the first page. No runtime warning is needed
to detect the mismatch.

For the fill task use [the project's broadcast construction](https://github.com/InternLM/lmdeploy/blob/863ba7465d2384f6e1b67b586b1e55a8fbd705c1/tests/pytorch/kernel/test_fill_kv_cache.py#L99-L105).
Specify canonical row stride P and column stride 1. Leave decode, both
kernel versions, the complete grid, input values, strict exact check
and decision rules unchanged. The first smoke run has no measured
latencies and contributes no outcomes to any policy comparison. Rerun
all eight changes. Retain all failures under the revised specification.
This comparison of strides is a diagnostic only. It is not an
additional performance PR.

Also distinguish sampler metadata named first (number of draws landing
in the first block) and elapsed time for setup and the first check. The
first attempt at parsing the sampler records gave them the same key.
