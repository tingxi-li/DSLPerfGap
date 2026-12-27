# Does the stock TOP_K timer include steady graph reuse?

This diagnostic was designed after reading both launcher results and the
first two of three full-binary measurements of
[llama.cpp #28713](https://github.com/ggml-org/llama.cpp/pull/28713).
The [capacity](https://github.com/ggml-org/llama.cpp/blob/71ad0590f4808b6202f9213d166913858c73b1bc/tests/test-backend-ops.cpp#L1575)
determines how many identical operations fit in one submission. Before
timing, the [test](https://github.com/ggml-org/llama.cpp/blob/71ad0590f4808b6202f9213d166913858c73b1bc/tests/test-backend-ops.cpp#L1629-L1705)
runs one operation and *then* expands to a possibly much larger graph.
The [backend](https://github.com/ggml-org/llama.cpp/blob/71ad0590f4808b6202f9213d166913858c73b1bc/ggml/src/ggml-cuda/ggml-cuda.cu#L4555-L4595)
may need to warm up again. Compare the original stopping point with five
additional submissions on the **same graph after this point**. Expect a
higher fraction of time with no stable replay for high capacities.

* Select all five non-repeated tuples with r > 1.20 in the first pass of
  the stock runner among the 42 distinct inputs (520 × 128, 1000 × 128,
  2048 × 2, 3000 × 48 and 4096 × 32, all k=16). Add two other row counts
  for 2048 columns (128 and 512), plus the single-row sampling anchor
  151936 with k=40. These are deliberately chosen based on the observed
  results and are not new hold-out claims or prevalence estimates.
* Use one executable per source revision linked against the same static
  libraries from the TOPK study. Start a fresh process per tuple,
  capacity and revision. Select 1024 and 8192 at runtime. Seed the existing
  generator identically for both revisions and capacities in a given pass.
  Keep a fingerprint of each initial tensor row. Require agreement.
* Include a forwarding wrapper on the host API entries cudaGraphLaunch and
  cudaStreamBeginCapture in the existing statically linked backends. Read
  the call counts before and after each timed submission. Preserve the
  synchronized timer, output units, operation duplication, initialization,
  graph capture and project stopping rule. Write diagnostics outside the
  timer. Neither tracing nor counters on the GPU. An invocation that starts
  capture and launches is assigned entirely to the capture group, which
  also includes execution. Do not call all of that time graph overhead.
  Other categories are launch without capture (reuse) or neither (direct).
  Distinguish unsupported mixtures.
* Compare old to new in each pass for the stock time window and for five
  subsequent submissions. Use the project arithmetic mean over all
  repetitions for both. Observe actual operation counts. Check if all
  subsequent submissions reuse the graph. Rotate side order and randomize
  tuple and capacity order. Keep three matched passes, show every ratio
  and apply the same three-pass 1.20 consistency rule. No significance or
  independent-PR claim. Keep this timing diagnosis separate from the
  original project's uninstrumented checks and performance results.
