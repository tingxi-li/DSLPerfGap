# What was actually tested?

Snapshot of public evidence collected on 2026-12-24. The frame is the union
of attempted PRs in COHORT, HISTORY, DISPATCH, LINEAGE and NATIVE. There
are 119 distinct URLs (one repeated vLLM change). Check merged identities
against the stored first parents or extraction metadata. Use the PR head
SHA, event pull_request and up to 100 associated GitHub Actions runs. For
workflows with names matching unit-test, PR Test, NVIDIA GPU or PR # at the
start, look up the first job page of the latest attempt if its conclusion
is success or failure. Identify job names indicating a benchmark and record
job links. The action inventory is a frozen observation, not a census of CI.
It excludes other services, events, branches, private or missing data and
some reruns. Job conclusions do not prove enforcement of any speed threshold,
which cases ran, or which results were visible to reviewers before merge.

## SGLang #25775

The job inventory prompted this post-hoc audit. The Git comparison has
already passed the correctness probe on different inputs in NATIVE.md.
No speed measurements for this pair in the CI experiment were available.
One real change, no additional PRs. See [benchmark job](https://github.com/sgl-project/sglang/actions/runs/26234287215/job/77430720186),
[recorded workflow](https://github.com/sgl-project/sglang/blob/e27d4fb70f33d6a86533a5dc3e14114c480b4d2f/.github/workflows/pr-test-sgl-kernel.yml#L68-L113),
[benchmark](https://github.com/sgl-project/sglang/blob/e27d4fb70f33d6a86533a5dc3e14114c480b4d2f/sgl-kernel/benchmark/bench_moe_topk_softmax.py#L139-L220)
and [unit tests](https://github.com/sgl-project/sglang/blob/e27d4fb70f33d6a86533a5dc3e14114c480b4d2f/sgl-kernel/tests/test_moe_topk_softmax.py).
The workflow sets SGLANG_IS_IN_CI and permits individual benchmark errors.
The performance script on that mode uses 32 experts, top-2, 128 tokens.
The separate correctness tests include the new 512-expert configuration.
There is no claim that this was the only way developers evaluated the PR.
The PR explicitly reports separate performance results on 512 experts.

* Run the benchmark's FP32 normal logits, SGLang call and Triton timer on
  all 240 tuples in the merged performance script, including the CI row.
  Use the official default argument values. Supply each version via a thin
  binding, with new output allocation as in the merging benchmark. Check
  against the parent revision and a PyTorch reference. Report the benchmark
  timer (quantiles .5, .2, .8) separately from 31 paired graph measurements,
  repeated and evicted. One input per tuple per pass, three fresh processes.
* Verify nonincreasing selected weights against the FP32 softmax top-k
  (1e-4 relative and absolute), valid distinct expert IDs and the probabilities
  at the chosen IDs. Also require integer equality across versions, record
  differences from PyTorch including ties. Retain all failures. Compare
  additional graph snapshots using runtime node types to count actual
  captured kernel nodes. No timing inference from job names or node counts.
* Compare the CI and complete-grid medians, and report separately the 40
  tuples exercising the new branch versus 200 negative controls. Require
  >20% losses or >10% speedups on both confirmation rounds as in COHORT.
  Use the same per-input test. Do not combine the 240 grid with NATIVE.
  Local replication controls the vendor, compiler and hardware. It cannot
  recover the timings or precise environment of a historical CI run.
