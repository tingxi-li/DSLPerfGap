# Evidence for a change and for a test

This is a **post hoc**, single-reader annotation. Use it to qualify claims
about external validity. No workload or result has been changed as a result.
The occurrence of a merge, a timing in a PR body, a CI run and passage of a
new A100 gate are four distinct observations.

## Identity and denominators

The unit in each experiment is a merged PR, with inputs nested inside the
comparison. The ledger identifies the upstream repository and PR by canonical
URL. The task for cuML #5187 uses a repository alias. See merges.csv for
the canonical GitHub record. In the release cohort (A), the kernels compared
are the extractions in COHORT.md. In B through F the Git columns identify
source revisions. See each design for the exact interfaces retained.
The GitHub base SHA is not a substitute for the parent tested.

| Source | Records | Role |
|---|---:|---|
| A | 60 | 35 newly measured, 17 pilot reruns, 8 short lists |
| B | 34 | FlagGems history including withdrawals and unsupported tasks |
| C | 6 | FlashInfer dispatch |
| D | 14 | vLLM and SGLang attention history |
| E | 6 | Five additional CUDA changes and one fidelity check of vLLM #20331 from A |
| F | 3 | Additional projects, FLA and bitsandbytes |
| Additional | 5 | Mechanism or model comparisons only |

A through F give **122 distinct URLs**. Including follow-ups gives 127.
Neither number is a denominator for estimating risk. No pooling across
purposive frames, time periods, devices, extraction methods or different
test grids. Multiple PRs can have a common author, kernel or dependency.
The [release change](https://github.com/NVIDIA/TensorRT-LLM/pull/7068)
describes itself as a cherry-pick of [#6818](https://github.com/NVIDIA/TensorRT-LLM/pull/6818).
The two released tasks use different former implementations. Keep both
in the release result to preserve the specified frame. Report sensitivity
in evidence_counts.csv after removing the release copy, both, and both
plus the close routing change #4955. Other relevant dependencies include
the activation changes in C, the interrelated attention PRs in D, the two
pairs in E, the Boolean reductions in B and consecutive FLA changes in F.
A model, context or graph measurement of an existing PR never adds a PR.

## Evidence from PR bodies

For all 122 PRs in A–F, read the Markdown body through GitHub on 2026-12-24.
Use the body snapshot, which may have been edited **after** merge. The target
is a numerical comparison in the text with a previous, main or explicitly
replaced path, including comparisons on a named subset of the PR. Count a
reported comparison irrespective of effect size, direction or whether the
published data can be fully reproduced. This is evidence of *reporting*.
An effect attributed to a PR can include other changes in the patch. In
particular, an inference throughput gain does not establish kernel latency.
Consider only inference or forward timings.

claims.csv stores the canonical URL, hash of the body with carriage returns
removed, 1-based line landmarks, short original coding notes, and two fields.
Line landmarks point to examples and may include nearby code. They are not
an exhaustive span annotation. No job logs or full PR bodies are bundled.

* **level** is op for operator, kernel or local pipeline, model for model,
  request or serving, and both when both levels occur. Count a speedup over
  a replaced framework path when the replacement is named. Record other
  for e.g. an unrelated reference, memory figures, only one revision or
  unclear quantitative baseline. Use display for qualitative, linked or
  image-based performance discussion without a codeable numerical comparison.
  A dash means no such comparison identified in the text. These last
  three are pooled as unknown. They never imply a project did no tests.
* **basis** is pair if measured levels for both versions occur in the text
  (at least one level suffices for a PR with multiple comparisons),
  normalized for before and after measured relative to a reference, and
  gain for relative statements or factors only. A dash means unknown.
  No threshold is imposed here. For example, an explicit null result on
  a control is eligible. The narrow subset uses pair only.
* Do not follow external links, OCR screenshots, infer timings from the
  title or substitute reviewer discussion for the body in this coding.
  The selection of actual workloads in the separate experiments used
  other evidence too. Consequently the table or dimensions flag is a
  different variable. In particular [#17305](https://github.com/sgl-project/sglang/pull/17305)
  has model timings and a kernel table with other baselines. See BINDING.md
  for its callback audit. [#588](https://github.com/flashinfer-ai/flashinfer/pull/588)
  points to another issue for previous numbers. That matching exercise
  is in APPEND.md. [#12859](https://github.com/flagos-ai/FlagGems/pull/12859)
  benchmarks against torch. The controlled historical contrast is different.
* A second coder would be needed to estimate coding agreement. No absence
  or quality ranking should be inferred. Check the source links and hashes
  when reusing this table. Direct input to `ledger --bodies FILE` is a JSON
  mapping from the canonical URLs to objects with a raw `body` field.
  Body hashes are checked independently against binding_scan.csv in the
  default offline analysis. This verifies joins, not human judgement.

## Discussion and CI

Selected comments are purposive examples, with URLs, time of creation and
where available last edit, and digest in discussion.csv. All cited comments
predate their respective merges. They are useful for scoping hypotheses.

* [Question about DeepSeek](https://github.com/NVIDIA/TensorRT-LLM/pull/6818#issuecomment-3204177074)
  and [reply](https://github.com/NVIDIA/TensorRT-LLM/pull/6818#issuecomment-3204528379).
  A customer example on TRT is different from the extracted PyTorch path.
* [Pipeline notice](https://github.com/flashinfer-ai/flashinfer/pull/2752#issuecomment-4057703581)
  and [review](https://github.com/flashinfer-ai/flashinfer/pull/2752#pullrequestreview-3946860087).
  A timeout, rerun and approval cannot establish which perf check was passed.
* [INT4 scope](https://github.com/vllm-project/vllm/pull/13321#discussion_r1975664260)
  and [MI300X V0 comparison](https://github.com/vllm-project/vllm/pull/16828#issuecomment-2816052529).
  Match data type and distinguish the backend when interpreting comparisons.
* [Review of assignment counts](https://github.com/vllm-project/vllm/pull/29354#pullrequestreview-3536202706),
  [factor four](https://github.com/vllm-project/vllm/pull/29354#discussion_r2586387793)
  and [request for a test](https://github.com/vllm-project/vllm/pull/29354#issuecomment-3665282266).
  [The subsequent PR](https://github.com/vllm-project/vllm/pull/39016#issuecomment-4189435510)
  discusses the average per expert. ROUTING.md fixes this mean and varies
  concentration. ROUTED_MODELS.md and TRACE.md test external inputs.

The CI columns are joined only for A–E. See CI.md for the query and
FIELD.md for what could be established from selected jobs. Workflow names
and PR titles are not treated as tests.

## Outputs

Run `python -m experiments.merge.ledger` after recomputing A–E and
`python -m experiments.merge.ledger --replica` after recomputing F.
changes.csv contains one row per canonical URL. evidence.csv joins each
arm's numerical results. In evidence_counts.csv the condition for a confirmed
case includes eligibility and admission. The same rule applies to the counts
of held inputs. repeated means the screening condition on all three passes,
with the full gate used for E. Numeric_pair_table is the intersection with
the predeclared release dimension flag. For F the result on all five NF4
dimensions and remaining inputs is in replication/nf4_grid.csv.
