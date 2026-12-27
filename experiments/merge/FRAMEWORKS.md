# Independent follow-up on two further frameworks

These measurements are separate from the fixed 174-change study and the
Torchvision and CCCL case studies. We sought more source-level forward
comparisons, particularly with developer-supplied examples, in two other
frameworks implementing some of the same operations. The projects were
selected after examining title searches. Some published effects, code and
the prior 174 measurements were visible. No timings of the new
comparisons on the test GPU were used to select them. Neither the selection
nor a local hash is a public preregistration.

## Sampling

Use two first-parent histories, pinned on December 26, 2026.

- [OneFlow](https://github.com/Oneflow-Inc/oneflow/tree/25c8978c1c8b1371ef6aa4187dae4495bd233c35),
  7,019 commits.
- [Paddle](https://github.com/PaddlePaddle/Paddle/tree/0a637b004dfe95408e4763180c0f7c489d779d97),
  40,710 commits.

Search commit subjects with both the optimization and operator regexes in
[the selector](framework_frame.py). This deliberately uses title text,
including English and Chinese strings. It can miss generic titles, e.g.
a spelling or an operator keyword outside those expressions. Keep all
114 matched commits in [the frame](framework_frame.csv), including
unrelated matches with no CUDA source or header change. The review window
starts in calendar year 2019. Require a numbered PR and a change to a
forward CUDA operator with an earlier callable path. Include a direct
fused forward path if there is a matching parent. Reject training-only
code, compiler changes, error handling, CPU or other devices, execution
plugins, missing parents, and unrelated uses of a matching word.
The exact decisions and reasons are in the ledger. #65711 includes two
named operators. Use only the first. #9518 is measured as LayerNorm.
An activation or reduction is in scope when callable independently on
forward data. We do not trace gradients.

The [metadata ledger](framework_records.csv) covers 50 PRs with direct
inspection, including ten exclusions. All 50 GitHub merge commits equal
the pinned first-parent observations. Use the parent of the *landed*
revision, not the PR's mutable base field. These differ in the Paddle
records. Source author numbers distinguish Git author strings inside a
repository only. They do not establish identity. Body hashes retain empty
bodies. Subject, diff and PR body inspection are separate from replaying
the historical development environment.

Freeze 40 attempts (12 and 28). Mark exceptions through the full pipeline.
Do not replace an unsuccessful comparison with another optimization.
#76890 was reverted by #77032. #77337 reintroduced a restricted set of
launchers. Show the first attempt and the later implementation separately
and collapse them in a sensitivity check. Do not count the reversal as an
independent optimization. Report shared operators and changes that borrow
code across projects. The 40 changes cannot be assumed independent draws.

## Rebuild the source screen

With git histories in MERGE_DATA/flowgpu and MERGE_DATA/paddlegpu,
from the project root run

~~~bash
python -m experiments.merge.framework_frame
~~~

The repository paths can be no-checkout clones. Each must contain the
pinned commit and ancestry. The optional --metadata folder holds public
PR JSON keyed by PR number, including the GitHub HTML URL as display_url.
Body hashes can change with edits. No full PR text is distributed.

Generated builds should read historical source from Git, keep device math
and launch rules intact, identify transformations needed for standalone
bindings and record source and binary digests. Measurements describe
selected CUDA forward paths on this environment. They need not reproduce
upstream CI, a complete framework, or a service. Preserve failed checks
and unsupported invocations. The original denominator, reported labels
and earlier policy choices remain unchanged.
