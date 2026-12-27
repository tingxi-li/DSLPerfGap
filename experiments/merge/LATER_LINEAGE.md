# PR snapshots and the 52 later mainline changes

This retrospective audit compares the source on four repositories.
The original measurement is always the first-parent landing versus its
actual parent. The alternate pair is the recorded PR tip versus its
unique merge base with that parent. The filing platform can label a
landed change closed. We retain the [recorded status](suite_heads.csv)
alongside the [actual landing](landing_sources.csv). Neither the tip nor
the landing proves which commit an author benchmarked. We did not
execute the alternate code on the GPU.

## Results

[Paired public evidence](REVIEW_EVIDENCE.md) requires a mapped,
unambiguous set of reported values and local numerical eligibility.
Each reported device and the local replay must pass the same gate. The
geometric mean speedup must reach 1.10 and no individual new/old ratio
may exceed 1.20. Changes with explicitly different comparators are also broken out.
For each row, read the two groups independently. The public comparison
can pass when the single development input fails.

| Source requirement | Total | Eligible | Development passes | With regression | Public passes | With regression |
|---|---:|---:|---:|---:|---:|---:|
| All actual landings | 52 | 50 | 39 | 10 | 9 | 3 |
| Primary file identical on both sides | 49 | 47 | 37 | 9 | 9 | 3 |
| All individually recorded files identical | 47 | 45 | 36 | 9 | 9 | 3 |
| Also require the entire ggml tree | 39 | 39 | 32 | 8 | 8 | 3 |
| Generated units where available, full ggml tree otherwise, original LMDeploy inputs | 40 | 40 | 33 | 8 | 8 | 3 |

The total and eligible columns describe the development test.
[All denominators, exclusions and workload counts](results/tables/later_lineage_panels.csv)
include separate public denominators. The 3 paired counterexamples are
unchanged across filters. They also survive excluding reported comparisons
against alternative implementations. The most conservative tree condition
drops all 9 llama.cpp changes, so its coverage is different. It removes
two development counterexamples, [llama.cpp #28713](https://github.com/ggml-org/llama.cpp/pull/28713)
and [PyTorch #151917](https://github.com/pytorch/pytorch/pull/151917).
These overlapping restrictions do not estimate a population rate.

## Source correspondence

For each change, use Git on the captured commit objects. Check the first
parent and compute the unique common ancestor. Shallow histories are
allowed only when none of the shallow boundaries are ancestors of either
history. Two merge bases equal the parent. The other 50 need a file check.
Reconcile build manifest SHA-256 digests with content and Git blob IDs.
Store 208 [source records](later_lineage_sources.csv) and the
[per-change comparison](results/tables/later_lineage_changes.csv).

- I uses the named llama.cpp CUDA translation unit, with the full ggml
  subtree as a separate stricter comparison. That directory contains
  code unrelated to the CUDA measurement. Its identity is sufficient
  for the tree check. A difference cannot establish a change to the
  timed path.
- J includes the ONNX Runtime CUDA source and every file read by its
  historical binding, even if the extractor reads only part of a header.
- K and L use the ATen forward sources and listed supplemental files.
- M compares the LMDeploy Triton module and recorded helper modules.
  Runtime inputs and linked packages remain controlled by their
  original protocol. This check does not reconstruct an entire installation.

Only three primary files differ, llama.cpp #33137 and PyTorch #151917
and #152380. Checking the individual input lists additionally removes
ONNX Runtime #7592 and #13641. For J, K and L, [140 extractions](later_lineage_bindings.csv)
check the generated CUDA unit and effective headers. All 70 measured
ones reproduce the pinned manifests. The change in #152380 is outside
the extracted comparison. The other three differing pairs proceed to
[fixed-compiler inspection](results/tables/later_lineage_compiled.csv).

## Compiler held constant

Recompile both measured units in a clean directory first and check
their host and device executable sections against the measured libraries.
For the three differing changes the temporal controls reproduce all 84
GPU text sections. Across both ONNX Runtime changes all 73 device sections
and host text sections also agree with the recorded PR pair.

For PyTorch #151917 the five old and six new GPU sections differ.
The recorded PR sources lack four lines around a shared atomic addition
call. The corresponding conditional selects an alternate path on other
targets. There is also a comment change. As a **post-hoc negative control**,
insert three blank lines before the first matching addition and one after
it in each PR unit. The token sequence is preserved. [Both host sections
and all 11 device sections](results/tables/later_lineage_lines.csv)
then reproduce the measured code. Line placement suffices to account
for the observed text differences in these builds. This does not establish
that a compiler change, device behavior or any particular runtime overhead
caused the measured regression. Keep #151917 excluded from the strict
source subset. The primary outcome retains the actual landing.

The [object](later_lineage_objects.csv), [section](later_lineage_sections.csv)
and [four-line control](later_lineage_padding.csv) digests reference
only the fixed SM80 environment. No hardware counters were used.

## Named llama.cpp translation units

For the 9 PRs also isolate the named CUDA operator. Include the additional
linked argsort fallback in both arms of #28713. Check the normalized
compiler-command digest against the existing manifest. Preserve the
original architecture, options and CCCL checkout. Match each measured
device section to executable code in the corresponding linked library.
Build each unit at the measured revision in a fresh object file as a
control. Compile that same unit again under the exact historical flags
against the alternate source tree extracted from Git. Do not rerun the
other snapshot's build system or execute the new objects.

All 419 measured sections across 20 objects are accounted for in the
linked libraries and in the clean rebuilds. Device text is identical in
16 objects, spanning both sides of 7 PRs. In particular, both Argmax
objects in #10441 match. All GPU sections in the TopK and argsort objects
of #28713 match too, although the argsort host text differs. #25929
and #33137 differ on the device. A code-section check cannot establish
the behavior of the complete host program. These diagnostics do not
relax the conservative exclusion in the table.

See [object digests](later_lineage_ggml.csv),
[device symbols](later_lineage_cuda.csv) and
[the comparison](results/tables/later_lineage_operators.csv).

## Reproduction

```bash
python -m experiments.merge.verify --jobs 4 --stage later_lineage
python -m unittest experiments.merge.test_later_lineage
```

Offline verification checks the historical inputs, compiler records,
exclusions and decisions. It consumes the archived hashes and does not
authenticate the remote repository by itself. To repeat collection, use
the original toolchain, measured library cache and repositories named
in [the landing audit](LANDING.md) with the [recorded PR heads](suite_heads.csv)
fetched. Each clone must include the recorded ancestors for mainline and
PR tips. For example `git fetch origin refs/pull/151917/head` retrieves
the PyTorch branch if the ref is still available. Use a fresh output
directory. The build checks consume the pinned source inventories, so
compare the recollected files before invoking them. CUDA compilation
and object inspection are performed on the CPU. There are no timing or
inference runs.

```bash
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=""
python -m experiments.merge.later_lineage --clones "$MERGE_DATA" \
  --collect "$out/later_lineage_sources.csv" --units "$out/later_lineage_bindings.csv"
cmp "$out/later_lineage_sources.csv" experiments/merge/later_lineage_sources.csv
cmp "$out/later_lineage_bindings.csv" experiments/merge/later_lineage_bindings.csv
python -m experiments.merge.later_lineage_text --clones "$MERGE_DATA" --collect "$out"
python -m experiments.merge.later_lineage_ggml --collect "$out"
```

Compare section hashes and matched symbol counts. An ELF file also
contains non-code data that can change on a clean rebuild. The
[OneFlow and Paddle investigation](FW_LINEAGE.md) uses the same source
question with different extraction and eligibility rules.
