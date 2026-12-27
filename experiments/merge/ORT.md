# J. ONNX Runtime CUDA tensor operations

A prospectively timed replication designed after seeing A–I. The operator
families here are centered on indexing and shape transforms. No numbers
on this A100 were known for these implementations during selection. The
frame, change ledger and implementation on the measuring path are frozen
separately from earlier cohorts. The PR discussions and reported timings
were visible. Do not pool the sample, treat changes along the same
lineage as independent evidence, or use these interventions to modify
the original A or B results.

## Selection

We looked for additional merged CUDA optimization PRs in another inference
engine and inspected GitHub titles in
[ONNX Runtime](https://github.com/microsoft/onnxruntime). We then chose a
bounded file-history study using the established native execution provider
at [release v1.17.0](https://github.com/microsoft/onnxruntime/tree/5f0b62cde54f59bdeac7978c9f9c12d0a4bc56db/onnxruntime/core/providers/cuda/tensor).
Reconstruct with **python -m experiments.merge.ort_frame**. The 104
first-parent changes touching a CUDA translation unit in that directory,
no follow, yield 26 performance-title matches. All 26 merge hashes were
checked against their GitHub PRs. Read [the complete list](ort_frame.csv)
and [the inclusion ledger](ort_revisions.csv) for the exact Git URLs,
source digests and first parents. A title keyword will miss some other
optimizations and the directory excludes host-only changes such as
[#10230](https://github.com/microsoft/onnxruntime/pull/10230). The
anonymized author label groups exact commit-author names within this
frame and is not a contributor identity resolution.

Restrict to a targeted forward GPU computation over dense tensors with
output extents known from metadata, on CUDA and callable on the inference
path on both sides. This excludes the first implementation, a shared
metadata conversion across nine paths, one new platform, one specialization
outside the active inference path, a data-dependent output and an atomic
change outside the measured forward. Some changes have wider motivations.
Keep only the CUDA forward, even if the PR has other purposes.

* 20 PRs, 12 operators, 8 distinct author strings. Tile, Transpose,
  GatherElements and Slice recur. For #12175 use Split, matching the
  example. For #11374 take GatherElements. For #4989 use the same operation
  and leave unrelated comparison changes out. One anchor per change. Also
  count operator families and remove one author at a time when summarizing
  sensitivity. Do not claim 20 statistically independent draws.
* Preserve both CUDA implementations and operator-specific launch decisions.
  Extract fragments from the actual file and matching indexing headers.
  Omit unrelated template instantiations, runtime registration, graph
  transforms and host allocation. Use one stream on each side with a
  common adapter for historical implicit launches. Where a runtime type or
  shape helper is needed, record the binding and the branch selected.
  Precompute dimensions, dividers, pitch, index buffers and outputs.
  Test the device work without charging CPU preparation or metadata upload.
  This is a study of the submitted kernel changes on predetermined paths.
  It cannot measure total ONNX Runtime latency.
* Use a fixed CUDA compiler, compute capability, flags, CUDA framework and
  source versions as in the rest of the study. Record hashes of all files
  used and of each translation unit. Log the node and kernel names in a
  separate capture. No profiling counters.

## Decision, budget and sensitivity

* List an anchor and 16 other unique inputs per change. Prefer the first
  explicit target in a PR if runnable. Distinguish exact reported dimensions
  from representative choices and disclose dtype assumptions. Other public
  examples and additional mechanism controls are separate from the fixed
  menu. Include all inputs in ort_grid.csv with exact indices.
* Reuse the existing six policies and rank_grid. The size proxy is the
  number of output elements across outputs, including outputs of a split.
  Width is an operation-specific work axis. The path labels are pre-timing
  source proxies. Differences in labels do not imply observed kernel
  identity changes, and unseen labels may occur even for equal code.
  No elapsed time, compiler metadata or alarms influence priority. Compare
  first alerts, exact first-case confirmation and misses at the same input
  budgets. Preserve the uniform order expectation. These are replays, not
  measured per-policy costs in fresh processes.
* All data transforms here can be checked exactly. Compare both revisions
  and independent old repeat against a separate PyTorch operation. Use only
  finite inputs, valid indices, no scatter collisions, and a reference
  sensitive to misordering. Verify guards, preserved inputs and outputs
  after timing. Require every core input valid in all three processes before
  admitting the change. Preserve all invalid results and discuss them. Do not
  drop a failed workload selectively to recover a gate.
* Three processes with fresh inputs. Evaluate the anchor first. Randomize
  other input and implementation order. Preallocate identical logical
  inputs, preserve one realization per cell and process. Use the same 31
  randomized paired blocks as I, including an independently bound old A/A
  and 256 MiB scratch before each operation. Use CUDA Graph replay for the
  primary device-work comparison. Include direct launch as a sensitivity,
  separately from graph admission and labels. Direct CUDA event timing can
  include host submission gaps on short operations.
* Anchor median in run 0 at most 1/1.10 admits a PR for that timer. Alert
  on ratio above 1.20 and confirm when both later lower limits exceed 1.20
  on that workload. Include the +2 microsecond floor, repeated admission,
  A/A tolerance (5% or 2 microseconds), and simultaneous lower bound over
  both held processes, both timers and all inputs. Preserve changes with
  no confirmed regressions. These thresholds are simulated decisions.
  Public benchmarks, project tests, and this new workload grid are distinct.
