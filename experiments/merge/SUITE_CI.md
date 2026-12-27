# When the project already has hundreds of correctness tests

This is a diagnostic of two existing I changes. It was started after I
and the TOP_K experiments. Neither experiment revises the original
screen or adds independent PRs. No dependence on hardware counters.

## Observable workflow evidence

We extended the public Actions search to F and I–M. On 2026-12-25 we
queried the 55 recorded GitHub head SHAs with the pull_request event.
The connector returns at most 100 runs per SHA. We queried the first page
of jobs for the latest attempt of every returned run, including failures.
[suite_heads.csv](suite_heads.csv) retains missing results. A blank merge
time for a PyTorch landing is expected. Empty responses cannot distinguish
the absence of tests from unavailable logs, other events, job retention
or non-GitHub services. The original [CI table](CI.md) used a narrower
job query. The job denominators cannot be combined.

Select jobs named gpu-cuda with a successful step named Test. Both belong
to the same project. The launcher below is the one being studied in that
PR. The [TOP_K job](https://github.com/ggml-org/llama.cpp/actions/runs/37794678453/job/113406468120)
ran on a Tesla T4. The [RMS job](https://github.com/ggml-org/llama.cpp/actions/runs/45852553903/job/140022413127)
ran on a GB10. The latter workflow as a whole has a failure in spite
of the successful CUDA job. Both logs report a CUDA backend test run
that finished before the merge. Both invoke the runner without its
performance mode. These are historical **correctness** observations.
No inference about review requirements or historical test latency is
made from build, job or step names, or from log timestamps.

- For [#28713](https://github.com/ggml-org/llama.cpp/pull/28713)
  the log gives the two SHAs and synthetic merge ID. The synthetic object
  could not be fetched. Reconstruct a clean merge tree with git merge-tree
  --write-tree, using the logged base and head, then diff against the landed
  change. Only conversion/gemma.py and src/models/dflash.cpp differ.
  Check Git object equality for all four modified CUDA files, the [test
  file](https://github.com/ggml-org/llama.cpp/blob/71ad0590f4808b6202f9213d166913858c73b1bc/tests/test-backend-ops.cpp),
  the workflow and the [shell runner](https://github.com/ggml-org/llama.cpp/blob/71ad0590f4808b6202f9213d166913858c73b1bc/ci/run.sh#L663-L667).
  The reconstructed tree is not proof of the exact historical checkout.
  Independently compare every printed tensor dimension and test parameter,
  including the order and repetitions, to both executions of the landed
  project test runner on the A100 from [TOPK.md](TOPK.md). Keep all
  discrepancies between the counts in the log and the PR body.
- For [#33137](https://github.com/ggml-org/llama.cpp/pull/33137)
  we have a job tied to a head SHA but no matching checkout SHA line.
  The [head's definitions](https://github.com/ggml-org/llama.cpp/blob/25838c4c975bc873711f2cf7e75658ec1cee838e/tests/test-backend-ops.cpp#L12157-L12205)
  explain the printed inputs. The source objects changed before landing.
  Use these as an input menu on the landed revision and first parent.
  No assertion of binary identity with CI. Keep stand-alone RMS_NORM
  only. Restrict the test to BF16, the dtype targeted by this PR. The
  table retains the FP32 entries for audit.

## Reproduce

The bundle retains identifiers, line numbers, observed dimensions and
outcomes. It omits raw workflow output and arbitrary runner messages.
[suite_evidence.py](suite_evidence.py) checks these tables offline.
Run it with --input DIRECTORY for the external audit. Use ci55.json, a
JSON array of PR metadata with the canonical URL, PR number, head SHA,
merged flag, merge commit SHA, merged time and a runs array per PR. Add
the connector's first-page jobs array to each run. Pass decoded UTF-8
job text in JOBID.log or the exact selected line pairs in
topkciJOBID.json. Use the local llama.cpp checkout with the two PR head
refs and the logged parent available. The projection digests cover the
selected pairs, after removing ANSI color codes. They cannot establish
the provenance of the unobserved parts of a log. The default offline
command does not need any network access or source checkout.
