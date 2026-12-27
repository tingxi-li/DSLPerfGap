# A logged performance table and a kernel-presence check

Post-hoc examination of public job logs. The general coverage audit in
CI.md used job names only. Here inspect 23 successful FlagGems unit-test
workflows from that inventory. Use visible successful jobs with names
matching triton-test, unit-test.*nvidia, a100 or cuda (case insensitive),
excluding resolve. Of these 23, 17 have no such job in the returned page,
one has no retrievable log and five have readable returned text. A blank
field is unknown. Check the test-op script flag, derived kernel checks and
explicit pytest benchmark lines requesting a level, warmup or iterations.
ci_triton.csv stores these observations. Logs might expire. Do not infer
the absence of other checks. Never redistribute CI environment or user data.

* [#12859 job](https://github.com/flagos-ai/FlagGems/actions/runs/51293010118/job/158449030144)
  started from the test merge 3ce16d39c9aba9e7dc89b21b3fd3bfcf3b8705ed
  of ce1e0a976f82a243b7b0935fbb0af77f24d3c61c into f69d5d9f430a83d52b1383df162515dc327b1fb9.
  The log at 2026-12-23 12:31:39 UTC gives 24 passed, 3 skipped for the
  selected tests. At 12:31:44 it starts the derived benchmark/test_any.py
  with kernel check. At 12:32:57 it gives 3 passed. The [subject](https://github.com/flagos-ai/FlagGems/blob/cf7f57a453a7c0187b9939a2824d209cc9b1c1b3/benchmark/base.py#L917-L930)
  is ordinary torch for these benchmarks. The [requirement](https://github.com/flagos-ai/FlagGems/blob/cf7f57a453a7c0187b9939a2824d209cc9b1c1b3/benchmark/conftest.py#L935-L962)
  checks for launches per operator. No before/after latency gate inferred.
  All eight selected Git blob IDs sampled from this test merge equal the
  corresponding files at the final merge. See ci_12859.csv.
* [#11370 job](https://github.com/flagos-ai/FlagGems/actions/runs/49967758541/job/158267704167)
  invoked the same script with the same flag, but benchmark/test_rms_norm.py
  was explicitly changed. It ran with core level and recorded time at
  2026-12-23 08:17:44 UTC. See ci_rms.csv for the four BF16 rows reported
  against an explicit contiguous copy. The tested tree is f39198cc890679565c6c1adfa5bfefdbb52c32da,
  merging head 77d1ad55398992f496da0df29bccdaac233a2000 into 0971181b01a26a42da50efdc993fc7b948e958ac.
  The [operator test](https://github.com/flagos-ai/FlagGems/blob/a05513e4383f2417e4cf829374423c660066fb01/benchmark/test_rms_norm.py#L39-L71)
  and implementation blobs equal the final merge. Some script and harness
  files differ, see ci_11370.csv. The timer uses 1000/100 ms on both trees.
* Repeat these four rows in direct API mode. Compare against the actual
  parent and the project's explicit compact-then-normalize baseline. Use
  the same random BF16 input views, weights and median Triton timer. The
  upstream table, history arm and its two numerical overlaps were visible.
  Include unchanged contiguous, one-extra-element, and padded views around
  width 4096 at fixed row count to probe the actual guard. Include 31 paired
  graph replays, evicted or repeat-touch, an A/A graph and graph node counts.
  Require agreement with the FP32 reference (HISTORY.md BF16 tolerance),
  keep exact agreement separate. Three fresh processes. No change to RQ1
  eligibility. Treat this as a triangulation case including negative evidence.
