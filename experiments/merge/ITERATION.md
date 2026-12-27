# Why can the #1046 speedup disappear during graph replay?

Selected follow-up, after seeing the main A–D comparisons, the two
model lookup panels and the distribution checks. Do not add a PR,
change the original data or reinterpret an unconfirmed loss as an
improvement. The comparisons in this protocol concern one performance
fix. The upstream change already describes a performance issue.

[Parent index_select](https://github.com/flagos-ai/FlagGems/blob/7f7724962bfc64a5b5c089eec2d6be6fec83b317/src/flag_gems/ops/index_select.py#L36-L42)
and [the merge](https://github.com/flagos-ai/FlagGems/blob/bc974858be5f26b2ef4e57897e9170aa3932baf0/src/flag_gems/ops/index_select.py)
change both a Python assertion and the Triton mask. The parent asserts
a generator expression. [Python evaluates its first iterable immediately](https://docs.python.org/3.12/reference/expressions.html#generator-expressions).
[PyTorch 2.8](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/_tensor.py#L1176-L1196)
constructs that iterator via unbind. The generator itself is truthy.
Use the standard Python interpreter with assertions enabled, no -O.
Count unbind results and element checks on an untimed probe, not in the
benchmark. Never supply out-of-range values or treat removing an
assertion as a general remedy.

* Verify that the ASTs of the two host entry points are identical after
  removing only the generator assertion. In addition to original old/new
  and a second old measurement, execute the merged wrapper against old
  globals (the unchanged parent device path) and the old wrapper against
  new globals (restore the generator with the merged device path). Require
  exact output agreement with torch.index_select and check for nonfinite
  outputs. Isolate each module's namespace before timing. Keep autotuning
  and patch installation outside the benchmarks.
* Sweep 1, 128, 512, 1024, 2048, 4096, 8192 valid distinct indices into the
  same 8192 by 1024 FP16 table. Keep the query prefix fixed across lengths
  per process. Compare synchronized wall time, the ordinary queued event
  (sleep and 256 MiB sweep before the interval) and device graph replay
  after the same preparation. The latter two start and stop on device.
  Time the generator statement alone on the host as a separate check.
  Use three processes with 31 interleaved blocks plus warmups. Do not infer
  wall-to-device decomposition by subtracting these separate measurements.
* Revisit the pretrained tables and inputs from DISTRIBUTION.md using all
  six requests per fold on TinyLlama and Qwen2.5‑0.5B at 128 and 2048
  tokens. Match sample IDs with the earlier #1046 logs. Measure synchronous
  wall time for the lookup (31 blocks) and the ordinary eager forward to
  last-token logits (11 blocks). Check lookup and full-model outputs
  against the native operation and model on each input. Use the earlier
  graph result as a separate observation. There are two changes of context,
  host vs device interval and graph vs ordinary invocation.
* For isolated grid rows, calculate paired median intervals per process.
  For model inputs use within-request paired medians then exact cluster
  intervals on the same six requests in each confirmation. Classify shifts
  at ±1% for the forward. Report a failed or unstable A/A comparison when
  either old duplicate median in confirmation is out by ≥1% for the full
  forward, or exceeds a factor 1.05 and differs by ≥2 µs locally. Require
  both old denominators for the full-model direction. Also report the
  absolute effect of removing and restoring the generator at fixed device
  code. Predictions are substantial wall savings for long lists and a
  much smaller change during graph replay. Short requests can be noisy.
  The tests concern matched software under these calling conventions.
