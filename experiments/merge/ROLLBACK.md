# J2. Was #11053's Tile regression repaired?

This follow-up was selected after seeing the first J measurements. The
[file history](ort_frame.csv) includes
[ONNX Runtime #11187](https://github.com/microsoft/onnxruntime/pull/11187),
merged nine calendar days after [#11053](https://github.com/microsoft/onnxruntime/pull/11053).
The later PR describes degraded performance on small inputs and improvement
on customer models after changing dispatch. It does not disclose the
customer inputs. Its title is outside the J title filter. This follow-up
changes neither the J denominator nor the J comparisons. Do not infer
that the deployments used an official release, these exact cases, the
same hardware, or a known CI policy.

## Endpoints and controls

- Old, duplicate old and new are the exact J binaries for #11053. Read
  the first parent of #11187 independently. Its CUDA Tile source, captured
  callers and indexing dependencies are byte-identical to #11053's merged
  ones. Require translation-unit equality. "New" thus doubles as the
  baseline for testing the fix. Compile the [fix at merge](https://github.com/microsoft/onnxruntime/blob/0bad5b1b5ab9277108f3bbcbe5c62d60a67bbd5f/onnxruntime/core/providers/cuda/tensor/tile_impl.cu#L100-L155)
  with the original J flags.
- Change only the two host guards on the fixed revision, forcing input
  or output launch for both copy paths. Keep generic tiling unaffected.
  The input variant computes one logical input vector per thread and loops
  over copies. The output variant assigns four results per thread using
  division to locate sources. The original parent used one output per
  thread. Thus output launch in the fix differs from a literal reversion.
- Under the tested configuration, vector width v is 4, 2 or 1 as allowed by
  row length (whole input for simple copy) and both pointer alignments. The
  candidate input launch has ceil(input elements / (256 × v)) blocks. The
  fixed PR switches to the output path below 128 input blocks. Check all
  predicted grid sizes and paths against the launch record. The grid is
  observable without GPU counters. No direct measurement of occupancy,
  throughput or any internal utilization.
- All six variants receive the same input, random FP32 contents and separate
  poisoned outputs. Use the guards, exact PyTorch repeat reference and
  paired sampling of [J](ORT_EXEC.md). Three fresh processes with the
  156 cases shuffled. Both direct and graph, 31 blocks per process and
  256 MiB scratch before each timed invocation. Graph primary. The two
  confirmatory process limits, independent A/A, absolute floor, and
  simultaneous per-contrast lower bounds follow J. Three runs can confirm
  a device effect but cannot independently validate the design choice
  prompted by J.

## Menus and predictions

- Replicate [the J tests](ort_grid.csv) of #11053 including its 18
  published dimensions and four alarming copy configurations. Also apply
  the optimized operator to the concrete examples from three earlier PRs
  on the same file. The latter were available before #11053. All supplied
  data values and dtype are our choices.
- Extract all float test parameters from the parent and merge of both
  PRs. See the [project wrapper](https://github.com/microsoft/onnxruntime/blob/0bad5b1b5ab9277108f3bbcbe5c62d60a67bbd5f/onnxruntime/test/providers/cpu/tensor/tile_op_test.cc#L75-L140).
  Keep the [occurrence counts](rollback_tests.csv) including duplicates,
  identities and empty outputs. Measure 17 distinct nonempty nonidentity
  tuples. These are replays of unit-test dimensions. We do not infer
  that project CI ran, timed or reached CUDA on those inputs.
- For each of the 11 distinct nontrivial tests at the #11053 merge choose
  the last repeated axis. Set m = ceil(262144 / original output elements).
  Multiply just the repeats at that axis by m, or duplicate the input m
  times on that axis before measurement. The two calls have identical
  outputs, checked by full comparison and output hashes, but expose
  different amounts of input parallelism. Predict larger penalties for
  increased repeats, particularly on the copy paths. First test
  the unscaled inputs separately. The enlarged examples are synthetic.
- Cross the fixed threshold using a single vector increment in each
  input row (one or 64 rows). Use exactly 127 or 128 input blocks, three
  vector widths selected by alignment and 2, 8 or 128 repeats. For each
  pair compare the fixed switch against holding the path constant.
  Boundary inputs differ slightly in work. They test whether a single
  cutoff consistently favors the better measured choice.
- At 32,768, 65,536 and 131,072 input elements and factor 32, vary
  both base pointer offsets by 0, 1 or 2 elements with identical values.
  Predict the same effects as the actual vector widths and block-count
  decision. Neither pointer is independently manipulated.
- Report a repair if the submitted regression confirms, the fix improves
  on #11053 significantly, and the upper limits on the fix vs the original
  parent stay at or below 1.20 in both held processes. Also test losses
  on the fix's own baseline, the original parent and the forced alternative.
  A branch can repair a regression while still losing to the forced
  alternative elsewhere. Preserve null and mixed results.
