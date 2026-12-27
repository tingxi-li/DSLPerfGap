# J3a. Which historical PRs can reach a public model?

This purposive follow-up addresses the three J changes with confirmed
losses under graph replay. Selection and the initial discovery inspection
post-date J and J2. Neither the model count nor the PR count changes the
admission study. Public weights are used for inference only. No accuracy
evaluation, performance-score reproduction or training is intended.

## Census and exact inputs

- Read the complete [ONNX Hub validated manifest](https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/ONNX_HUB_MANIFEST.json).
  Keep its original zero-based order, including aliases. For all 184
  entries verify length and SHA-256 of the complete protobuf. Read each of
  the 181 distinct digests once, without loading external weights through
  user code. Record the standard-domain Tile, OneHot and GatherElements
  counts, including nested graphs and local functions separately. The
  [locator file](zoo_index.csv) pins the models in the
  [project's public archive](https://huggingface.co/onnxmodelzoo).
  Entry 3 had no binary there and uses GitHub media at the pinned revision.
  The [screen](zoo_census.csv) includes all zeros. None of the targets
  occur inside a subgraph or function. No sample from another directory.
- Preserve all matches, including different opsets, graph rewrites and
  quantized exports of a family, for a structural audit. This is a census
  of the given manifest only. Aggregate statistics such as a share of
  deployments, families or all ONNX models would be misleading. No
  GatherElements graph means no J3 inference estimate for that PR.
- The [request ledger](zoo_requests.csv) contains 21 slots per task, spread
  across three folds in order before timing, seven slots per fold. Reuse
  examples *within* a comparison across variants and sizes. A smaller
  batch takes the first items of the matching larger batch. The same data
  are used for the structural audit. Distinct records and data digests
  across slots. IDs and hashes only. Model and data licenses apply at the
  [individual sources](zoo_index.csv).
- For [BERT-SQuAD](https://github.com/onnx/models/tree/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/text/machine_comprehension/bert-squad)
  take 672 distinct [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/)
  validation paragraphs with their first questions, ordered by question
  ID. Match uncased WordPiece [tokenization](https://huggingface.co/google-bert/bert-base-uncased),
  segment IDs and fixed length 256. Cap the question at 64 tokens, truncate
  the context on the right. No labels. Each batch has a synthetic tracing ID.
- For the [T5 decoder](https://huggingface.co/onnxmodelzoo/t5-decoder-with-lm-head-12)
  take 84 distinct English MultiFieldQA contexts from the
  [LongBench](https://huggingface.co/datasets/THUDM/LongBench) archive in
  the pilot. Sort by record ID, require at least 4,094 tokens from the
  [base tokenizer](https://huggingface.co/google-t5/t5-base) and remove
  duplicate documents and duplicate first 31 tokens. Split after token
  2,047. For length T the [paired encoder](https://huggingface.co/onnxmodelzoo/t5-encoder-12)
  takes the last T−1 tokens of the left window followed by EOS. The
  supplied decoder prefix starts with ID 0 and continues with T−1 tokens
  from the right window. This is forward scoring a continuation, without
  optimization, sampling or gradients. Both inputs obey the common length
  symbol on this export. Extended lengths are inference stress cases.
- Reuse the pilot Imagenette validation archive. Take 84 different shuffled
  positions from 3,200 onward. Feed SSD RGB uint8 at 300 square. For
  [YOLOv3](https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/object_detection_segmentation/yolov3/README.md)
  and its tiny variant use resized RGB in a grey square, NCHW/255 and
  the source image height and width.

## Placement and controls

Initial disposable trials used constant or synthetic inputs to identify
the necessary bindings. These suggested CPU OneHot, only one surviving
SSD Tile, and multiple executing YOLO tiles. One early SSD input alias
was incorrect and is resolved from the model's input contract. For the
recorded run use **unmodified models**, first real request at batch 1,
T=256 or the nominal image side. In addition probe BERT-8 at batch 32,
T5 at 4 × 1024 and SSD-12 at 2 and 4. Record unsupported calls explicitly.
One run per structural condition. No inference about latency from profiling.

Use [ONNX Runtime 1.22.0](https://github.com/microsoft/onnxruntime/releases/tag/v1.22.0),
with [CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
then CPU providers. Full graph optimization, disabled session fallback once
created, disabled TF32, cuDNN heuristic search, one intra- and inter-op
thread. Bind the PyTorch stream, CPU requests and CUDA outputs through
[I/O binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html).
The T5 encoder returns a resident CUDA buffer. Require the requested CUDA
provider and check effective options. Save node event counts by provider
and operator and the target entries with input/output types and shapes.
Keep output hashes, acceptance checks and failure reasons. No device
hardware counters and no use of durations from ORT profiles.

Two distinct sensitivity checks use the very same inputs. Compare outputs
to stock, requiring finite values and absolute plus relative tolerance
1e-4 for floating values, equality for integers. Report exactness separately.

1. Change just the depth type to int64 by a Cast in the two opset-12
   BERT graphs. [GPU registrations](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/onnxruntime/core/providers/cuda/tensor/onehot.cc)
   include int64 indices, int64 depth and FP32 output. The observed
   original mixed integer types do not match that combination. Check the
   provider again. The opset-10 model is excluded from this intervention
   since the registered GPU implementation starts at operator version 11.
2. Disable graph optimization on the two non-quantized SSD exports with
   multiple static Tile nodes. This changes many optimizations and is a
   reachability check. Do not time it as an isolated kernel intervention.
   An executing Tile with identical nonempty input and output extents in
   this frame would take the unchanged [device copy guard](https://github.com/microsoft/onnxruntime/blob/0bad5b1b5ab9277108f3bbcbe5c62d60a67bbd5f/onnxruntime/core/providers/cuda/tensor/tile.cc)
   at the historical endpoints. Do not credit this to the optimized kernel.

The next timed panel targets Tile only. Use the newest unquantized export
per matching family with this op, additionally retaining BERT-8, the only
BERT export with Tile. A changed OneHot input is diagnostic and is never
counted as an original deployment. Verify runtime shapes again on the
timed panel. No graph surgery on an absent, folded or CPU-only site.
