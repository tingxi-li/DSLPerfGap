# Measurement notes

* During setup, Qwen's first block with an implicit causal mask gave slightly
  different values from its normal forward. The module now uses the original
  model through layer 0, including explicit mask construction. Smoke tests
  used fold 2.
* A partial Qwen run on fold 0 showed the hot 128-token graph replay time
  increasing midway through a queue of short kernels. The host was no
  longer reliably ahead of the GPU. Before collecting the two reported
  model runs, increased the initial out-of-interval CUDA queue headroom
  from 600,000 to 10,000,000 cycles for both repeat and evict batches.
  The discarded run is excluded. Use previously unseen document folds 3
  and 1 (in that order) for both models. The reduction files were produced
  with the initial constant (common.py SHA256
  12d53095500cecc45f7b48eb6ab91694b716e4e66386f1964f927248b5ef6fcf).
  Their prep argument is None and the timing code executed is unchanged.
* During the first LayerNorm CPU compilation, ran separate model setup checks
  with the reduction parent process suspended. No timing overlapped them.
  The cold first-call duration includes waiting for compilation.
* After observing the first Qwen selection, added an exploratory isolated
  lookup diagnostic with six disjoint groups of documents per setup fold.
  Compare replay with shuffled IDs, a random bijection of the vocabulary
  applied in the original order, and a balanced histogram over the same
  support in random order. Use a second incumbent and an eight-replay
  hot measurement to check near ties. This diagnostic has no new deployment
  outcomes. The alternative compiler stack study is detailed in STACK.md.
* Preflight on the pinned PyTorch found that the FakeTensor kernel for
  aten.mm.dtype does not accept out_dtype. The matched PyTorch projections
  use batch-one bmm in both eager and torch.compile. Include an FP32
  projection-buffer TileLang control, a paired FP16 PyTorch control and
  a supplemental untimed fan-in-scaled numerical check. The paper inputs
  for timing keep the original unscaled standard normal initialization.
* At the large shape on the second linear seed, even the original reference
  returned two infinities. The unscaled timing remains diagnostic. Repeat
  all arms using both weights divided by sqrt(K), matching the supplemental
  check. Keep all other choices and seeds. The separate per-call profiler
  returned incomplete counts for the large unscaled case (including zeros).
  Use the CUDA driver to enumerate the kernel nodes of another capture
  for each arm and shape in these scaled runs.
* After the sampled arithmetic comparison, exhaust all finite FP16 operand
  pairs in two traversals on this stack. Keep overflow and signed-zero
  counts. The numerical diagnosis does not affect the primary selection.
* Training revealed gradient differences that needed separate control
  of the forward values, backward rule and attention implementation.
  GRADIENT.md and ATTENTION.md describe the two steps. Their small CPU
  exploratory checks used an earlier training setup request. Only the GPU
  diagnostics are tabulated.
* Run the embedding API unit cases with test_utils.RESULTS_DIR redirected
  to the pilot folder. The correctness-only timings include compilation.
  A local C++ build session for the edge study returned a termination
  signal after writing its manifest. All 15 child builds reported success.
  The rebuilt manifest matched byte for byte. Generated source and loaded
  binaries are checked against the recorded digests.
* Seeing the first three external screening results suggested that the
  choice of baseline might affect the label on short workloads. Keep the
  originally specified preferred and direct baselines. Also compare a
  per-workload baseline chosen by the lowest source median on run 0, frozen
  for both repeat measurements. A compiled source still needs to pass
  the whole matrix. This extra sensitivity check is exploratory. The
  random-policy distributions condition on the observed sample, alarms
  and costs. They quantify ordering variation only.
* The external worker command stopped after 66 closed files. Resume using
  the same pinned protocol and seeds, starting with the two remaining
  PRs in the first confirmation round. The first JIT run between those
  commands stopped on a dtype assertion for conv2d. Its historical
  before path returns FP32 for FP16 inputs. Keep that path as a rejected
  comparison, log dtype and value checks separately, add an explicit
  cast-to-FP16 arm and restart the entire JIT series. Those first JIT
  compilations warm the disk cache. No timing batches from the aborted
  file are included.
* After the first external screen, select the two workload reversals
  under the preferred baseline for controlled follow-ups in GROUPNORM.md
  and PAGED.md. For the latter, a CPU integration check used the original
  SDPA function after reconstructing both page layouts. It reproduced
  native results exactly for one and 128 tokens on a 512-token example.
  A preliminary check with explicit repeated KV heads used a different
  SDPA dispatch for the one-token case and gave a different result.
* The GroupNorm source arm supplies the reference. The upstream checker
  correctly rejects its self-comparison because the buffers are identical.
  Preserve that result in passed_raw and leave passed empty on these rows.
  All other arms retain the upstream decision. The installed Triton NVIDIA
  driver returns CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES divided by four as
  n_spills. Report the corresponding static local bytes per thread too.
* SHAPES.md adds disjoint images, an intermediate resolution, an
  intermediate batch size and a per-shape forecast after inspecting
  GroupNorm results. CACHE.md adds layout controls and fresh Multi-News
  text after the first cached forwards. Using SDPA to check the storage
  and model adapters on CPU gave exact agreement on 24/24 setup cases.
  EXTENSION.md fixes the remaining workload lists after the primary
  experiment. Its PRs and workloads stay separate from primary counts.
* The command running the native JIT comparison received a termination
  signal while compiling the final LayerNorm case on 0.1.11 in run 0.
  Exclude its incomplete log, retain the prior complete 0.1.6.post1 run
  and rerun the entire interrupted process before continuing. Previous
  builds can affect setup costs. Treat them as observed first calls in
  these processes, without assuming empty disk caches.
* The interrupted 0.1.11 run 0 was completed on retry. During run 1
  the extra im2col check after four graph captures then ran out of memory.
  After the two serial normalization cases only 665 MiB of the 40 GiB
  device was free for a 4.5 GiB allocation. Change run 1 to start with
  conv2d and reverse the other nine cases, keeping all shapes, parameters
  and per-operator seeds. Restart all four JIT processes with this order
  rule. All earlier JIT processes, including completed ones, are excluded.
  The resulting first-call costs use warmed on-disk compilation caches.
* The added cache-layout probe initially reused a one-token constructor
  for the allocation and changed the Python chunk field only. Its native
  CPU check inferred query length from the tensor. The GPU kernels also
  consume two explicit length arguments. Gating against the actual GPU
  outputs exposed the mismatch for 2 and 128 tokens. Discard both entire
  processes including the one-token and synthetic results, bind both
  arguments to the actual chunk, check the descriptors in the CPU mock
  and outside graph capture, and repeat both full processes. The earlier
  decode.py comparison passes the actual length directly to Pages.
* The ordered budget experiment follows the original cost replay. It uses
  the original admissions and labels with actual per-order traces and
  isolated disk cache directories. It does not change the primary analysis.
  The startup experiment follows the additional model shapes and uses
  their input layouts and measured full-forward savings.
* The follow-up on FlashInfer PR 1025 slices the correctness comparison,
  including an exact comparison, while retaining full-sized inputs and
  timers. The initial extension had failed to allocate a 5.78 GiB tensor
  with approximately 1.18 GiB free. The previously missing measurement
  remains missing in the original analysis.
* Rotating development labels exposed an additional AWQ case, vLLM PR
  7386. The order and dynamic-shape probes test that lead in independent
  processes. Their costs and outcomes are excluded from the original
  test policy replay. The layout-by-code interaction interval is also a
  follow-up, computed on the paired observations from CACHE.md.
* After observing that AWQ timings against the compiled comparator change
  with workload order, repeat the 16 complete PyTorch-source comparisons
  with dynamic=False. Preserve existing eligibility, decisions and costs.
  The replay has its own comparator validity check and direct controls.
* The first static comparison on vLLM PR 14930 included approximately
  70 seconds per event interval on the development input. Inspect the
  generated constants for this one case and compare repeated vs changing
  token values in new processes after the static rounds. Record compilation
  events between input generations in the follow-up. Keep the long samples
  in the static costs and treat the affected ratios as diagnostics.
* Pair 62 of the order experiment raised a first-test alert on PyTorch AO
  PR 2894 when the original confirmation results did not. After the first
  64 pairs, specify the two prefixes in ALARM.md. Use new input seeds,
  per-prefix compiler caches and a CUDA Graph replay control. Neither
  the primary labels nor the in-time and late alert counts are revised.
