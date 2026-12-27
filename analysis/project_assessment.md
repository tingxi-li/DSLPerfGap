# Should DSLPerfGap continue?

**Yes, with a bounded experiment and a substantial rewrite.** For a full software engineering paper, center the study on the decision to merge a GPU kernel optimization. A change can pass numerical checks and win a timing comparison on the developer's GPU, yet hurt users on another supported GPU or input shape. How often does that happen, what changes cause it, and how cheaply can a maintainer catch it?

If new experiments are infeasible, publish a narrower workshop or experience paper on the reproducible cases. I would retire the broad benchmark critique and the claim of a validated screening method now.

I read the [12-page paper](../submission.pdf) and [all three reviews](../reviewcomments.txt), inspected the harnesses and Git history, and recomputed comparisons from the saved CSVs at `0ef96f1`. I did not run GPU workloads. Run `python3 analysis/check_results.py` from the repository root to reproduce the descriptive calculations below.

## What the reviews mean

All three reviewers rated novelty incremental and relevance moderate. The two weak rejects and one reject have different implications.

| Reviewer | Main concern | Consequence for the revision |
|---|---|---|
| A | A correctness check serves its purpose even when the kernel is slow. A simple speed threshold would reject the headline examples. | Start with candidates that already passed a speed test. Measure the additional failures that a better testing policy catches. |
| B | The specific implementation findings have limited reach. Section VII hints at useful general lessons. | Give a maintainer a concrete decision, an explicit cost and a measured outcome. Organize the paper around that decision. |
| C | The counter evidence and repairs are useful. The same examples shaped and evaluated the rules, and several causal claims exceed the controls. | Use the current suite for discovery. Test frozen rules on independently sourced changes. Separate observed slowdowns, mechanism hypotheses and intervention results. |

**The novelty risk is real.** [KernelBench §4.4 and Appendix G](https://arxiv.org/html/2502.10517v1) already rerun generated kernels across GPUs and report thresholded speedups. The one-GPU characterization on page 1 needs correction. [KernelBenchX](https://arxiv.org/abs/2605.04956) studies 176 tasks and reports that 46.6% of correct kernels lag eager PyTorch. [TileBench](https://aclanthology.org/2026.findings-aacl.109/) already compares two tile languages across 45 operators with tuning, roofline metrics and profiling. Simply adding operators or a third DSL would leave the main objection intact.

There is a concrete maintenance problem to motivate the work. [Triton issue 11373](https://github.com/triton-lang/triton/issues/11373) reports a production slowdown at a previously tuned configuration after a compiler upgrade. [TileOPs issue 1427](https://github.com/tile-ai/TileOPs/issues/1427) reports a performance regression after a TileLang migration passed correctness tests. These are reports of regression risk. They supply no evidence that users mistake a KernelBench correctness result for approval to deploy.

## The evidence worth keeping

**1. An optimization can reverse direction.** The saved [A100](../experiments/results/NVIDIA_A100-SXM4-40GB/cliff_roofline.csv) and [GH200](../experiments/results/NVIDIA_GH200_480GB/cliff_roofline.csv) comparisons contain 12 matching before/after pairs. Here are the two that changed direction, using the exact variants in those files.

| TileLang change, FP16, 4096 × 32768 | GH200 before → after | A100 before → after |
|---|---:|---:|
| `log_softmax`, cache the row and use native I/O | 1.206 → 0.232 ms, **5.20× faster** | 2.629 → 12.321 ms, **4.69× slower** |
| `softmax`, replace a PyTorch fallback | 1.155 → 0.287 ms, 4.02× faster | 2.856 → 59.996 ms, 21.01× slower |

Lead with `log_softmax`. Both versions use TileLang and already use parallel reduction. The change bundles caching, I/O, allocation and launch settings. Isolate them before attributing the reversal. The second row has a fallback and shares the same design, so count it separately. The [timing script](../experiments/exp_cliff_roofline.py) lacks a paired output check. Revalidate both variants on the actual inputs. Table III replaces the A100 versions with streaming kernels and keeps the GH200 row-cache versions. That answers a different question from whether a single change transfers.

**2. A convincing local win can fail badly elsewhere.** The [A100 retiming](../experiments/results/NVIDIA_A100-SXM4-40GB/mitigation_retime.csv) and [GH200 retiming](../experiments/results/NVIDIA_GH200_480GB/mitigation_retime.csv) mark [optimized FP32 logsumexp](../experiments/opt_kernels/logsumexp_opt.py) correct on both. It takes 0.4121 ms against 2.4005 ms on A100, **5.83× faster**. It takes 106.7465 ms against 1.0475 ms on GH200, **101.9× slower**. [A100 counters](../experiments/results/NVIDIA_A100-SXM4-40GB/ncu_summary.csv) show 93 registers/thread and zero local load/store bytes. [GH200 counters](../experiments/results/NVIDIA_GH200_480GB/ncu_summary.csv) show 255 and 280.32 GB. This supports a spill hypothesis. Vary fragment width and check whether both traffic and latency fall. The [retiming harness](../experiments/repro/retime_mitigation.py) can reuse older baseline timings, so remeasure all arms together.

**3. The aggregate hides individual reversals.** I matched the large rows in the [A100](../ViperBench/results/profile.A100-SXM4-40GB.csv) and [GH200](../ViperBench/results/profile.GH200-480GB.csv) profiles by operator, DSL and input description. I excluded attention as in the paper and TileLang embedding because both timings say `ERROR`. The 21 Triton and 20 TileLang pairs give nearly unchanged medians, respectively 97.85% → 97.77% and 67.75% → 66.94% of PyTorch. Four TileLang rows cross parity.

| Suite implementation | A100 speedup | GH200 speedup |
|---|---:|---:|
| `logsumexp` | 5.477× | 0.426× |
| `cross_entropy` | 1.120× | 0.481× |
| `index_select` | 0.566× | 1.157× |
| `batched_matmul` | 0.942× | 1.104× |

In each direction, 2 of 15 source-device wins fell below parity on the other device. These are screening leads. The profiles can use device-specific tuning, lack per-row correctness and clock metadata, and include custom PyTorch paths. The suite `logsumexp` differs from the optimized variant above. These counts cannot estimate population prevalence or rank the languages.

**4. Reviewer A's simpler policy is hard to beat.** Of the 24 optimized rows across the two raw roofline CSVs, eight match or beat PyTorch. Requiring at least 50% of peak additionally rejects **zero** of the eight. At 60%, it rejects GH200 TileLang LayerNorm and Triton MaxReduction, both faster than PyTorch. These are illustrative thresholds, and no independent outcome labels either rejection useful. For fixed work, hardware and reference, `ρ = (work / (peak × reference time)) × speedup`. Both scores reuse the same candidate latency. Roofline can contextualize a weak reference, but it cannot independently identify the cause of a slowdown. Use it for diagnosis unless a held-out test demonstrates predictive value.

## The next experiment

**Proposed paper title**  
*When GPU Kernel Optimizations Regress Across Devices and Shapes*

**First, reproduce or falsify the motivating cases.** Use `log_softmax` and `logsumexp` for suspected reversals. Use LayerNorm as a control expected to improve on both GPUs. Its [iteration log](../AKO4ALL/results/optimized/layer_norm_iterations.md) records 1090 → 5.24 ms on the development GPU after changing the reduction, followed by additional gains from native I/O. It is a good debugging example. For each case compare the original, the unchanged patch recompiled on the target, a target-retuned variant, and a semantics-matched library baseline. Disable implicit tuning-cache reads in the fixed arms. Vary one mechanism at a time, measure the predicted counter change, and record cases where the hypothesis fails.

**Then evaluate a concrete testing decision.** These are proposed pilot settings, adjustable before looking at validation outcomes.

1. **RQ1. How often does a local win become a regression?** Start with about 20 independently authored, runnable before/after changes from a defined sample of external repositories. Include ordinary changes as well as failures. Log every exclusion. Use two GPUs and six supported shapes per change, including common workloads and sizes around a tile or dispatch boundary. That is 240 change–device–shape comparisons before repeats. Keep the existing 22 workloads for discovery. Split by project or operator family to avoid counting close variants as independent evidence.
2. **RQ2. Why did a change reverse?** Check equivalent outputs, precision, layout, fallback behavior and tolerances first. Interleave old and new versions in independent runs at verified clock settings. Report paired latency ratios with uncertainty. Profile selected reversals and comparable non-reversals. Separate effects of source edits, retuning, and differences in lowering. Label unexplained results as unresolved within the measured search budget.
3. **RQ3. Which few tests catch the most regressions?** For example, admit changes at least 10% faster than the previous version on a development case. Define a harmful regression as a supported target taking at least 20% longer than the old version, confirmed by an independent repeat with a confidence interval clearing that margin. Use the full target matrix to label changes. Track library parity separately for replacement decisions. Report sensitivity to the margins.
4. **Compare at equal cost.** Compare the development check alone, adding a roofline cutoff, random extra cases, the largest shape, and testing the second GPU at a size near a resource or dispatch boundary. Freeze the selection rule before validation. Charge for compiling, profiling, tuning and expert selection. Report missed harmful changes, false alarms, worst missed slowdown and GPU minutes. Use the change as the unit of analysis. Report uncertainty across changes and random selections. A full-matrix test is the coverage reference.

**Decision after the pilot.** Continue toward a full paper if reversals recur in independent implementations and there is a useful explanation or a measurable improvement over cheap test selection. If random or largest-shape testing works as well, report that result and drop the new detector claim. If the effect only survives in one authored family, write a focused experience paper. If matched reruns erase the reversals and external examples yield no reproducible maintenance finding, archive this direction. Defer extra DSLs and larger optimizer campaigns until this decision.

## Fix before any resubmission

| Priority | Evidence and change |
|---|---|
| Candidate provenance | In §III-D, write “For selected kernels, we used an existing LLM-based optimization tool [20] to generate variants in the original DSL, checking correctness at each iteration and prioritizing performance on large inputs.” Replace the anonymous placeholder [20] with the [upstream citation](https://github.com/TongmingLAIC/AKO4ALL#citation). Document the version, settings and local adaptations in the artifact. |
| Evaluator | [The demo](../experiments/exp_passes_but_slow.py) invokes a vendored evaluator with `measure_performance=False`, times separately and constructs the warning text. The [guard](../AKO4ALL/bench/kernelbench/bench.py) is conditional on timing. Describe this as a correctness demonstration. The [GH200 demo](../experiments/results/NVIDIA_GH200_480GB/passes_but_slow.csv) has three kernels with five trials each at one shape each. Its LayerNorm row is 1293×. The roughly 323× result comes from [a separate timing run](../experiments/results/NVIDIA_GH200_480GB/significance.csv). |
| Correctness and provenance | The [edge-case CSV](../experiments/results/NVIDIA_A100-SXM4-40GB/correctness_edge.csv) covers four TileLang kernels and separately revalidates five mitigations. Correct the 22-kernel edge-coverage claim. Reconcile the evaluator's FP16/BF16 tolerance of 0.05 with [suite tolerances](../ViperBench/test_utils.py) and per-kernel retiming checks. Git commit `fdf6b6e` introduces the row-cache Softmax in this project. Supply an independent upstream source before using it to answer the authorship threat on page 9. |
| Baselines and semantics | The [attention reference](../ViperBench/attention/pytorch_impl.py) computes chunked linear attention. The [RMSNorm reference](../ViperBench/rms_norm/pytorch_impl.py) is an eager expression. Correct the SDPA and library labels. The [suite maximum](../ViperBench/max_reduction/pytorch_impl.py) returns values and indices, while the [optimized maximum](../experiments/opt_kernels/max_reduction_opt.py) returns only values. Compare equal outputs, including a value-only baseline such as `torch.amax`. |
| Trace every number | Table IV's A100 LayerNorm 364.09 → 0.2702 ms is in `3914fec` under `experiments/results/NVIDIA_A100-SXM4-40GB/mitigation_retime.csv`. The current file gives 97.02 → 0.2570 ms. Record the revision, variant, resolved configuration, timer, clock state and baseline for each row. [The shared timer](../experiments/_harness.py) uses CUDA events and [the suite](../ViperBench/benchmark.py) uses synchronized wall time. The PDF's cu128 stack conflicts with [cu126 pins](../requirements.txt) and the [A100 log](../experiments/results/NVIDIA_A100-SXM4-40GB/clock_lock.txt). Regenerate tables from a frozen run manifest. |
| Causal limits | [GH200 16384² tuned Triton GEMM](../experiments/results/NVIDIA_GH200_480GB/autotune_matmul.csv) reaches 98.12% of cuBLAS against [81.86% on A100](../experiments/results/NVIDIA_A100-SXM4-40GB/autotune_matmul.csv). This weakens a general ceiling claim. The [determinism experiment](../experiments/exp_winograd_isolation.py) does not establish which convolution algorithm ran in each arm. Remove the 2–3% Winograd attribution without a verified algorithm comparison. Correct page 6's register arithmetic as well. 128 threads × 64 registers consumes 8,192 of 65,536 registers. |
| Submission package | The review title and editing artifacts match an earlier manuscript in `daa44c8`. The supplied PDF contains Tables I–IV and no appendix, despite the [README](../README.md) promising inline appendices. A standalone supplement is recoverable at `a2577e0:supplementary-material.pdf`. Reconcile it with the current data before including it. Add a data availability section, check the exact exported submission, and describe AI use from actual records. A prose percentage cannot be inferred from tone or commit credits. |

Open with the two-device reversal. Show which decision would have changed, how it was verified, and what testing it would have cost. Move the 300× correctness demonstration to a short motivation paragraph. Retain the counter evidence and failed optimization attempts where they help a reader distinguish competing explanations.
