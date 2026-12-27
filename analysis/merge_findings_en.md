<a id="evidence"></a>

# When GPU Kernel Optimizations Regress

An Empirical Study of Workload Sensitivity and Model-Level Impact

## When does a passing optimization still regress?

Of 174 landed changes from 14 repositories, 164 supported a paired comparison. **125 passed a replayed development test. Of these, 18 regressed elsewhere**, across nine repositories. Each of the 18 also delivered a confirmed speedup on another held workload.

![For each of the 18 PRs, select the largest slowdown in the initial screen and plot the smaller median from two fresh confirmation processes. A ratio above 1 means slower. The dashed line marks 1.20.](merge/figures/en-changes.svg)

**Decision rule.** Require numerical agreement and at least 1.10× speedup on the designated development input or panel. Both confirmation runs must put the lower endpoint of the paired 95% bootstrap interval for new/old time above 1.20. Of 1,533 held workloads, 38 met this rule. Requiring a further 2 µs still flags 18 changes. A simultaneous check across planned tests retains 17.

**Replication.** Of 52 later changes within the 174, nine passed both a published panel and its local replay. Three regressed elsewhere. Even after excluding public extractions and the six pilot repositories, 12 of 60 passes regressed across five repositories.

**Two additional projects.** We separately studied 40 OneFlow and Paddle changes. Of 37 comparable changes, 22 passed and **eight regressed**. Six passed every paired published and local example. Three of these regressed. Our gates simulate review. The targeted samples cannot establish prevalence or actual CI decisions.

Data and methods    [change_index](../experiments/merge/results/tables/change_index.csv) · [workload_index](../experiments/merge/results/tables/workload_index.csv) · [SIMULTANEOUS.md](../experiments/merge/SIMULTANEOUS.md) · [pilot_exclusions](../experiments/merge/results/tables/pilot_exclusions.csv) · [framework_summary](../experiments/merge/results/tables/framework_summary.csv) · [fw_published_panels](../experiments/merge/results/tables/fw_published_panels.csv)

---

<a id="controls"></a>

## Which change in the workload matters?

In a follow-up on all ten later PRs with regressions, we reproduced 22 pairs of slow and fast workloads. We then tested intermediate combinations. For **14 of 22 slow inputs across seven changes**, changing just one recorded parameter was sufficient to reach a confirmed speedup. The pairs share PRs.

### GroupNorm on either side of a tile boundary

With [Liger #1112](https://github.com/linkedin/Liger-Kernel/pull/1112), one additional position adds four elements per group. Each row holds the input fixed while we change the implementation. We report warm latency in µs on an A100 after a 256 MiB sweep.

| Length | Tile | Parent | Merged | Low tile | Fixed sizes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 8,192 | 29.7 | 23.6 | 24.6 | 21.5 |
| 2,049 | 16,384 | 34.8 | 229.4 | 31.7 | 21.5 |
| 4,096 | 16,384 | 48.1 | 45.1 | 45.1 | 31.7 |
| 4,097 | 32,768 | 66.6 | 435.2 | 429.1 | 32.8 |

Reusing the tile from length 2,048 eliminates most of the overhead at 2,049. Reusing the 4,096 tile at 4,097 barely helps. Specializing both the group size and channel count at compile time lowers latency to 32.8 µs. The compiler version stays fixed. These measurements exclude compilation cost.

### Paged attention with one extra query token

For [vLLM #16828](https://github.com/vllm-project/vllm/pull/16828), hold the three final sequence lengths at 523, 37 and 2,011 and use 16 query heads. Moving the last request from one query token to two activates prefill work in the parent. The combined write/read time ratio changes from **2.146 to 0.116**. Launching the old prefill path without this work adds only 3.58 µs.

At one token, giving the parent the new V layout alone yields a ratio of 2.194. Restoring the old V layout in the merged implementation yields 0.973. Latency alone cannot identify cache hit rates. All 96 BF16 reference checks pass at relative L2 ≤ 0.005. Tightening to 0.002 excludes every setting.

### Embedding lookup and repeated indices

Across two indexing changes, none of 168 comparisons of index distributions established a change beyond a factor of 1.10 in the relative effect of the PR. Intervals for 137 stayed within that band and 31 crossed a boundary. Absolute latency can still depend on the indices.

Data and methods    [later_grid_summary](../experiments/merge/results/tables/later_grid_summary.csv) · [group_factorial](../experiments/merge/results/tables/group_factorial.csv) · [kv_mixed_summary](../experiments/merge/results/tables/kv_mixed_summary.csv) · [kv_mixed_checks](../experiments/merge/results/tables/kv_mixed_checks.csv) · [index_effect](../experiments/merge/results/tables/index_effect.csv)

---

<a id="impact"></a>

## How much reaches the model?

We measured an isolated invocation, a forward with that position replaced, and a forward with all eligible positions replaced. In two selected panels, 211 of 227 settings across 12 changes and 255 of 314 across eight more met the comparison criteria. We use a **±1% band for model time**. A setting can remain unresolved.

### Dilution and accumulation on Qwen2.5-3B

| Operation | vLLM | Local | One site | All 36 sites |
| :--- | :--- | ---: | ---: | ---: |
| SwiGLU · decode | [#29512](https://github.com/vllm-project/vllm/pull/29512) | −35.71% | +0.06% | −1.90% |
| Attention · 1 token | [#16828](https://github.com/vllm-project/vllm/pull/16828) | +112.87% | +1.29% | +47.22% |
| Attention · 2 tokens | [#16828](https://github.com/vllm-project/vllm/pull/16828) | −88.28% | −2.27% | −81.73% |

Each baseline uses the parent throughout. The extracted SwiGLU call is in layer 19 with 128 cached tokens. For attention from Git, length stays at 2,048. All three point estimates switch sign at two query tokens. At one token the one-site interval spans +0.87% to +1.34%, crossing our 1% limit. Both all-site effects clear the limit. Runs use FP16 and batch one.

### Reversal as the replacement expands

![The horizontal axis counts GroupNorm calls replaced in execution order (Liger #1112 from Git, CUDA graph). Shading marks ±1%. Orange diamonds and teal circles mark confirmed losses and gains. Other outcomes are grey.](merge/figures/en-prefix.svg)

The first site slows down the network. Every measured prefix of 15 or more sites is faster. The remaining 52 sites alone save 24.04%. The same reversal was inconclusive in eager execution. In the wider deployment panels, a confirmed one-site versus all-site reversal occurred for just this PR.

**One site can also be enough.** In the T5 decoder at batch four, ONNX Runtime [#11053](https://github.com/microsoft/onnxruntime/pull/11053) adds 0.188%, 1.613% and 0.162% at lengths 1,023, 1,024 and 1,025. These are warm forward times. They exclude service queues and network traffic.

Data and methods    [transfer_settings](../experiments/merge/results/tables/transfer_settings.csv) · [model_settings](../experiments/merge/results/tables/model_settings.csv) · [gn_prefix_curves](../experiments/merge/results/tables/gn_prefix_curves.csv) · [gn_prefix_estimates](../experiments/merge/results/tables/gn_prefix_estimates.csv) · [zoo_transport](../experiments/merge/results/tables/zoo_transport.csv)

---

<a id="testing"></a>

## What should a maintainer test before merging?

**A counterexample can disappear in the average.** For ONNX Runtime [#11053](https://github.com/microsoft/onnxruntime/pull/11053), all 18 published sizes improved on our A100. Four of 16 additional inputs regressed. Adding the worst input at **67.09× its parent latency** still left a 1.179× geometric mean speedup in the screen. The project reported a customer slowdown in [#11187](https://github.com/microsoft/onnxruntime/pull/11187). Those inputs remain unknown.

**Can better input selection suffice?** In the separate extension, eight changes passed both published and local panels using a mean speedup of at least 1.10× and a 20% per-input cap. Five regressed elsewhere. For four, all 65,535 nonempty subsets of 16 extra tests, when added to the original panel, preserved a 1.10× gain by both geometric mean and summed median time. Checking individual tests exposed the losses.

### With two more operator tests per PR

For 39 later passes, stop at the first alarm in a list of 16 extra tests. Count a hit only if that input confirms twice. Values count changes located out of ten. Random draws use exact expectations without replacement.

| Order | One test | Two | Five | Seconds at two |
| :--- | ---: | ---: | ---: | ---: |
| Uniform draw | 1.38 | 2.59 | 5.42 | 6.8 |
| Smallest | 3.00 | 3.00 | 4.00 | 6.1 |
| Largest | 1.00 | 1.00 | 4.00 | 11.9 |
| Both extremes | 3.00 | 4.00 | 5.00 | 10.4 |
| Boundary | 1.00 | 2.00 | 5.00 | 5.6 |
| Execution path | 1.00 | 4.00 | 5.00 | 9.5 |

Seconds cover screening across 39 PRs. On the separate OneFlow and Paddle panel, grouping by observed launches locates six of eight with two tests, but only two with 100 ms per PR including capture. Extreme sizes locate five under both budgets. **No order consistently wins.**

### Selecting a deployment is only the first step

Four of seven later admitted PRs studied in models have a model regression. In retrospective replay, testing two deployments per PR by extreme operator size reaches an expected 3.50 of those four. Requiring a local slowdown above 20% on the same deployment locates only 1.50. All seven slower settings of PyTorch [#144679](https://github.com/pytorch/pytorch/pull/144679) fall below this local threshold.

**Before merging**, record the actual path and workload, cover changed branches on both sides of boundaries, confirm warnings on the same inputs and measure the intended replacement scope. We fixed the software and locked the SM clock at 1,215 MHz on one A100-SXM4-40GB. Other devices remain untested.

Data and methods    [augment_panels](../experiments/merge/results/tables/augment_panels.csv) · [augment_sum_panels](../experiments/merge/results/tables/augment_sum_panels.csv) · [AUGMENT.md](../experiments/merge/AUGMENT.md) · [frontier_decisions](../experiments/merge/results/tables/frontier_decisions.csv) · [deployment_budget_summary](../experiments/merge/results/tables/deployment_budget_summary.csv) · [deployment_warning_settings](../experiments/merge/results/tables/deployment_warning_settings.csv) · [framework_policies](../experiments/merge/results/tables/framework_policies.csv) · [fw_budget_limits](../experiments/merge/results/tables/fw_budget_limits.csv)

