<a id="brief"></a>

# When GPU Kernel Optimizations Regress

An Empirical Study of Workload Sensitivity and Model-Level Impact

## 一次通过性能测试的改动，值得合并吗？

**A100 实测。** 按 PR 去重，14 个仓库共登记 174 项改动，164 项可比，125 项在开发输入上通过数值检查且加速至少 1.10×。**18 项在其他输入上确认回归，涉及 9 个仓库。** 其中 18 项的增量也超过 2 µs。各批取样不同，合计不代表总体发生率。

![横轴为新旧耗时比。列出所有首轮有留出报警的已放行 PR。每项只按首轮相对降速选一个输入，显示其后两轮中较小的中位比。实线为持平，虚线为慢 20%。灰叉表示该输入未确认。](merge/figures/alert-replication.svg)

[Liger-Kernel #1112](https://github.com/linkedin/Liger-Kernel/pull/1112) 改写了 GroupNorm。重放七组公开测试，三轮均约 1.26×。在 ResNet-50 上，只替换第一处，前向耗时增加 **2.85%**。替换全部 53 处，耗时却减少 **20.73%**。两次均用相同的提取实现、全旧基线和单张 288 × 288 图像。

**合并前应补测实际执行路径，并在目标模型上核对计划替换的全部位置。**

数据与方法　[counts](../experiments/merge/results/tables/counts.csv) · [transport_prs](../experiments/merge/results/tables/transport_prs.csv) · [group_mechanism_gates](../experiments/merge/results/tables/group_mechanism_gates.csv) · [model_baselines](../experiments/merge/results/tables/model_baselines.csv) · [frontier_counts](../experiments/merge/results/tables/frontier_counts.csv) · [frontier_inventory](../experiments/merge/results/tables/frontier_inventory.csv) · [confirmation_cards](../experiments/merge/results/tables/confirmation_cards.csv) · [ALERTS.md](../experiments/merge/ALERTS.md)

---

<a id="changes"></a>

## RQ1　换一个输入，收益还在吗？

研究单位为一次上游代码改动。在同一硬件和软件栈上，比较修改前后的 GPU 推理实现。一次通过指在指定数值容差下验证正确性，且开发输入上测得加速比至少 1.10×。这一门槛是为了重放维护者可能作出的决定。仅凭合并记录无法知道项目是否执行过同样的检查。

| 样本 | 尝试 | 可比 | 放行 | 回归 | 回归输入 / 留出 | 三轮均放行时 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| A　旧试点保留 | 17 | 17 | 14 | 2 | 5 / 158 | 2 / 14 |
| A　此前短列表 | 8 | 8 | 6 | 0 | 0 / 18 | 0 / 6 |
| A　新增 | 35 | 35 | 30 | 4 | 6 / 301 | 4 / 29 |
| A　合计 | 60 | 60 | 50 | 6 | 11 / 477 | 6 / 49 |
| B　FlagGems | 34 | 26 | 20 | 2 | 5 / 240 | 2 / 20 |

末列为确认回归的 PR 数除以三轮都满足开发门槛的 PR 数。若同一 PR 有四个回归输入，在 PR 列仍只计一项。A 的合计包含前面三行。

### 固定评价规则，分开筛查和确认

令 r 为新旧耗时比，越小越快。每轮先算配对比值再取中位数。第 0 轮用开发输入作决定，再用其他输入补测，r > 1.20 时报警。完整复测所有留出输入，包括未报警的输入。在两个新进程中，同一输入的 95% 配对区间下界都超过 1.20 才算**确认回归**。区间描述给定输入下的时序波动。

### 32 个原试点与新样本的关系

[公开任务库](https://github.com/IBM/swe-kernel-bench/tree/d3c2fb0179f9de8ab242b6b83eeb4da96a1797b1) 的 160 个任务中，按架构、推理适用性、历史比较对象与 PR 去重等条件保留 60 项。原试点完成 32 项，9 项超出推理范围，6 项缺少合适历史对照。保留的 17 项重测后，开发决定 17/17 一致，85 个原留出输入的回归判断全部一致。另有两次未完成尝试始终单列。

**独立性。** A 的 4 个新增回归来自 35 项新改动。另两项是已知案例。B 来自独立仓库历史，两项均为跨轴归约。不能把同一代码家族、输入数量和重复计时当作独立样本量。

数据与方法　[COHORT.md](../experiments/merge/COHORT.md) · [BRIDGE.md](../experiments/merge/BRIDGE.md) · [HISTORY.md](../experiments/merge/HISTORY.md) · [frame.csv](../experiments/merge/frame.csv) · [original_prs](../experiments/merge/results/tables/original_prs.csv) · [original_matched](../experiments/merge/results/tables/original_matched.csv) · [counts](../experiments/merge/results/tables/counts.csv) · [stats.py](../experiments/merge/stats.py)

---

<a id="brief-inventory"></a>

## 从最初的两个案例，扩展到多少种独立改动？

11 批样本涉及 14 个仓库、110 个提交账号。按 PR 链接去重，登记 174 项，164 项可比，125 项达到各组放行门槛，**18 项在额外输入上确认回归**。这是核算不同实验中观察到的案例数。不能据此估计开源优化的总体回归率。

| 采样来源 | 登记 | 可比 | 放行 | 回归 | 加 2 µs | 回归输入 / 留出 | 三轮放行时 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A　任务提取 | 60 | 60 | 50 | 6 | 6 | 11 / 477 | 6 / 49 |
| B　FlagGems | 34 | 26 | 20 | 2 | 2 | 5 / 240 | 2 / 20 |
| C　FlashInfer | 6 | 6 | 3 | 0 | 0 | 0 / 36 | 0 / 3 |
| D　注意力 | 14 | 14 | 9 | 0 | 0 | 0 / 108 | 0 / 9 |
| E　CUDA | 6 | 6 | 4 | 1 | 1 | 3 / 48 | 1 / 4 |
| F　独立项目 | 3 | 3 | 1 | 0 | 0 | 0 / 12 | 0 / 1 |
| I　llama.cpp | 9 | 7 | 4 | 1 | 1 | 3 / 64 | 1 / 4 |
| J　ONNX Runtime | 20 | 20 | 15 | 3 | 3 | 6 / 240 | 3 / 15 |
| K　PyTorch 归一化 | 8 | 8 | 7 | 3 | 3 | 7 / 112 | 3 / 7 |
| L　PyTorch 其他 | 7 | 7 | 6 | 2 | 2 | 5 / 96 | 2 / 6 |
| M　LMDeploy | 8 | 8 | 7 | 1 | 1 | 1 / 112 | 1 / 7 |
| 首批去重 | 122 | 114 | 86 | 8 | 8 | 16 / 909 | 8 / 85 |
| 新增合计 | 52 | 50 | 39 | 10 | 10 | 22 / 624 | 10 / 39 |

**独立性检验。** 回归涉及 9 个仓库、17 个账号。若任意两项都不能重复账号或仓库，最多可取 9 项。同时要求三轮都放行且绝对回归也超过 2 µs，还有 9 项可以这样选。不同账号和仓库仍可能使用相近的实现。

**排除原项目。** 事后去掉 A 组和原试点涉及的六个仓库，仍有 60 项放行、12 项回归，涉及 5 个仓库。把排除范围扩大到同一 GitHub 所有者后，仍有 47 项放行、7 项回归。

A 到 F 保留分组原数，汇总时去掉 E 重复的 vLLM #20331。I 到 M 为另一批 52 项，每项另测 16 个输入。I 用直接调用，J 到 M 用 CUDA 图。末列为三轮均放行时的回归数与放行数。G 和 H 是 CUB 补充研究，单位不同。159 项有 GitHub 合并记录，15 项由 PyTorch 主线提交验证落地。

数据与方法　[FRONTIER.md](../experiments/merge/FRONTIER.md) · [change_index](../experiments/merge/results/tables/change_index.csv) · [workload_index](../experiments/merge/results/tables/workload_index.csv) · [RESULT_INDEX.md](../experiments/merge/RESULT_INDEX.md) · [frontier_counts](../experiments/merge/results/tables/frontier_counts.csv) · [ACCOUNTS.md](../experiments/merge/ACCOUNTS.md) · [account_counts](../experiments/merge/results/tables/account_counts.csv) · [accounts.csv](../experiments/merge/accounts.csv) · [PILOT_OVERLAP.md](../experiments/merge/PILOT_OVERLAP.md) · [pilot_exclusions](../experiments/merge/results/tables/pilot_exclusions.csv)

---

<a id="brief-mapped"></a>

## 公开对比和 A100 重测都达标，仍能找到回归吗？

只看 I 到 M。先从 52 份 PR 正文中匹配出 16 份可按尺寸重放的算子级比较。将开发门槛从一个输入扩成整组，要求几何平均加速 ≥ 1.10× 且最差一项耗时增加 ≤ 20%。分别对原文数字与本机测量做判断。额外 16 个输入始终独立于这组比较。

| 证据与开发门槛 | 登记 | 可比 | 放行 | 回归 | 加 2 µs | 三轮放行时 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 单点 · 完整清单 | 52 | 50 | 39 | 10 | 10 | 10 / 39 |
| 单点 · 可对应公开尺寸 | 16 | 14 | 11 | 3 | 3 | 3 / 11 |
| 整组 · 可对应公开尺寸 | 16 | 14 | 11 | 3 | 3 | 3 / 11 |
| 整组 · 排除近似值 | 14 | 12 | 9 | 3 | 3 | 3 / 9 |
| 整组 · 原文也达标 | 13 | 12 | 9 | 3 | 3 | 3 / 9 |
| 再排除已知不同基线 | 10 | 9 | 7 | 3 | 3 | 3 / 7 |

**最接近开发者问题的子集。** 原文达标、本机整组也放行的 9 项中，有 3 项在其他输入上出现确认回归。下表逐项列出。多台设备时给出各自几何平均的范围，每台都必须达标。末列为 16 个额外输入中的回归个数。

| 改动 | 公开尺寸 | 原文倍数 | 本机倍数 | 三轮均放行 | 回归输入 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [I #10441](https://github.com/ggml-org/llama.cpp/pull/10441) | 3 | 21.03 | 17.068 | 是 | 0 |
| [J #4233](https://github.com/microsoft/onnxruntime/pull/4233) | 3 | 1.90 | 1.302 | 是 | 0 |
| [J #10891](https://github.com/microsoft/onnxruntime/pull/10891) | 2 | 1.57 | 1.518 | 是 | 0 |
| [J #11053](https://github.com/microsoft/onnxruntime/pull/11053) | 18 | 4.30 | 1.503 | 是 | 4 |
| [K #46170](https://github.com/pytorch/pytorch/pull/46170) | 3 | 1.14 | 1.403 | 是 | 2 |
| [K #122970](https://github.com/pytorch/pytorch/pull/122970) | 10 | 1.21 | 1.203 | 是 | 3 |
| [L #103314](https://github.com/pytorch/pytorch/pull/103314) | 12 | 1.36 | 1.254 | 是 | 0 |
| [L #115013](https://github.com/pytorch/pytorch/pull/115013) | 28 | 1.99 | 1.906 | 是 | 0 |
| [L #125362](https://github.com/pytorch/pytorch/pull/125362) | 28 | 1.25 | 1.356 | 是 | 0 |

**公开证据的限制。** 这里能复核正文里的数据和当前机器上的结果。作者实际测试集、CI 决策、分布和旧基线可能不同。原文可在合并后编辑。只做了一轮辅助标注，可能漏掉外链、图片或讨论中的数字。文中另列未放行、撤回与仅作诊断的比较。

数据与方法　[REVIEW_EVIDENCE.md](../experiments/merge/REVIEW_EVIDENCE.md) · [review_counts](../experiments/merge/results/tables/review_counts.csv) · [review_panels](../experiments/merge/results/tables/review_panels.csv) · [review_matched](../experiments/merge/results/tables/review_matched.csv) · [review_claims.csv](../experiments/merge/review_claims.csv) · [review_pairs.csv](../experiments/merge/review_pairs.csv)

---

<a id="evidence"></a>

## 用原始代码能复现多少，作者报告过什么？

对 A 的全部六个回归逐一取得合并提交和第一父提交。在相同的 71 个输入上交错测量提取版前后、Git 版前后和重复的 Git 旧版。六项在两种来源上都达到开发门槛。公开任务的 11 个回归输入全部在提取版重现，换回 Git 实现后还剩 **8 个，涉及 5 项改动**。

| 原始 PR | 操作 | 输入 | Git 加速 | 复现 / 原回归 | 同值复现 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| [TRT-LLM #6818](https://github.com/NVIDIA/TensorRT-LLM/pull/6818) | MoE 路由 | 12 | 4.74× | 0 / 3 | 未保留 |
| [FlashInfer #2752](https://github.com/flashinfer-ai/flashinfer/pull/2752) | Top‑P | 12 | 1.16× | 1 / 1 | 未保留 |
| [Liger #1112](https://github.com/linkedin/Liger-Kernel/pull/1112) | GroupNorm | 9 | 1.22× | 1 / 1 | 保留 |
| [vLLM #13321](https://github.com/vllm-project/vllm/pull/13321) | INT4 MoE | 11 | 2.16× | 1 / 1 | 未保留 |
| [vLLM #16828](https://github.com/vllm-project/vllm/pull/16828) | 分页注意力 | 11 | 3.30× | 4 / 4 | 保留 |
| [vLLM #20331](https://github.com/vllm-project/vllm/pull/20331) | INT8 | 16 | 1.26× | 1 / 1 | 保留 |

“同值复现”还要求开发输入和至少一个复现输入的两端按来源逐值相同。#2752 的回归输入与 #13321 的开发输入不满足此条件。#6818 在 Git 发布式构建上没有复现。算子模型、调用接口或同步方式的改变足以影响对回归的判断。

### 正文出现前后数值，证据会更强吗？

A 新增的 35 项中，20 项在 PR 正文可读到前后性能数字，其中 17 项达到研究门槛，3 项回归。进一步要求含算子层数字，14 项中 11 项达到门槛，只有 1 项回归。B 的两项回归在正文中均未找到可比数字。缺失数字可能来自外链、截图或披露不足。

> **推断边界**　这里只对已发现回归的六项换回 Git，无法据此推断提取过程漏掉多少回归。正文数据可能在合并后编辑。本文区分已合并、报告过性能、CI 有记录和本次重放达标。

数据与方法　[EVIDENCE.md](../experiments/merge/EVIDENCE.md) · [TRANSPORT.md](../experiments/merge/TRANSPORT.md) · [evidence_counts](../experiments/merge/results/tables/evidence_counts.csv) · [transport_cases](../experiments/merge/results/tables/transport_cases.csv) · [transport_prs](../experiments/merge/results/tables/transport_prs.csv) · [transport_bounds](../experiments/merge/results/tables/transport_bounds.csv)

---

<a id="fw-extended"></a>

## 两个新项目中，22 项放行，8 项确认回归

**独立扩样。** 另取 OneFlow 和 Paddle，按主线历史标题和改动文件筛选。114 条候选，40 个已合并 PR 有可提取的父版和合并版前向路径。每项固定一个开发输入和 16 个留出输入。单列此批，无需改变前 174 项的定义或标签。

| 项目 | 尝试 | 可比 | 放行 | 回归 | 校正 | 严检 | 慢点 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OneFlow | 12 | 12 | 6 | 1 | 1 | 0 | 3 |
| Paddle | 28 | 25 | 16 | 7 | 6 | 6 | 21 |
| 合计 | 40 | 37 | 22 | 8 | 7 | 6 | 24 |

开发输入在第 0 轮加速至少 1.10× 才放行。慢点要求同一留出输入在其余两个进程中，新版与旧版耗时比的区间下界都超过 1.20。352 个留出输入中，24 个满足，涉及 8 个 PR。8 项在两个复测进程的开发输入上也都过线，各自至少有一个慢点增时下界超过 2 µs。

| PR | 算子 | 依据 | 开发加速 | 快点 | 慢点 | 严检慢点 | 最慢比 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| [#6869](https://github.com/Oneflow-Inc/oneflow/pull/6869) | PReLU | 代理 | 1.36× | 4 | 3 | 0 | 1.38× |
| [#31821](https://github.com/PaddlePaddle/Paddle/pull/31821) | Softmax | 代理 | 1.21× | 1 | 2 | 0 | 1.29× |
| [#38602](https://github.com/PaddlePaddle/Paddle/pull/38602) | Softmax | 配对 | 2.22× | 2 | 1 | 1 | 1.96× |
| [#40941](https://github.com/PaddlePaddle/Paddle/pull/40941) | TopK | 配对 | 26.48× | 6 | 2 | 2 | 1.92× |
| [#72225](https://github.com/PaddlePaddle/Paddle/pull/72225) | Gather | 配对 | 3.14× | 0 | 8 | 7 | 1.56× |
| [#72623](https://github.com/PaddlePaddle/Paddle/pull/72623) | GatherND | 尺寸 | 4.76× | 12 | 3 | 2 | 1.44× |
| [#78321](https://github.com/PaddlePaddle/Paddle/pull/78321) | LayerNorm | 开关 | 1.87× | 2 | 2 | 2 | 1.68× |
| [#78409](https://github.com/PaddlePaddle/Paddle/pull/78409) | TopK | 配对 | 1.75× | 12 | 3 | 3 | 1.54× |

快点要求两轮区间上界都低于 1 / 1.10。最慢比为三轮配对比中位数的最大值。**7 个 PR 在留出集中同时有快点和慢点。** 配对指有原作者前后耗时和匹配的维度、精度。尺寸或开关存在额外假设。代理来自改动目标。均不保证曾在相同环境通过项目 CI。

校正采用全表同时单侧界。严检还要求两份旧版、绝对增时与基线稳定同时满足。计时使用 A100 图回放。两项目选择和算子覆盖有偏，个别 PR 共享实现，不能据此推算总体回归率。

数据与方法　[FRAMEWORKS.md](../experiments/merge/FRAMEWORKS.md) · [FRAMEWORK_EXEC.md](../experiments/merge/FRAMEWORK_EXEC.md) · [framework_changes](../experiments/merge/results/tables/framework_changes.csv) · [framework_summary](../experiments/merge/results/tables/framework_summary.csv) · [framework_inputs](../experiments/merge/results/tables/framework_inputs.csv)

---

<a id="fw-paired"></a>

## 公开输入逐个都快，另外 16 个还安全吗？

**更接近开发者实际展示的证据。** Paddle 的 11 个 PR 给出了可配对的原版与优化版耗时，找到 90 个能映射的配置。每个配置在原表和本机图回放中都加速至少 1.10× 且整套测试有效，剩下 6 个 PR，共 47 个配置。另测 96 个配置，3 个 PR 出现共 6 个确认回归。

![每格一个输入，数字为对应清单中的编号，颜色按 A100 两轮同点复测。空白处表示公开行数较少。仅画出有回归的三项。](merge/figures/framework-pairs.svg)

| PR | 公开数 | 原表最低 | 本机最低 | 最慢留出输入 | 耗时比 | 增时 µs |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| [#38602](https://github.com/PaddlePaddle/Paddle/pull/38602) | 4 | 2.16× | 1.27× | 1 × 4,096 × 128，轴 1 | 1.96× | 84.0 |
| [#40941](https://github.com/PaddlePaddle/Paddle/pull/40941) | 3 | 22.03× | 24.85× | 32,768 个值，取 1 | 1.92× | 75.8 |
| [#78409](https://github.com/PaddlePaddle/Paddle/pull/78409) | 10 | 1.31× | 1.55× | 512 × 3,000，取 16 | 1.54× | 46.1 |

两列最低加速分别来自原报告和第 0 轮。后三列为 FP32 留出输入和三轮配对中位数。47 个公开输入的加速和 6 个留出慢点在更保守的同时检验下仍成立。另 3 项没有确认回归，分别为 LogSoftmax、PReLU 和 RMSNorm。

**边界。** 原作者的数值没有本研究的区间。#40941 报告用 V100。#78409 只选其 A100 表中双方支持的 FP32 行，1 < k < 行宽 / 4。采用两版都能执行的前向绑定、合成数值和相同工具链。留出与公开清单在每个 PR 内互斥，不同 PR 可以出现同一尺寸。

数据与方法　[FW_EVIDENCE.md](../experiments/merge/FW_EVIDENCE.md) · [fw_public_numbers.csv](../experiments/merge/fw_public_numbers.csv) · [fw_published_panels](../experiments/merge/results/tables/fw_published_panels.csv) · [fw_published_gates](../experiments/merge/results/tables/fw_published_gates.csv) · [framework_inputs](../experiments/merge/results/tables/framework_inputs.csv)

---

<a id="strict-review"></a>

## 回归结论对计时波动和判据有多敏感？

固定同一批 125 个放行 PR 和 1,533 个留出输入。每一行都从原判据出发，要求在同一输入上成立。前三列分别是早期、后续和合计的回归 PR 数，最后一列计回归输入数。

| 附加要求 | A–F | I–M | 合计 | 输入 |
| :--- | ---: | ---: | ---: | ---: |
| 原判据 | 8 | 10 | 18 | 38 |
| 同一输入还需增时 > 2 µs | 8 | 10 | 18 | 38 |
| 同一输入还需增时 > 5 µs | 7 | 8 | 15 | 35 |
| 同一输入还需增时 > 10 µs | 6 | 5 | 11 | 26 |
| 同一输入还需增时 > 20 µs | 5 | 4 | 9 | 18 |
| 首轮区间下界也须超过 1.20 | 8 | 10 | 18 | 38 |
| 分先后顺序和前后半段均变慢 | 8 | 10 | 18 | 38 |
| 全部输入作多重比较校正 | 8 | 9 | 17 | 37 |
| 校正后还需增时 > 2 µs | 8 | 9 | 17 | 37 |

**顺序与对照。** 每轮取 31 个随机排列的计时块。先按旧版先测或后测分组，再单独检查最早和最晚各 15 个块。每种分组的中位耗时比都须超过 1.20，两轮复测各自满足。I–M 另有重复旧版对照，624 个输入中未确认回归。

**多重比较。** 把未放行、重复和撤回项也计入校正，涵盖 2,170 个计划输入、两轮复测和相对与绝对两个量。对每个中位数分配 0.05 / 8,680 的单侧尾概率，按二项分布取第 4 小值作下界，即至少 28 个块过线。计时块独立且中位数稳定的假设可能受序列相关影响。本项只检验稳健性。

**唯一改变的是 [LMDeploy #4529](https://github.com/InternLM/lmdeploy/pull/4529)。** 在单 token 输入下，两轮中位比均为 1.231。分别有 29 和 27 个块超过 1.20，第二轮校正下界为 1.154。因此保留这项主结果，同时标出证据对判据敏感。

数据与方法　[SIMULTANEOUS.md](../experiments/merge/SIMULTANEOUS.md) · [simultaneous_counts](../experiments/merge/results/tables/simultaneous_counts.csv) · [simultaneous_inputs](../experiments/merge/results/tables/simultaneous_inputs.csv) · [CRITERIA.md](../experiments/merge/CRITERIA.md) · [FRAME_COUNTS.md](../experiments/merge/FRAME_COUNTS.md) · [criteria_counts](../experiments/merge/results/tables/criteria_counts.csv)

---

<a id="same-data"></a>

## 已经测完所有输入，平均加速还会掩盖回归吗？

125 个放行 PR 中，34 项在全部额外输入上都能确认加速至少 1.10×。18 项同时有确认加速和回归。现在**测完同一份补充清单**，只改汇总方式。第 0 轮用全部额外输入重新决定是否放行，第 1、2 轮独立复核。

![几何平均过关却有确认回归的全部七项。每行两个点来自同一轮同一批输入。横轴取对数。](merge/figures/same-data.svg)

| 补测后的条件 | 全部放行 | 漏报 | 误拦 | 后批放行 | 漏报 | 误拦 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 几何平均 | 99 | 7 | 15 | 29 | 4 | 4 |
| 耗时求和 | 103 | 10 | 14 | 28 | 4 | 5 |
| 单项上限 | 106 | 0 | 1 | 28 | 0 | 1 |
| 几何平均 + 上限 | 91 | 0 | 16 | 24 | 0 | 5 |
| 耗时求和 + 上限 | 92 | 0 | 15 | 23 | 0 | 6 |
| 逐项加速 | 36 | 0 | 71 | 2 | 0 | 27 |

漏报是放行后有确认回归的 PR，误拦是筛下却无确认回归的 PR。全部 125 项中有 18 项回归，后批 39 项有 10 项。后批每项均有 16 个额外输入。

几何平均要求各输入加速比的几何平均 ≥ 1.10×。耗时求和将各输入旧版中位数求和，再除以新版之和，仍要求 ≥ 1.10×。单项上限要求每项增时 ≤ 20%。逐项加速则要求每项都加速 ≥ 1.10×。

**整组加速，单项回归。** 图中有 5 项即使对两轮复测的上下界一起校正，几何平均仍达标，某个输入仍慢逾 20%。PyTorch [#43354](https://github.com/pytorch/pytorch/pull/43354) 加入重复旧版后，平均加速下界为 4.16×，一个输入的耗时比下界为 5.21。

这是看过数据后的分析。完整筛查在这里能报出全部 18 项，不能保证下一批输入也如此。

数据与方法　[RETENTION.md](../experiments/merge/RETENTION.md) · [retention_gates](../experiments/merge/results/tables/retention_gates.csv) · [retention_changes](../experiments/merge/results/tables/retention_changes.csv) · [retention_summary](../experiments/merge/results/tables/retention_summary.csv) · [check_retention.py](../experiments/merge/check_retention.py)

---

<a id="width-misses"></a>

## 多测了十四个输入，为什么仍漏掉约四项回归？

后批 39 个放行 PR 各有 16 个额外输入。每项均匀无放回抽 k 个，全部测完，只要求第 0 轮几何平均加速 ≥ 1.10×。当 k 从 2 增至 16，**同样约四项漏报，原因从没选到变成已经报警却被平均掉**。

![横轴为每个 PR 补测的输入数。图中只统计有确认回归、按平均加速仍放行的 PR。两种漏报相加为柱高。](merge/figures/width-misses.svg)

| 补测数 | 未选到 | 已报警 | 漏报 | 误拦 | 加上限后漏报 | 加上限后误拦 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.50 | 0.00 | 3.50 | 11.38 | 3.50 | 11.38 |
| 2 | 3.83 | 0.37 | 4.20 | 8.07 | 3.82 | 8.08 |
| 4 | 2.81 | 1.14 | 3.95 | 5.73 | 2.78 | 5.80 |
| 8 | 1.49 | 2.32 | 3.80 | 4.62 | 1.43 | 4.87 |
| 12 | 0.59 | 3.14 | 3.73 | 4.18 | 0.56 | 4.72 |
| 16 | 0.00 | 4.00 | 4.00 | 4.00 | 0.00 | 5.00 |

漏报以 10 个确认回归的 PR 为分母，误拦以其余 29 项为分母，指未确认回归却被拒的改动。这些改动也可能确实加速不足。每栏是枚举所有等大子集所得的 PR 数期望。加上限指同时要求每个已测输入增时不超过 20%。

**只调平均加速门槛能否达到同一结果？** 全测时，加上限拦下 10 个回归和另外 5 项。在这 5 项的误拦预算内，事先知道全部确认结果来选一个全局平均加速门槛，最多拦下 6 个回归。允许随机混合门槛，期望上限为 6.8 个。

这项事后分析沿用相同的首轮计时与独立确认。9 个公开报告和本机重放均达标的 PR 中，3 个回归只看 16 项平均值就能拦下。这批数据没有证明增加覆盖无效。

数据与方法　[WIDTH.md](../experiments/merge/WIDTH.md) · [width_summary](../experiments/merge/results/tables/width_summary.csv) · [width_bounds](../experiments/merge/results/tables/width_bounds.csv) · [check_width.py](../experiments/merge/check_width.py)

---

<a id="add-slowest"></a>

## 把最慢的反例放回原表，平均加速仍然达标

保留所有可配对公开输入。本机和原报告都满足几何平均加速至少 1.10 倍且没有一项慢逾 20%。后批 9 项有 3 项另有回归，两个新框架的 8 项有 5 项另有回归。现在为每个 PR 挑最能降低本机平均加速的额外输入。

![首轮实测。G 为几何平均加速，T 为父版总耗时除以合并版总耗时。先保留原表，再挑任意非空子集。](merge/figures/merge-augmentation.svg)

**每个 PR 只加一个反例，3 项和 5 项全部仍过平均门槛。** 例如 ORT #11053，初测最慢输入为旧版的 67.09 倍，与原 18 项一起算仍加速 1.179 倍。逐项检查就能报出，换总耗时也降到 1.092 倍。

**任意加测也有漏检。** 每项 16 个额外输入，穷举 65,535 个非空子集。4 项 Paddle 改动在两种汇总下都始终达标，逐项看却各有确认回归。图中每列独立取最不利的组合，T 按每项各运行一次估算。项目实际 CI 未必按这些规则决策。

数据与方法　[AUGMENT.md](../experiments/merge/AUGMENT.md) · [AUGMENT_SUM.md](../experiments/merge/AUGMENT_SUM.md) · [augment_panels](../experiments/merge/results/tables/augment_panels.csv) · [augment_sum_panels](../experiments/merge/results/tables/augment_sum_panels.csv) · [augment_curves](../experiments/merge/results/tables/augment_curves.csv) · [augment_sum_curves](../experiments/merge/results/tables/augment_sum_curves.csv)

---

<a id="budget"></a>

## 提高加速门槛，还是多测两个输入？

**先固定当前已放行的改动。** A 有 50 项，其中 6 项确认回归。这 6 项里，最大的开发加速约为 3.31×。如果单靠提高门槛挡下全部 6 项，即使事后知道结果，也至少要同时拒绝 **27 / 44** 项没有确认回归的改动。只看新增样本，这一代价为 8 / 26。未确认只针对当前留出输入。

### 每项最多补测两个输入，第一次报警就停止

| 优先规则 | A 命中 | A 定位 | A 误报 | A 秒 | B 定位 | B 秒 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 最小 | 3.00 | 3.00 | 0.00 | 342.1 | 0.00 | 20.2 |
| 最大 | 0.00 | 0.00 | 0.00 | 381.5 | 0.00 | 30.1 |
| 大小交替 | 2.00 | 2.00 | 0.00 | 364.3 | 0.00 | 26.4 |
| 边界优先 | 2.00 | 2.00 | 0.00 | 364.9 | 0.00 | 24.8 |
| 路径优先 | 2.00 | 1.00 | 0.00 | 367.9 | 2.00 | 25.8 |
| 随机 | 2.23 | 1.88 | 0.00 | 358.9 | 0.77 | 31.8 |

**命中**只要求报警的 PR 确实存在回归。**定位**还要求报警的输入本身能通过两轮确认。误报指其余 PR 却触发报警。A、B 的可定位上限分别为 6、2。随机按无放回顺序计算精确期望，其余为固定排序。路径优先尝试覆盖另一种语义分支，边界优先考虑分块或整除关系。

### 选中正确 PR 也可能没有找到证据

[vLLM #13321](https://github.com/vllm-project/vllm/pull/13321) 按路径优先先试宽度 1,024、分组 64。筛查 r 为 1.207，随后只有 1.138 和 1.179。真实回归输入排在第五。即使给五个名额，只要报警即停仍然无法定位。实践中应先复核报警，未确认时继续使用剩余预算。

**预算的单位。** 秒数取全部放行改动的增量成本，包括输入生成、热身、校验与计时。最小优先在 A 的 342 秒中，有约 300 秒来自一项旧代码开销极大的改动。输入数相同，时间开销可以相差很多。

数据与方法　[policies](../experiments/merge/results/tables/policies.csv) · [policy_prs](../experiments/merge/results/tables/policy_prs.csv) · [counts](../experiments/merge/results/tables/counts.csv) · [prs](../experiments/merge/results/tables/prs.csv) · [pairs](../experiments/merge/results/tables/pairs.csv)

---

<a id="brief-recheck"></a>

## 转到另一批 PR，按相同测试配额重放

I 到 M 共 39 个放行 PR，其中 10 个确认回归。每项有 16 个额外输入。首报即停，前四列按补测配额统计能定位到确认输入的 PR 数。后四列都用两项配额。命中只要求首报的 PR 确有回归。误拦为有报警但在 16 项内未确认回归的 PR 数。随机取无放回精确期望。

| 顺序 | 定位 1 | 定位 2 | 定位 3 | 定位 5 | 命中 | 误拦 | 上限 | 秒 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 最小优先 | 3 | 3 | 4 | 4 | 3 | 0 | 0 | 6.1 |
| 最大优先 | 1 | 1 | 4 | 4 | 1 | 0 | 0 | 11.9 |
| 两端交替 | 3 | 4 | 4 | 5 | 4 | 0 | 0 | 10.4 |
| 边界优先 | 1 | 2 | 4 | 5 | 2 | 0 | 0 | 5.6 |
| 路径优先 | 1 | 4 | 4 | 5 | 5 | 0 | 0 | 9.5 |
| 均匀随机 | 1.38 | 2.59 | 3.66 | 5.42 | 2.83 | 0.12 | 0.12 | 6.8 |

只提高开发加速门槛，若要拦下所有确认回归，至少还会拦下 25 个未确认回归的 PR。表中上限允许事后知道所有标签，随机混合两道加速门槛，在同样的预期误拦数下最多能命中多少个 PR。该方案无需补测，不能直接给出复现输入。A 到 F 上预选的两项顺序是最小优先。

### 每次报警都付两轮复核成本，未证实则继续测

| 顺序 | 定位 2 | 复测次 | 总秒 | 限 0.25 秒 | 限 1 秒 | 限 5 秒 | 加 2 µs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 最小优先 | 3 | 6 | 6.4 | 3 | 8 | 10 | 3 |
| 最大优先 | 1 | 2 | 12.2 | 1 | 6 | 10 | 1 |
| 两端交替 | 4 | 8 | 11.1 | 3 | 9 | 10 | 4 |
| 边界优先 | 2 | 4 | 5.9 | 2 | 9 | 10 | 2 |
| 路径优先 | 4 | 10 | 10.3 | 2 | 9 | 10 | 4 |
| 均匀随机 | 2.60 | 5.93 | 7.2 | 1.49 | 7.96 | 9.96 | 2.60 |

前三列用两个不同输入的配额。接着改成每个 PR 限时，超时的测量计费但不能定位。末列为两项配额并要求绝对差也超过 2 µs。随机两项的定位数中央 95% 范围为 0 至 5。在 210 个固定顺序、预算和判据组合中，0 个在同时校正后达到 0.05 界限。比较仅针对这些固定记录，尚无通用优势的证据。

数据与方法　[FRONTIER.md](../experiments/merge/FRONTIER.md) · [CHARGE.md](../experiments/merge/CHARGE.md) · [frontier_decisions](../experiments/merge/results/tables/frontier_decisions.csv) · [charge_summary](../experiments/merge/results/tables/charge_summary.csv) · [charge_decisions](../experiments/merge/results/tables/charge_decisions.csv)

---

<a id="sites"></a>

## 按调用位置选两个测试，能预测整模表现吗？

目标是预测一次前向的全网耗时变化。在 3 个 PR、6 个模型、19 个设置中，把 974 个调用位置按形状、步幅、精度和参数归并为 175 类。每类取六份真实激活。只在筛查轮估计单次差值，乘以调用次数，按类相加后除以旧整模时间。未测类别的差值暂记零。

| 排序 | 测 1 类 | 测 2 类 | 限 1 秒 | 限 2 秒 | 定位 | 计时秒 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 首次出现 | 5.12 | 5.33 | 5.05 | 5.33 | 66.7% | 0.458 |
| 最小 | 4.26 | 4.03 | 4.14 | 4.03 | 16.7% | 0.326 |
| 最大 | 4.76 | 4.67 | 4.67 | 5.03 | 87.5% | 0.554 |
| 大小交替 | 4.26 | 4.62 | 4.24 | 4.62 | 54.2% | 0.448 |
| 边界 | 4.26 | 4.67 | 4.29 | 4.67 | 54.2% | 0.443 |
| 频次 | 4.16 | 4.43 | 4.61 | 4.43 | 75.0% | 0.338 |
| 总元素量 | 4.26 | 2.25 | 4.36 | 3.49 | 81.2% | 0.563 |
| 随机 | 4.06 | 3.73 | 4.07 | 3.80 | 53.0% | 0.401 |

前四列为全换预测的平均绝对误差，单位是百分点，越小越好。先在每个模型内平均，再等权平均各模型，最后等权平均 PR。随机结果来自所有可能组合的精确期望。限时测试最多测两类，计入预热和捕获，超时测量无效。最后两列均为不限时测两类，定位按有局部回归的设置汇总，计时不含图捕获和热身。

### 固定次数和固定时间的答案不同

**两项配额。** 按每类元素数乘以调用频次排序，误差由随机的 3.73 降到 2.25 个百分点。约 91% 的改进来自 GroupNorm。只想定位一个实际回归时，优先最大形状更好。只测一类时，总元素量优先输给随机。

**限时复核。** 上限 1 秒，按总元素量的误差又高于随机。放宽到 2 秒，排序再次变化。这里按实测成本离线重放，未计追踪调用和数值校验的固定成本。一次排序在三个 PR 中的结果，不足以确立新的通用测试方法。

数据与方法　[SITES.md](../experiments/merge/SITES.md) · [SITE_TIME.md](../experiments/merge/SITE_TIME.md) · [site_settings](../experiments/merge/results/tables/site_settings.csv) · [site_policies](../experiments/merge/results/tables/site_policies.csv) · [site_time](../experiments/merge/results/tables/site_time.csv) · [site_time_settings](../experiments/merge/results/tables/site_time_settings.csv)

---

<a id="suite-flips"></a>

## 同一份正确性清单，72 个输入的结论为何翻转？

[llama.cpp #28713](https://github.com/ggml-org/llama.cpp/pull/28713) 合并前，[CUDA 作业的 Test 步骤](https://github.com/ggml-org/llama.cpp/actions/runs/37794678453/job/113406468120)在 T4 通过。按日志重建 533 条 Top‑K 记录，去重为 528 项。保留并列值和无穷值选项，重新生成随机输入。在 A100 上给正确性清单增加性能计时。同一构建、每项同一张量。

![取直接调用确认回归的全部输入，按行数分组，组内按直接调用耗时比排序。标记为三轮配对中位数的中位数。](merge/figures/suite-reversal.svg)

**直接调用慢的 72 项，图回放全部确认加速。** 72 项也都通过重复旧版检查、2 µs 下限与多重比较检验。去掉并列值及无穷值输入后还有 45 项。若额外要求新旧索引顺序逐次完全相同，仍有 21 项。

| 计时方式 | 清单加速 | 确认快 | 确认慢 | 示例旧 µs | 示例新 µs | 示例比 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 直接 | 1.85 | 275 | 72 | 37.89 | 79.87 | 2.108 |
| 图 | 2.37 | 347 | 0 | 77.82 | 65.54 | 0.842 |

前三列结果覆盖全部 528 项，加速为首轮几何平均。示例取直接调用耗时比最大的一项，2 行，每行 2,059 个值，k = 500。图回放中旧版变慢，新版变快。父版在流捕获时切换多行排序算法，不能把差别全部归给新版或少了一次主机提交。

**合并前先分清目标环境。** 给正确性输入加上计时可以发现风险，仍需分别覆盖实际使用的调用方式。这里没有把项目作业时间当作内核时间，也没有把这份清单算成 528 个独立 PR。

数据与方法　[SUITE_CI.md](../experiments/merge/SUITE_CI.md) · [SUITE.md](../experiments/merge/SUITE.md) · [SUITE_CHECKS.md](../experiments/merge/SUITE_CHECKS.md) · [suite_cells](../experiments/merge/results/tables/suite_cells.csv) · [suite_panels](../experiments/merge/results/tables/suite_panels.csv) · [suite_correctness](../experiments/merge/results/tables/suite_correctness.csv) · [topk_bridge](../experiments/merge/results/tables/topk_bridge.csv)

---

<a id="mechanism"></a>

## RQ2　跨过分块边界，为什么会慢六倍？

[Liger-Kernel #1112](https://github.com/linkedin/Liger-Kernel/pull/1112) 的公开测试把总通道数从 32 增至 2,048。每组固定 4 个通道，每通道长度 512，因而每组的元素数一直是 2,048。我们固定批量 16 和 12 个组，围绕 20 个中心点改变通道长度 H，记录相邻两侧。以下是每组 4 个通道的两个边界。

| H | 默认块 | 旧 µs | 新 µs | 新 / 旧 | 固定小块 µs | 固定 W、C µs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2047 | 8,192 | 25.6 | 24.6 | 0.960 | 25.6 | 21.5 |
| 2048 | 8,192 | 29.7 | 23.6 | 0.793 | 24.6 | 21.5 |
| 2049 | 16,384 | 34.8 | 229.4 | 6.559 | 31.7 | 21.5 |
| 4095 | 16,384 | 42.0 | 270.3 | 6.390 | 269.3 | 32.8 |
| 4096 | 16,384 | 48.1 | 45.1 | 0.936 | 45.1 | 31.7 |
| 4097 | 32,768 | 66.6 | 435.2 | 6.538 | 429.1 | 32.8 |

新旧均按组大小 W 向上取到二的幂作为分块，在此范围尚未触顶。H 增一，**每组多 4 个元素**。前 3 行的小块为 8,192，后 3 行为 16,384。最后一列改为在编译时给定组大小 W 与组内通道数 C。所有干预均在同一输入上配对。

### 在同一输入上改变分块和尺寸信息

**2,048 → 2,049。** 新版默认耗时从 23.6 增至 229.4 µs，改回小块后只需 31.7 µs。切换分块可以解释大部分开销。

**4,096 → 4,097。** 改回小块仍需 429.1 µs。把 W 与 C 同时设为编译期常量后降至 32.8 µs。只给出除数 H，虽然生成代码中对应的整数除法消失，仍需 396.3 µs。4,095 和 4,096 的默认块一样，耗时却相差约六倍。

60 个定向配置有 27 个确认回归，改为同时特化两个尺寸后为 0 个。计时前扫过 256 MiB。结果描述已预热调用，不能直接支持为任意尺寸无限制地生成专用代码。

数据与方法　[GROUP.md](../experiments/merge/GROUP.md) · [group_mechanism_gates](../experiments/merge/results/tables/group_mechanism_gates.csv) · [group_edges](../experiments/merge/results/tables/group_edges.csv) · [group_factorial](../experiments/merge/results/tables/group_factorial.csv) · [group_mechanism_checks](../experiments/merge/results/tables/group_mechanism_checks.csv)

---

<a id="attention"></a>

## 多一个 token 改变了谁的执行路径？

[vLLM #16828](https://github.com/vllm-project/vllm/pull/16828) 更换了分页注意力的读写路径。固定三条序列的最终长度与页映射，把查询长度从 (1, 1, 1) 改为 (1, 1, 2)。第三条序列少预存一个 token，随后多处理一个查询。各组只改变这一步的工作，重叠位置的数据相同。

| 序列 | Q 头 | 1 个 token | 2 个 token | 空启动 µs | 旧版改 V | 新版复原 V |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 甲 | 8 | 2.056 | 0.248 | +4.10 | 2.141 | 0.961 |
| 甲 | 16 | 2.094 | 0.251 | +3.07 | 2.150 | 0.970 |
| 乙 | 8 | 2.098 | 0.115 | +4.10 | 2.190 | 0.955 |
| 乙 | 16 | 2.146 | 0.116 | +3.58 | 2.194 | 0.973 |

甲为 (1328, 18, 463)，乙为 (523, 37, 2011)。BF16、2 个 KV 头、头宽 128、页长 32，计时包含写入和读取。以同一请求的旧版为分母。最后两列都是单 token，每次仅切换 V 的布局。表中空启动增量单独比较旧版的两种分派。

### 让分支启动，也让它真的工作

乙、16 个查询头时，旧版从 171.52 增至 3,171.33 µs，新版约为 369 µs。旧版遇到多 token 才进入预填充计算。只提高长度上界让它空跑，各项仅增加 3–4 µs。实际新增的计算路径能解释方向反转，额外的启动成本解释不了它。

### 在两侧各动一次 V 布局

对单 token 输入，旧算法仅改用新 V，耗时超过两倍。保持新算法和新 K，恢复旧 V 后耗时比回到 0.96–0.97。只看写入无法复现。数据支持读取对布局敏感，无法从耗时推算硬件缓存命中率。

> 三轮 96 次原版和合并版写后读的 FP32 参考比较均通过相对 L2 ≤ 0.005。若收紧到 0.002，有 86 次超出，16 项条件均无法判定。真实模型的 FP16 复核另报。

数据与方法　[CACHE.md](../experiments/merge/CACHE.md) · [LAYOUT.md](../experiments/merge/LAYOUT.md) · [kv_mixed_summary](../experiments/merge/results/tables/kv_mixed_summary.csv) · [kv_mixed_checks](../experiments/merge/results/tables/kv_mixed_checks.csv) · [kv_git.py](../experiments/merge/kv_git.py)

---

<a id="later-grid"></a>

## 只改一个参数，回归能转为加速吗？

后批 10 个确认回归的 PR 有 22 个回归输入。以往从 16 个留出输入中寻找只有一项参数不同的加速输入，只覆盖 **8 个输入、5 个 PR**。这次给每个回归配上差异项最少的加速输入，将两端参数交叉组合。另开三个进程，重新测量全部 82 个不同组合，其中 43 个在原清单之外。

| 改动 | 回归 | 原有 | 两端 | 排除 | 转快 | 严格 | 反转边 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top‑K #28713 | 3 | 1 | 3 | 3 | 1 | 1 | 1/8 |
| 独热 #4012 | 1 | 0 | 1 | 0 | 0 | 0 | 0/2 |
| 按轴收集 #4989 | 1 | 0 | 1 | 0 | 0 | 0 | 1/4 |
| 平铺 #11053 | 4 | 0 | 4 | 4 | 3 | 3 | 3/20 |
| 组归一化 #46170 | 2 | 1 | 2 | 2 | 2 | 1 | 2/33 |
| Softmax #122970 | 3 | 0 | 3 | 3 | 0 | 0 | 3/10 |
| Softmax #144679 | 2 | 0 | 2 | 2 | 2 | 2 | 6/20 |
| 重复 #43354 | 3 | 3 | 3 | 3 | 3 | 3 | 3/3 |
| 收集 #151917 | 2 | 2 | 2 | 2 | 2 | 2 | 2/2 |
| 专家索引 #4529 | 1 | 1 | 1 | 1 | 1 | 0 | 1/1 |
| 合计 | 22 | 8 | 22 | 20 | 14 | 12 | 22/103 |

原有表示原清单内已有一步反转，两端表示配对的回归和加速都在三轮复现。**从复现回归的原点只改一项标量**，排除表示足以排除超过 20% 的增时，转快还要求三轮确认至少 1.10× 加速。严格列用同时区间和两份旧版重算转快。末列在任意起点上统计反转边数 / 可比单参数边数。

### 能增加多少诊断证据

转快覆盖 14 个输入、7 个 PR。其中 6 个输入在原清单里找不到这样的加速邻居。严格检查下仍覆盖 12 个输入、6 个 PR。若放宽起点到同一设计的任意组合，9 个 PR 至少出现一次反转。这项复验用已知的失败来选点，不能用来计算对未知 PR 的检出率。不同形状会改变工作量，不保证在应用中能自由切换。

数据与方法　[LATER_GRID.md](../experiments/merge/LATER_GRID.md) · [later_grid_inputs.csv](../experiments/merge/later_grid_inputs.csv) · [later_grid_summary](../experiments/merge/results/tables/later_grid_summary.csv) · [later_grid_replication](../experiments/merge/results/tables/later_grid_replication.csv)

---

<a id="code-tradeoff"></a>

## 消除回归时，其他输入还能保住收益吗？

ONNX Runtime #4989 在合并版令每个线程最多处理 16 个元素。只改这个常数，重测同一批输入。下图纵轴为相对旧版的耗时，点为两轮确认的配对中位数均值，竖线包含两份旧版和两轮的联合区间。

![GatherElements 的 16 个留出输入，三种每线程工作量相对同一旧版的耗时](merge/figures/gather-controls.svg)

**第 2 个输入为 32 × 48。** 改成 1 可消除回归，但 13 个原来加速的输入全部失去 1.10× 收益。改成 4 能保住全部 13 个。此时第 2 项耗时比 1.33，普通区间 [1.22, 1.38]，联合区间 [1.10, 1.50]，严格检查下不能确认仍慢逾 20%。

| 改动 | 固定改法 | 恢复 / 慢 | 保留 / 快 | 失去 | 严恢复 | 严保留 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| OneHot #4012 | 密集写入 | 1/1 | 0/4 | 4 | 0 | 0 |
| GatherElements #4989 | 每线程 1 个 | 1/1 | 0/13 | 13 | 1 | 0 |
| GatherElements #4989 | 每线程 4 个 | 0/1 | 13/13 | 0 | 0 | 13 |
| Tile #11053 | 上游修复 | 4/4 | 4/4 | 0 | 4 | 4 |

这三项各有 16 个留出输入，在诊断实验中按普通判据复现了原清单所有回归和加速。恢复需相对合并版快逾 1.10× 且相对旧版增时不超 20%。失去还要求能排除原加速门槛且比合并版慢逾 10%。末两列使用更保守的联合区间。**同样是恢复一个慢输入，代价可以完全不同。**

数据与方法　[INTERVENTIONS.md](../experiments/merge/INTERVENTIONS.md) · [GRANULE.md](../experiments/merge/GRANULE.md) · [ROLLBACK.md](../experiments/merge/ROLLBACK.md) · [intervention_effects](../experiments/merge/results/tables/intervention_effects.csv) · [intervention_summary](../experiments/merge/results/tables/intervention_summary.csv)

---

<a id="brief-joint"></a>

## 在另一项 GroupNorm 改动上，边界效应能复现吗？

将 PyTorch [#46170](https://github.com/pytorch/pytorch/pull/46170) 与 [Liger #1112](https://github.com/linkedin/Liger-Kernel/pull/1112) 的 Git 实现放到相同输入上，各自对照父版本。主组 96 个输入均通过两项数值检查。清缓存后两项各有 32、8 个确认回归，**没有重叠**，19 个在另一项确认加速。连续重复时各有 18、9 个回归，仍无重叠。

| 精度 | 组内通道 | 组宽 | PT 旧 µs | PT 新 | 强制 32 | 强制 512 | Liger 新 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 64 | 64 | 54.3 | 0.415↓ | 0.415↓ | 0.906↓ | 0.109↓ |
| FP32 | 64 | 448 | 15.4 | 1.500↑ | 1.467↑ | 1.033 | 0.375↓ |
| FP32 | 64 | 512 | 15.4 | 1.000 | 1.533↑ | 1.033 | 0.375↓ |
| FP32 | 64 | 576 | 16.4 | 1.000 | 1.562↑ | 1.000 | 0.292↓ |
| FP16 | 16 | 496 | 14.8 | 1.600↑ | 1.588↑ | 1.069 | 0.714↓ |
| FP16 | 16 | 512 | 15.4 | 1.067 | 1.533↑ | 1.067 | 0.714↓ |
| FP16 | 16 | 528 | 15.4 | 1.067 | 1.567↑ | 1.067 | 排除 |

第一表另列 PyTorch 原始开发与回归输入附近的 7 个配置。除旧版一列外均为新旧比值。↑ 表示超过 1.20，↓ 表示加速超过 1.10×，均要求两轮复测的区间支持该结论。

**只动一个图节点。** 组宽少于 512 时，PyTorch 新版给归约分配 32 个线程。达到 512 改为 512 个线程。给定相同输入与编译结果，分别强制两种线程数。下表在 512 左、中、右各汇总一行。批量组单独改变样本数。

| 输入组 | 位置 | 纳入 | 默认慢 | 强制 32 慢 | 强制 512 慢 | 双向确认 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 主组 | 左 | 8 | 8 | 8 | 0 | 8 |
| 主组 | 中 | 8 | 0 | 8 | 0 | 8 |
| 主组 | 右 | 8 | 0 | 8 | 0 | 8 |
| 批量 | 左 | 8 | 6 | 6 | 0 | 6 |
| 批量 | 中 | 8 | 0 | 6 | 0 | 6 |
| 批量 | 右 | 8 | 0 | 6 | 0 | 6 |

双向确认要求强制 32 确认回归且强制 512 后两轮上界均 ≤ 1.20。这类输入提供了线程块选择的证据。两个项目发生切换的条件和代价不同，不能共用一份危险尺寸清单。

数据与方法　[JOINT.md](../experiments/merge/JOINT.md) · [joint_shared](../experiments/merge/results/tables/joint_shared.csv) · [joint_overview](../experiments/merge/results/tables/joint_overview.csv) · [joint_cells](../experiments/merge/results/tables/joint_cells.csv) · [joint_block.py](../experiments/merge/joint_block.py)

---

<a id="previous-controls"></a>

## 即使输入逐字节相同，回归集合也可能分离

对两对代码使用共同输入。GroupNorm 比较两个不同项目，甲为 PyTorch #46170，乙为 Liger #1112。Softmax 比较同一库两次历史修改，甲为 PyTorch #122970，乙为 #144679。两者的旧版本之间隔有其他提交。每项都与自己的旧版配对。

| 算子 | 计时 | 输入 | 甲慢 | 乙慢 | 都慢 | 慢转快 | 快转慢 | 严甲 | 严乙 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GroupNorm | 单次 | 96 | 32 | 8 | 0 | 16 | 3 | 31 | 8 |
| GroupNorm | 连续 | 96 | 18 | 9 | 0 | 9 | 2 | 16 | 9 |
| Softmax | 单次 | 130 | 47 | 19 | 0 | 43 | 3 | 44 | 19 |
| Softmax | 连续 | 130 | 53 | 22 | 0 | 50 | 3 | 47 | 17 |

慢转快和快转慢按甲、乙顺序读。两组中，单次执行与连续重复测量都没有共同回归。对照仅覆盖预选网格。两次修改可能在不同位置引入成本，也可能正好覆盖了前一个修改的弱点。

### 在每项 Softmax 修改内部做干预

| 修改 | 干预 | 原慢 | 现慢 | 原快 | 保留 | 失去 | 新增 | 现快 |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 122970 | 还原线程块 | 47 | 0 | 22 | 11 | 11 | 14 | 25 |
| 122970 | 再限通用核 | 47 | 0 | 22 | 0 | 22 | 0 | 0 |
| 144679 | 还原行内分支 | 19 | 15 | 49 | 36 | 13 | 2 | 38 |
| 144679 | 关寄存器分支 | 19 | 4 | 49 | 39 | 10 | 0 | 39 |
| 144679 | 同时还原两项 | 19 | 0 | 49 | 0 | 49 | 0 | 0 |

单次执行下，只还原线程块后，第一次修改的 47 个回归全部解除，原有 22 个确认加速保留了 11 个。第二次同时还原两项后，19 个回归和 49 个确认加速同时消失。确认加速消失并不等于回归。不能只用修掉了多少慢点判断干预是否值得部署。

数据与方法　[RECURRENCE.md](../experiments/merge/RECURRENCE.md) · [recurrence_controls](../experiments/merge/results/tables/recurrence_controls.csv) · [joint_shared](../experiments/merge/results/tables/joint_shared.csv) · [soft_records](../experiments/merge/results/tables/soft_records.csv) · [soft_cells](../experiments/merge/results/tables/soft_cells.csv) · [soft_effects](../experiments/merge/results/tables/soft_effects.csv)

---

<a id="distribution"></a>

## 输入改变绝对延迟，也改变优化效果吗？

把两个 FlagGems 的索引改动接入预训练语言模型的词嵌入层。固定模型、权重和索引个数，分别改变访问顺序、重复程度和访问的行集合。下表是 [#4579](https://github.com/flagos-ai/FlagGems/pull/4579) 在 TinyLlama 上读取 2,048 个 token 的结果。FP16 词表有 32,000 行，每行 2,048 个元素。

| 索引分布 | 旧 µs | 新 µs | 新 / 旧 |
| :--- | ---: | ---: | ---: |
| 真实 | 16.384 | 16.384 | 1.000 |
| 随机置换 | 16.384 | 16.384 | 1.000 |
| 排序 | 16.384 | 16.384 | 1.000 |
| 同步重排权重与编号 | 16.384 | 16.384 | 1.000 |
| 固定一行 | 13.312 | 13.312 | 1.000 |
| 64 个热行 | 14.336 | 14.336 | 1.000 |
| 均匀抽样 | 21.504 | 21.504 | 1.000 |
| 全部不同 | 21.504 | 21.504 | 1.000 |

**检验交互作用。** 同一条请求内，先算各分布下的新旧耗时比，再除以真实输入下的新旧耗时比。若两版都变慢 31.25%，这个交互比仍为 1。随机置换保留索引频次，排序也保留频次，同步重排编号与权重还保留了逐元素输出。单纯换成均匀随机会一起改变访问的行与频次。

### 先确定能排除多大的变化

两项改动、两个模型、三个长度、两种缓存准备、七种相对真实输入的变换，共 168 个比较。以 1/1.10 到 1.10 为交互比范围，**137 项区间完全在内，31 项跨界，没有一项确认超界**。区间覆盖两轮确认和重复旧基线。该交互分析在部分数据可见后设计。

**模型复核。** 连同重复旧版和原生参照，7,776 项输出检查均完全相等。12 个整模设置均只替换一处，每条确认请求相对两份旧基线的变化都在 ±0.41% 以内。这一结论限于所测词表与图回放。

数据与方法　[DISTRIBUTION.md](../experiments/merge/DISTRIBUTION.md) · [INDEX.md](../experiments/merge/INDEX.md) · [lookup_summary](../experiments/merge/results/tables/lookup_summary.csv) · [lookup_selection](../experiments/merge/results/tables/lookup_selection.csv) · [index_effect](../experiments/merge/results/tables/index_effect.csv) · [model_baselines](../experiments/merge/results/tables/model_baselines.csv)

---

<a id="lane-inputs"></a>

## 输出长度固定，改变重复次数的分配

PyTorch [#43354](https://github.com/pytorch/pytorch/pull/43354) 将写索引时每行一个线程改为每行一个线程束。我们指定的开发输入为第一行，输出共 1,048,576 个整数。其余行都保持这一输出长度。前四行让每个输入分别重复 256、32、2、1 次。有效行指至少写一个元素。

| 输入行 | 分配 | 有效行 | 旧 µs | 新 µs | 图比值 | 直接比值 |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 均分 | 4,096 | 224.3 | 13.3 | 0.059↓ | 0.059 |
| 32,768 | 均分 | 32,768 | 48.1 | 14.3 | 0.304↓ | 0.319 |
| 524,288 | 均分 | 524,288 | 20.5 | 82.9 | 4.050↑ | 3.905 |
| 1,048,576 | 均分 | 1,048,576 | 28.7 | 154.6 | 5.357↑ | 5.241 |
| 1,048,576 | 首行 | 1 | 8100.9 | 279.6 | 0.035↓ | 0.035 |
| 1,048,576 | 幂律 | 79,253 | 2184.2 | 176.1 | 0.081↓ | 0.081 |

**固定输入和输出形状再改分布。** 最后三行输入也都是 1,048,576 行。把所有输出集中到第一行，旧版从 28.7 µs 增至 8,100.9 µs，新版也变慢，但从 154.6 µs 增至 279.6 µs。于是新版相对旧版从确认回归变为确认加速。两种实现的绝对耗时都值得核对。

### 直方图上另做一次输入对照

| 分布 | 非空桶 | 旧 µs | 新 µs | 图比值 | 直接比值 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 均匀 | 100 | 36.9 | 23.6 | 0.622↓ | 0.610 |
| 乘 0.01 | 1 | 64.5 | 265.2 | 4.127↑ | 3.910 |
| 全 0.5 | 1 | 62.5 | 266.2 | 4.210↑ | 3.970 |

[#97090](https://github.com/pytorch/pytorch/pull/97090) 固定 1,048,576 个 FP32 值和 100 个桶。把均匀输入限制在范围的前 1% 后，图重放的新旧比从 0.622 变为 4.127。该 PR 的单点开发输入用 80 个桶，只加速 1.087×，未通过 1.10× 门槛。此处保留作为机制对照，未计入单点放行后的回归数。

数据与方法　[LANES_EXEC.md](../experiments/merge/LANES_EXEC.md) · [lanes_inputs.py](../experiments/merge/lanes_inputs.py) · [lanes_cells](../experiments/merge/results/tables/lanes_cells.csv) · [lanes_records](../experiments/merge/results/tables/lanes_records.csv) · [lanes_contrasts](../experiments/merge/results/tables/lanes_contrasts.csv) · [lanes_gates](../experiments/merge/results/tables/lanes_gates.csv)

---

<a id="nms-spread"></a>

## 复用公开生成器的输入，只把框平移到不同位置

对 Torchvision 的公开生成器，取 5,000 < 框数 ≤ 25,000 的全部五个设置。每轮用同一份坐标、分数和标签作起点。按输入行号轮流分配到间隔 16 的网格，平移两个角，交并比门槛仍为 0.7。不同格的框不相交，末列一框一格。

| 框数 · 类 · 分数 | 1 格 | 16 | 256 | 1,024 | 4,096 | 全分开 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10k · 无 · 原分 | 0.78↓ | 0.81↓ | 0.97? | 1.40↑ | 2.48↑ | 3.59↑ |
| 10k · 无 · 名次 | 0.76↓ | 0.81↓ | 0.94? | 1.39↑ | 2.48↑ | 3.56↑ |
| 10k · 10 · 原分 | 0.29↓ | 0.31↓ | 0.66↓ | 0.91? | 1.00? | 1.02? |
| 10k · 10 · 名次 | 0.29↓ | 0.31↓ | 0.66↓ | 0.91? | 1.01? | 1.03? |
| 10k · 80 · 原分 | 0.05↓ | 0.09↓ | 0.25↓ | 0.27↓ | 0.28↓ | 0.28↓ |
| 10k · 80 · 名次 | 0.05↓ | 0.09↓ | 0.25↓ | 0.27↓ | 0.28↓ | 0.28↓ |
| 20k · 10 · 原分 | 0.53↓ | 0.56↓ | 1.15? | 1.81↑ | 2.21↑ | 2.35↑ |
| 20k · 10 · 名次 | 0.52↓ | 0.56↓ | 1.15? | 1.81↑ | 2.22↑ | 2.35↑ |
| 20k · 80 · 原分 | 0.10↓ | 0.16↓ | 0.62↓ | 0.79↓ | 0.84↓ | 0.85↓ |
| 20k · 80 · 名次 | 0.10↓ | 0.16↓ | 0.62↓ | 0.79↓ | 0.83↓ | 0.85↓ |

无类别测 [#8766](https://github.com/pytorch/vision/pull/8766) 将筛选移至 GPU，多类别测 [#8925](https://github.com/pytorch/vision/pull/8925) 改为一次筛选。原分保留随机分数，名次另用无并列分数保持稳定排序。新旧耗时比 ↓ 确认加速至少 1.10×，↑ 确认增时逾 20%，? 未定。

| 原分 · 保留个数 | 并列 | 1 格 | 256 格 | 4,096 格 | 全分开 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 10k · 无 · 原分 | 3 | 1 | 256 | 4,096 | 10,000 |
| 10k · 10 · 原分 | 5 | 10 | 2,515–2,532 | 9,239–9,248 | 10,000 |
| 10k · 80 · 原分 | 5 | 80 | 7,914–8,024 | 9,893–9,909 | 10,000 |
| 20k · 10 · 原分 | 20 | 10 | 2,557–2,560 | 16,429–16,511 | 20,000 |
| 20k · 80 · 原分 | 11 | 80 | 12,762–12,833 | 19,516–19,554 | 20,000 |

保留数取三轮范围。并列为分数总数减不同分数个数，取三轮最大。索引和顺序全部相符。与 1 格比较，原分反转 6/25 对，名次反转 6/25 对，均通过校正。反转集中在两种设置。80 类时始终加速。

两项改动属于同一段历史，未计入主样本。这是首轮后设计的实验。原分 1 格与本机公开复测输入字节一致，5/5 个判定一致。平移后 FP32 边长偏差最多 0.000242，类别偏移也会改变。

数据与方法　[NMS_SPREAD.md](../experiments/merge/NMS_SPREAD.md) · [nms_spread_effects](../experiments/merge/results/tables/nms_spread_effects.csv) · [nms_spread_inputs](../experiments/merge/results/tables/nms_spread_inputs.csv) · [nms_spread_summary](../experiments/merge/results/tables/nms_spread_summary.csv)

---

<a id="nms-star"></a>

## 只交换两个分数，NMS 优化还有效吗？

Torchvision [#8766](https://github.com/pytorch/vision/pull/8766) 把筛选从 CPU 移到 GPU。看到首轮结果随框的重叠程度变化后，固定所有坐标。一个大框包住互不相交的小框，每个小框和大框的交并比相同。算法只移除与已选框交并比**严格大于**门槛的框。

![示意用 8 个框。绿为留下的大框，蓝为留下的小框，灰为剔除。实测用下表三种框数。](merge/figures/nms-star.svg)

低、等指门槛比交并比低一个 FP32 间隔或恰相等。大、小指哪一个排第一。只对调相邻的最高两分，其他分数不动。表中是旧版与合入版的整次微秒数，以及两段各自的配对新旧比。

| 框数 | 设置 | 保留 | 旧 µs | 新 µs | 整次比 | 筛选比 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 低 · 大 | 1 | 930.1 | 829.2 | 0.892↓ | 0.847↓ |
| 8,192 | 低 · 小 | 8,191 | 1547.7 | 5221.6 | 3.373↑ | 3.593↑ |
| 8,192 | 等 · 大 | 8,192 | 1545.8 | 5221.5 | 3.377↑ | 3.596↑ |
| 8,192 | 等 · 小 | 8,192 | 1546.1 | 5222.3 | 3.379↑ | 3.601↑ |
| 10,240 | 低 · 大 | 1 | 1293.9 | 1024.6 | 0.792↓ | 0.711↓ |
| 10,240 | 低 · 小 | 10,239 | 2215.4 | 7820.7 | 3.531↑ | 3.721↑ |
| 10,240 | 等 · 大 | 10,240 | 2219.1 | 7821.2 | 3.526↑ | 3.712↑ |
| 10,240 | 等 · 小 | 10,240 | 2214.2 | 7820.3 | 3.533↑ | 3.718↑ |
| 12,288 | 低 · 大 | 1 | 1731.3 | 1243.0 | 0.716↓ | 0.595↓ |
| 12,288 | 低 · 小 | 12,287 | 3038.8 | 10040.3 | 3.302↑ | 4.085↑ |
| 12,288 | 等 · 大 | 12,288 | 3035.4 | 10043.6 | 3.308↑ | 4.065↑ |
| 12,288 | 等 · 小 | 12,288 | 3027.7 | 10047.6 | 3.316↑ | 4.053↑ |

**同一框数下的整次反转。** 低一格时交换最高两分 3/3，恰相等时 0/3。大框排第一时升一格门槛 3/3。每次反转须两端分别确认快和慢。↑ 慢逾 20%，↓ 加速至少 1.10×，? 未定，· 路径没变，~ 重复基线不稳，× 数值未过。

筛选阶段对每种输入重用相同排序和重叠掩码，计时都含等待。首轮筛查，另两轮各 31 组，重复旧版作对照。这是构造的机制实验，不能推断检测器遇到这种输入的概率。

数据与方法　[NMS_RANK.md](../experiments/merge/NMS_RANK.md) · [nms_rank_inputs](../experiments/merge/results/tables/nms_rank_inputs.csv) · [nms_rank_effects](../experiments/merge/results/tables/nms_rank_effects.csv) · [nms_rank_reversals](../experiments/merge/results/tables/nms_rank_reversals.csv)

---

<a id="tile"></a>

## 一项有公开基准和后续修复的真实改动

从 ONNX Runtime 的 CUDA 张量目录历史抽取 20 项优化，15 项放行，3 项在各自 16 个留出输入中确认回归。最值得核实的是 [Tile #11053](https://github.com/microsoft/onnxruntime/pull/11053)。它的 18 个公开尺寸在三轮重放中都更快，几何平均加速 1.50–1.51×。合并九天后，项目在 [#11187](https://github.com/microsoft/onnxruntime/pull/11187) 中说明小输入拖慢了部分客户模型，并修订了分工方式。没有公开客户的具体输入。

### 还原优化前、合并后和修复后三份代码

| 输入 | 重复数 | 输入块 | 旧 µs | 合并 µs | 修复 µs | 合并 / 旧 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 行，宽 12,800 | 200 | 13 | 16.38 | 27.65 | 14.34 | 1.69 |
| 5 行，宽 12,800 | 200 | 63 | 82.94 | 43.01 | 46.08 | 0.52 |
| 1 行，宽 1,023 | 512 | 4 | 9.22 | 27.65 | 9.22 | 3.00 |
| 1 行，宽 1,024 | 512 | 1 | 9.22 | 60.42 | 8.19 | 6.56 |
| 1 行，宽 1,025 | 512 | 5 | 9.22 | 27.65 | 9.22 | 3.00 |
| 3 个输入 | 87,384 | 1 | 8.19 | 766.98 | 7.17 | 93.62 |
| 87,384 个输入 | 3 | 86 | 8.19 | 8.19 | 8.19 | 0.89 |

**旧测试就能揭示差异。** 前两行来自更早的 [#6376](https://github.com/microsoft/onnxruntime/pull/6376) 和 [#6561](https://github.com/microsoft/onnxruntime/pull/6561)。宽度与重复次数相同，行数不同，优化方向逆转。最后两行的输出形状、内容完全相同，输入越少，分给每个线程的复制工作越多。时间列取独立中位数，最后一列为配对比值。

**只换并行划分。** 旧版按输出分配，优化后按输入向量分配。宽 1,024 与 1,023 相差一个元素，前者因向量化只启动 1 个输入块。固定在 1,024，强制按输出分工，耗时从 60.42 降到 8.19 µs。修复版在输入块少于 128 时切换策略。

在 156 个定向输入中，两种计时确认了相同的 25 项回归，后续修订全部解除。修复没有增加独立样本数。客户报告和本地测量提供两种证据，两者的工作负载不能等同。

数据与方法　[ort_summary](../experiments/merge/results/tables/ort_summary.csv) · [ort_gates](../experiments/merge/results/tables/ort_gates.csv) · [ort_public.csv](../experiments/merge/ort_public.csv) · [ROLLBACK.md](../experiments/merge/ROLLBACK.md) · [rollback_cases](../experiments/merge/results/tables/rollback_cases.csv) · [rollback_layouts](../experiments/merge/results/tables/rollback_layouts.csv)

---

<a id="models"></a>

## RQ3　局部加速去了哪里？

[Together 的前向评估](https://www.together.ai/blog/road-to-together-compiler)提示我们检验调用环境。把模型的一次前向分成多个观察层次，在同一层次内配对新旧版本。计时 CUDA 图回放，不包含权重加载、排队或网络服务。对整模采用 ±1% 的实际差异带，不能直接套用算子门槛。

### 效应稀释　从激活到完整模型

先导的单点选型实验为不同请求选择最快的有效实现。Qwen2.5‑0.5B、8,192 个 token 时，两轮激活耗时分别变化 −38.72% 和 −38.93%，留出文档上的整模变化为 −0.107%、−0.036%。这是早期未锁频的实现选择结果，以下单独考察一次真实改动。

### 相同 PR 从一处扩大到全部 36 处

[vLLM #29512](https://github.com/vllm-project/vllm/pull/29512) 改变了门控激活的加载方式。在 Qwen2.5‑3B 的第 19 层取得真实激活，测该算子、所在 MLP、仅替换这一处的整模和替换全部 36 处的整模。解码保留 128 个历史 token，预填充批量为 1。

| 请求 | 旧模 ms | 激活 | MLP | 单处整模 | 全换整模 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 解码 B1 | 10.54 | −35.71% | −3.19% | +0.06% | −1.90% |
| 解码 B16 | 13.56 | −37.50% | −2.33% | +0.02% | −0.77% |
| 解码 B64 | 20.51 | −29.41% | −2.17% | +0.05% | −0.35% |
| 预填充 128 | 12.92 | −21.05% | −3.12% | −0.05% | −1.25% |
| 预填充 512 | 26.86 | −27.08% | −3.41% | −0.01% | −1.71% |
| 预填充 2048 | 96.22 | −21.39% | −2.26% | −0.11% | −1.25% |

将这项提取实现扩至五个模型，30 种设置中两种旧基线不稳定。其余 28 种里，26 种确认局部加速，25 种单处整模在 ±1% 内。全部替换后有 7 种确认收益累积，16 种仍处于带内。每项的全换结果都与同样拼接权重的旧版输出完全相等。

数据与方法　[BRIDGE.md](../experiments/merge/BRIDGE.md) · [historical_decisions](../experiments/merge/results/tables/historical_decisions.csv) · [LM.md](../experiments/merge/LM.md) · [lm_scope_summary](../experiments/merge/results/tables/lm_scope_summary.csv) · [transfer_summary](../experiments/merge/results/tables/transfer_summary.csv) · [transfer_settings](../experiments/merge/results/tables/transfer_settings.csv) · [fidelity](../experiments/merge/results/tables/fidelity.csv)

---

<a id="accumulation"></a>

## 效应累积　同一请求从一层改到三十六层

固定 Qwen2.5‑3B 的总长度为 2,048，改动 [vLLM #16828](https://github.com/vllm-project/vllm/pull/16828) 的历史后端和缓存写入。先在原生实现上构造前缀，再计时最后 1、2 或 128 个 token 的前向。固定最终位置及实际文档。使用 FP16、批量 1。每条曲线均相对自己对应的全旧基线。

![从前到后逐步替换。标记为实际测量，连线只帮助定位。未测试的位置没有计入统计。](merge/figures/attention-prefix.svg)

| 后缀 | 旧整模 ms | 首层 | 前 18 层 | 交替 18 层 | 全部 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | 15.15 | +1.29% | +23.65% | +23.25% | +47.22% |
| 2 | 124.29 | −2.27% | −40.86% | −40.86% | −81.73% |
| 128 | 120.95 | −1.98% | −35.76% | −35.75% | −71.51% |

**只测一层不能判定单 token 的损失是否超过 1%。** 两轮、两份父版的区间外界为 +0.87% 到 +1.34%。全部替换后确认慢 47.22%。两个 token 则确认加速。结果只适用于指定的历史 Triton 后端。

### 四个模型、两种长度和三种后缀

单 token 的 8 个设置全部变慢。两个 token 的 7 个有效设置全部加速，另一个旧版输出超出容差，予以保留并排除。128 个 token 的 8 个设置有 4 个变慢、4 个变快。独立复核提取实现，与 Git 版在 23 个有效设置上给出相同方向。它们都来自同一个 PR。

数据与方法　[CACHE.md](../experiments/merge/CACHE.md) · [kv_fidelity](../experiments/merge/results/tables/kv_fidelity.csv) · [git_attention_projection](../experiments/merge/results/tables/git_attention_projection.csv) · [model_baselines](../experiments/merge/results/tables/model_baselines.csv) · [fidelity](../experiments/merge/results/tables/fidelity.csv) · [transfer_settings](../experiments/merge/results/tables/transfer_settings.csv)

---

<a id="flip"></a>

## 方向反转　首处和全网可以给出相反建议

把 GroupNorm 的公开提取实现接到带该算子的 ResNet‑50。每项测量取相同权重和 Imagenette 输入，旧模型中 53 处都用旧版。改动首处与末处构成一次**等数量、不同位置**的比较。这里的百分比为整模耗时变化，负值表示加速。

| 分辨率 | 批量 | 首处 | 末处 | 前 14 处 | 前 27 处 | 全部 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 224 | 1 | +1.92% | −1.36% | +2.73% | −3.00% | −16.54% |
| 224 | 16 | +4.41% | −1.09% | +16.82% | +12.25% | +1.17% |
| 288 | 1 | +2.85% | −1.61% | −1.15% | −5.39% | −20.73% |
| 288 | 16 | +1.85% | −0.81% | −9.02% | −7.06% | −14.86% |

![同形状、步幅、精度、分组和参数的位置共用一份局部时间差估计。按实际前向次序累加，除以旧模型耗时。实测只覆盖标出的替换范围。](merge/figures/trace-gn.svg)

四个设置中，三个确认首处变慢而全换变快，两方向都超过 1%。224 × 224、批量 16 时，开头 5 处预计多用 2.985 ms，其他 42 处节约 2.803 ms，6 处差值为零。合计预测慢 1.09%，实测慢 1.17%。这说明单次调用的方向和调用次数都不足以决定全网方向。

数据与方法　[SITES.md](../experiments/merge/SITES.md) · [model_baselines](../experiments/merge/results/tables/model_baselines.csv) · [model_reversals](../experiments/merge/results/tables/model_reversals.csv) · [site_signatures](../experiments/merge/results/tables/site_signatures.csv) · [site_composition](../experiments/merge/results/tables/site_composition.csv)

---

<a id="norm-compare"></a>

## 发现局部回归，是否就该否决一项修改？

重新加载 PyTorch [#46170](https://github.com/pytorch/pytorch/pull/46170) 与 [Liger #1112](https://github.com/linkedin/Liger-Kernel/pull/1112) 的历史实现，在相同的 ResNet‑50 GN、BiT 和扩散 U‑Net 上各自做新旧对比。方形用模型的常规输入，裁剪只用于两个分类器的边界诊断。两类都测批量 1 和 8。这里全量替换，上一页的首处对比仍来自提取版。

| 项目 | 输入 | 设置 | 全换快 | 有慢点 | 其中快 | 带内 | 未决 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch | 方形 | 8 | 1 | 2 | 0 | 2 | 0 |
| PyTorch | 裁剪 | 12 | 0 | 8 | 0 | 5 | 3 |
| Liger | 方形 | 8 | 8 | 6 | 6 | 0 | 0 |
| Liger | 裁剪 | 12 | 12 | 0 | 0 | 0 | 0 |

有慢点指至少一处单测确认回归，末三列只看这些设置。全换没有一项确认慢过 1%。**局部风险不等于整模回归。** 两次修改的慢点出现在不同设置里。

| 图宽 | 32 线程 | 慢点 | 五处 | 等量 | 全部 | 改回 512 | 指定 32 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 192 | 5 | 5 | +0.65· | −0.22· | +0.98? | +0.39· | +0.94? |
| 193 | 0 | 0 | +0.13· | −0.21· | +0.35· | +0.30· | +0.97? |

以 PyTorch 的 ResNet 批量 1 为例。宽度加一使末段五处的组宽从 480 变到 560。等量替换改另五处。末两列在全换后仅改归约线程数，让全部用 512，或指定末段五处用 32。所列为整模耗时变化 %，· 在 ±1% 内，? 未决。

| 项目 | 输入 | 先到 | 两端 | 随机 | 总量 | 分支 | 测全 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch | 方形 | 0.34 | 0.47 | 0.53 | 0.48 | 0.45 | 0.19 |
| PyTorch | 裁剪 | 0.75 | 0.33 | 0.58 | 0.55 | 0.31 | 0.18 |
| Liger | 方形 | 15.36 | 13.41 | 10.49 | 6.14 | — | 0.32 |
| Liger | 裁剪 | 14.18 | 13.67 | 12.27 | 10.86 | — | 0.18 |

**仅测两类调用。** 表中为预测全换效应的平均绝对误差，单位百分点，测全另作参考。额外验证的是 PyTorch 修改。分支优先在裁剪组表现好，方形组先到更准。Liger 已参与早期测试，沿用总元素量排序仍有优势。

数据与方法　[GUARD.md](../experiments/merge/GUARD.md) · [GUARD_POLICY.md](../experiments/merge/GUARD_POLICY.md) · [guard_scopes](../experiments/merge/results/tables/guard_scopes.csv) · [guard_policy_summary](../experiments/merge/results/tables/guard_policy_summary.csv) · [guard_edges](../experiments/merge/results/tables/guard_edges.csv)

---

<a id="published-models"></a>

## 原例加速、补测回归，放进模型会怎样？

有 8 项改动在作者给出的数字和 A100 上重放的原例中都达标，另测 16 项时又确有回归。我们为这 8 项逐一接入实际模型。**6 项至少在一个设置中确认变慢，7 项至少在一个设置中确认变快，5 项同时出现两种结果。**

![左侧两列是公开样例的几何平均加速。中间每格一个补测输入，橙色表示比父版慢逾 20%。右侧按各自的模型设置计数，分界为整模增减 1%。](merge/figures/published-models.svg)

右侧分母包含未定、数值检查未过和对照不稳。552 个设置中有 522 个可比。各行测试的模型和输入不同，不能按整列相加估计回归概率。历史算子替换到真实权重的消费者，计时范围包括完整前向或指定的打分与过滤过程。

这是已知算子风险后的定向验证。该问题提出时，已有 7 项模型结果。最后补做的是 Paddle #38602 的非末轴 Softmax。三个 TopK 改动来自同一个项目，不能视作三个独立开发团队。

数据与方法　[PUBLISHED_MODELS.md](../experiments/merge/PUBLISHED_MODELS.md) · [published_models](../experiments/merge/results/tables/published_models.csv) · [published_deployments](../experiments/merge/results/tables/published_deployments.csv) · [augment_panels](../experiments/merge/results/tables/augment_panels.csv)

---

<a id="coat-layout"></a>

## 相对加速更大，合并版整模就更快吗？

把 [Paddle #38602](https://github.com/PaddlePaddle/Paddle/pull/38602) 接入五个 CoaT-Lite 分类器。八个头一起处理或分组处理，同样沿词元轴做 Softmax。保持图像和权重相同，整模计入整理和还原张量的开销。固定布局比较 PR，再固定版本直接比较两种布局。

![A 在各自的旧版上计算整模耗时变化，负数更快。B 首轮按相对加速选布局，另两轮直接比较合并版的分组与合头耗时。负数表示分组更快。橙色表示首轮选中的布局更慢。](merge/figures/coat-layout.svg)

**同一 PR 的两个问题。** Tiny 用 FP16、批量 1 时，合头慢 2.25%，分组快 48.91%。批量改为 8 时，合头降幅更大，合并版的绝对耗时却高于分组。两种布局起点不同。

按相对收益选择，20 个设置中有 10 个选得更快，8 个更慢，2 个对照不稳。星号处两版都与原生 timm 出现首选类别差异。另要求与原生一致、加入对照二进制并作同时校正，仍有 7 个选得更慢。这是看到计时后的补充分析，只有一项代码改动。

数据与方法　[COAT.md](../experiments/merge/COAT.md) · [COAT_LAYOUT.md](../experiments/merge/COAT_LAYOUT.md) · [coat_layout_settings](../experiments/merge/results/tables/coat_layout_settings.csv) · [coat_layout_choices](../experiments/merge/results/tables/coat_layout_choices.csv) · [coat_transfer](../experiments/merge/results/tables/coat_transfer.csv)

---

<a id="greedy-predict"></a>

## 只测旧版整模，能否预判新版是否值得换入？

在 LightLLM [#1676](https://github.com/ModelTC/LightLLM/pull/1676) 上，首轮只向预测规则提供旧版整模耗时和选词计时。把预填与解码放在同一组文档上，各取批量 1、4、16，使用五个预训练模型。后两轮换两组新文档，测新版完整前向核对预测。

**共 30 个可比设置。** 整模确认加速超过 1% 的有 5 个，慢逾 1% 有 0 个，落在 ±1% 内有 23 个，其余 2 个未定或对照不稳。选择同一 PR 接到多个模型，实验单位仍为一项改动。

**局部收益有多大？** 紧接模型输出时，选词耗时下降的中位数为 79.63%，但它只占旧版整模耗时的 0.67%（中位数）。实测整模耗时下降的中位数为 0.40%。Qwen2.5 0.5B 批量 4 的选词都快约 87%，整模在预填时只快 0.49%，解码时快 2.48%。

| 估计方式 | 预填 | 解码 | 全部 | 判对 | 漏益 | 夸益 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 假定不变 | 0.224 | 0.618 | 0.396 | 23 | 5 | 0 |
| 照搬局部百分比 | 79.315 | 78.559 | 79.032 | 5 | 0 | 23 |
| 原 PR 节约率 × 局部占比 | 0.067 | 0.266 | 0.142 | 28 | 0 | 0 |
| 独立测量的时间差 | 0.039 | 0.106 | 0.065 | 28 | 0 | 0 |
| 紧接模型的时间差 | 0.029 | 0.079 | 0.042 | 28 | 0 | 0 |

前三列是预测误差绝对值的中位数，单位为百分点。判对在结果明确的 28 项中比较加速、界内、回归三分类。漏益指确认加速却预测界内，夸益指界内却预测加速。误差列保留所有可比设置。门槛与估计方式预先固定。

**时间差如何折算？** 把选词节省的微秒数除以旧版整模耗时。第一种实测时间差来自独立回放，第二种紧接模型输出后测量，后者需要运行旧版模型。原 PR 估计按公开加速比折算旧版选词可节省的时间。所有结果针对 Transformers 里的单次模型调用，未测服务吞吐。

数据与方法　[GREEDY.md](../experiments/merge/GREEDY.md) · [greedy_predictions](../experiments/merge/results/tables/greedy_predictions.csv) · [greedy_overview](../experiments/merge/results/tables/greedy_overview.csv) · [greedy_matches](../experiments/merge/results/tables/greedy_matches.csv)

---

<a id="git-prefix"></a>

## 逐处替换全部 53 个位置，结论何时改变？

之前用公开提取实现测到一次范围反转。这里固定 ResNet‑50 GN 的 288 × 288 单图前向，换成 [Liger-Kernel #1112](https://github.com/linkedin/Liger-Kernel/pull/1112) 的父提交和合并提交，重新取图。第 k 个部署只改前 k 处 GroupNorm，其余保留旧版。每个点都单独捕获和计时。可用点 53 / 53，若有 × 则不参与误差比较。

![实线为两轮确认中位数的均值。每列灰线取两份旧版分母的区间外沿。蓝线将先前首轮的单次增时按实际顺序累加，除以此次首轮的旧版前向耗时。](merge/figures/ordered-git.svg)

| 位置数 | 末处组宽 | 实测 % | 校正区间 % | 判定 | 累加估计 % |
| ---: | ---: | ---: | ---: | :---: | ---: |
| 1 | 41472 | +2.85 | [2.63, 2.95] | ↑ | +2.76 |
| 11 | 41472 | −1.16 | [−1.33, −1.07] | ↓ | −1.59 |
| 12 | 20736 | −0.48 | [−0.70, −0.36] | ≈ | −0.74 |
| 15 | 20736 | −1.72 | [−1.93, −1.62] | ↓ | −1.78 |
| 53 | 5184 | −21.28 | [−21.50, −21.17] | ↓ | −20.81 |

全部八个设置共 412 个前缀，按前缀、旧版分母和方向同时校正。图回放下，前 **11** 处首次确认快过 1%，12 处又回到 ±1% 内，前 **15** 处起才始终快过 1%。这是事后定位。换成同步即时执行，首处 −0.05%，全换 −2.33%，未确认同样的反转。

数据与方法　[GN_PREFIX.md](../experiments/merge/GN_PREFIX.md) · [gn_prefix_curves](../experiments/merge/results/tables/gn_prefix_curves.csv) · [gn_prefix_summary](../experiments/merge/results/tables/gn_prefix_summary.csv) · [gn_prefix_estimates](../experiments/merge/results/tables/gn_prefix_estimates.csv) · [rollout_scores.csv](../experiments/merge/rollout_scores.csv)

---

<a id="model-tile"></a>

## 单处回归什么时候足以拖慢模型？

把同一项 Tile 改动带回 ONNX 模型。先检查图优化后的实际调用和设备选择，再把三版实现接到相同的执行位置。固定 ONNX Runtime 1.22.0，其他节点不变。五张图共 32 个设置，672 次请求与实现核对均完全相同。

| 图及输入 | 局部比值 | 旧图 ms | 整图差 µs | 整图变化 | 修复后 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| BERT 32 × 256 | 10.86× | 138.76 | +64.9 | +0.047% | +0.001% |
| T5 4 × 1023 | 10.36× | 132.14 | +248.7 | +0.188% | +0.001% |
| T5 4 × 1024 | 75.46× | 131.93 | +2127.5 | +1.613% | +0.001% |
| T5 4 × 1025 | 10.39× | 138.26 | +224.4 | +0.162% | −0.002% |
| T5 4 × 2048 | 45.91× | 362.49 | +4229.9 | +1.167% | −0.001% |

![仅看 T5。菱形为单算子时间差除以旧解码器耗时，圆点为解码器实测，横线为确认轮区间外沿。T5 的计时范围是完整解码器打分，编码器预先运行。](merge/figures/t5-decoder.svg)

26 个设置至少有一处局部回归。只有 T5 的 4 个长输入设置确认整图慢 1% 以上，另外 28 个整图变化区间在 ±1% 内。应用历史修复后 32 个设置都落在 ±1% 内。即便只发生一次，局部损失的绝对时间相对整图足够大时，也值得优先处理。

数据与方法　[ZOO_REPLAY.md](../experiments/merge/ZOO_REPLAY.md) · [zoo_profiles](../experiments/merge/results/tables/zoo_profiles.csv) · [zoo_checks](../experiments/merge/results/tables/zoo_checks.csv) · [zoo_transport](../experiments/merge/results/tables/zoo_transport.csv) · [zoo_summary](../experiments/merge/results/tables/zoo_summary.csv)

---

<a id="model-length"></a>

## 全层替换后，短前缀解码变慢、长前缀解码加快

[LMDeploy #3510](https://github.com/InternLM/lmdeploy/pull/3510) 在这里把注意力分区从 4 增至 64。固定真实后端和预训练模型，每次追加一个词元。Qwen2.5‑0.5B 共 24 层，Qwen3‑0.6B 共 28 层。每个总长用相同的 15 篇会议文本。各点相对同一长度的旧版测量。

![每个点为整模耗时变化，竖线表示复测区间包络。标签下的 × 表示对照漂移超标。位置等距，仅表示实测的七种长度。](merge/figures/lmdecode.svg)

| 模型 | 总长 | 首层算子 | 只换首层 | 换前半 | 换全部 | 首选词元 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 | 64 | +15.38% | +0.14% | +1.33% | +2.07% | 一致 |
| Qwen2.5 | 65 | +14.84% | +0.12% | +1.36% | +2.16% | 一致 |
| Qwen2.5 | 4,096 | −52.94% | −0.17% | −6.17% | −12.72% | 一致 |
| Qwen2.5 | 9,216 | −70.97% | −1.04% | −12.92% | −25.86% | 一致 |
| Qwen3 | 64 | +21.43% | +0.07% | +1.19% | +2.25% | 一致 |
| Qwen3 | 65 | +21.43% | +0.36% | +0.68% | +1.82% | 一致 |
| Qwen3 | 4,096 | −46.34% | −0.39% | −3.79% | −7.84% | 一致 |
| Qwen3 | 9,216 | −58.89% | −0.54% | −8.70% | −17.27% | 有变化 |

**两种相反的漏检。** 长度 64 时，Qwen2.5 首层算子变慢约 15%，达不到 20% 的局部回归线。只换首层时整模变化也小于 1%，换全部却确认慢了 2% 以上。长度 4,096 时，只换首层又会低估全层加速。

完整替换在 64 和 4,096 的四组结果均通过数值检查，且首选词元与旧版及原生参考一致。Qwen3 的 9,216 点有一例词元差异。另测 8 个绕过改动的预填充和追加设置，8 个确认在整模 ±1% 内。

数据与方法　[BACKEND.md](../experiments/merge/BACKEND.md) · [backend_grid.csv](../experiments/merge/backend_grid.csv) · [backend_checks](../experiments/merge/results/tables/backend_checks.csv) · [backend_summary](../experiments/merge/results/tables/backend_summary.csv)

---

<a id="prompt-layers"></a>

## 同一项改动，整模多花 3% 还是变成 8.63 倍？

[vLLM 用户报告](https://github.com/vllm-project/vllm/issues/18152)给出一个值得复测的情景。在 40 GB A100 上预填充长提示，合入 [vLLM #16828](https://github.com/vllm-project/vllm/pull/16828) 后反而变慢。这里清空历史，用 18 篇 [QMSum](https://huggingface.co/datasets/THUDM/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672) 会议文本，每个模型各取前 8,192 个词元。显式调用相同的历史 Triton 路径，替换全部层，测一次生成首个词元的前向。

![单次使用与真实模型相同的头配置和长度，随机输入。整模用真实权重和文本。两轮确认，各六篇不同文本。](merge/figures/prompt-layers.svg)

| 模型 | 层 | 占比 % | 旧 ms | 新 ms | 限 / 旧 | 后 / 旧 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-3B | 36 | 90.8 | 3354.80 | 3456.34 | 0.562 | 0.140 |
| Qwen3-0.6B | 28 | 96.3 | 2488.75 | 2571.18 | 0.548 | 0.099 |
| SmolLM2-1.7B | 24 | 39.1 | 292.57 | 2524.79 | 4.626 | 1.163 |

Qwen3 和 SmolLM2 合入后都要约 2.5 秒，但旧版单次注意力分别约 85 和 4.8 ms。表中占比用首轮单次旧版时间乘以层数，除以旧版整模时间。

**只限制循环。** 保留合入版分块和布局，跳过因果关系保证用不到的键。限 / 旧是这项干预后的整模比值。两种 Qwen 由慢转快，SmolLM2 仍慢。后 / 旧是后续 [vLLM #20308](https://github.com/vllm-project/vllm/pull/20308) 的算子快照对最初旧版。所有比较固定编译环境，未测服务调度或默认后端。

这是已有 PR 的追踪实验。即使长度相同，仍需对照每个模型自己的旧版。

数据与方法　[LONG.md](../experiments/merge/LONG.md) · [LONG_TRANSFER.md](../experiments/merge/LONG_TRANSFER.md) · [long_summary](../experiments/merge/results/tables/long_summary.csv) · [long_checks](../experiments/merge/results/tables/long_checks.csv) · [long_transfer](../experiments/merge/results/tables/long_transfer.csv) · [long_docs.csv](../experiments/merge/long_docs.csv)

---

<a id="brief-address"></a>

## 相同的图像与权重，改变参数起始地址就能引入回归

[PyTorch #107287](https://github.com/pytorch/pytorch/pull/107287) 让 LayerNorm 一次各读四个缩放与偏置元素。该改动在本机未达到 1.10× 放行线，仅用于检验机制。参数起始地址不满足对齐要求时，单个向量化核会切换成两个核。用 PyTorch 的向量化工具按注册顺序打平权重，Swin‑T 中含 507 个元素的相对位置偏置就能改变后续地址余数。每点都比较相同布局下的新旧前向。FP32，批量 16。

![恢复仅把受影响位置的缩放和偏置放回原址。只移动从原始模型出发，仅将这些参数放到打平后的地址。灰带为 ±1%，横线为两轮复测的区间包络。](merge/figures/param-address.svg)

Swin‑T 打平后新版慢 **10.30%**。恢复后差距为 **+0.09%**。从原布局只移动相同参数，差距又达到 **+10.69%**。下表是打平后只换一处、前半、触发处、全部，以及用当前框架算子代替旧实现。共同基线为打平后的全旧版本。

| 模型 | 全旧 ms | 首处 | 前半 | 触发处 | 全换 | 框架 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Swin‑T | 18.27 | 0.00% | +8.51% | +10.25% | +10.30% | +10.57% |
| Swin‑S | 31.81 | −0.02% | +6.00% | +8.12% | +8.18% | +8.27% |
| Swin‑B | 46.50 | +0.02% | +0.04% | — | +0.04% | +0.45% |
| SwinV2‑T | 25.08 | −0.13% | +9.96% | +11.62% | +11.57% | +11.79% |
| MaxViT‑T | 31.66 | 0.00% | +4.57% | +4.49% | +4.58% | +4.91% |
| ConvNeXt‑B | 42.50 | −0.02% | +0.02% | — | +0.04% | +0.28% |

**数值边界。** Swin‑T 的 336 张图片均通过 FP32 数值检查且首选类别一致。FP16 的同组全换也通过对应容差，但有 1 张图片改变首选类别。此处验证一种确实可构造的部署条件。常规原位加载不会自动产生这些偏移。

数据与方法　[FLAT.md](../experiments/merge/FLAT.md) · [aten_gates](../experiments/merge/results/tables/aten_gates.csv) · [flat_models.csv](../experiments/merge/flat_models.csv) · [flat_models](../experiments/merge/results/tables/flat_models.csv) · [flat_numeric](../experiments/merge/results/tables/flat_numeric.csv) · [flat_placements](../experiments/merge/results/tables/flat_placements.csv)

---

<a id="brief-family"></a>

## 只保留触发点的旧实现，17 项回归都回到界内

先在 CPU 扫描 timm 的 472 个适用定义，去掉最早看过的八个。剩余 464 个中，按注册顺序打平会让 53 个模型出现至少一个地址触发点，分属 11 个实现类。在每类选参数量最小的命中模型，并配上同类参数量最接近的未命中模型。Swin V2 CR 缺对照。

| 类 | 变路 / 调用 | 批 1 | 批 16 | 保留 16 | 对照 1 | 对照 16 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ConViT | 20 / 25 | +2.41↑ | +2.03↑ | +0.01· | 0.00· | +0.05· |
| GCViT | 2 / 25 | +1.43↑ | +4.56↑ | +0.05· | −0.02· | +0.11· |
| MambaOut | 21 / 44 | +3.13↑ | +2.49↑ | −0.04· | 漂移 | −0.03· |
| MaxxVit | 10 / 44 | +5.00↑ | +16.79↑ | +0.05· | +0.21· | +0.03· |
| MetaFormer | 1 / 1 | +0.06· | −0.04· | −0.05· | +0.03· | +0.01· |
| Swin | 25 / 29 | +5.78↑ | +9.64↑ | +0.04· | +0.10· | +0.06· |
| Swin V2 | 26 / 29 | +5.41↑ | +8.74↑ | +0.02· | +0.04· | −0.04· |
| Swin V2 CR | 2 / 32 | +1.38↑ | +3.86↑ | +0.07· | — | — |
| TinyViT | 2 / 20 | +0.42· | +0.38· | +0.06· | +0.05· | +0.08· |
| ViT RelPos | 25 / 25 | +3.27↑ | +5.11↑ | +0.04· | 漂移 | +0.04· |
| VOLO | 4 / 41 | 漂移 | +1.47↑ | +0.04· | 漂移 | +0.06· |

打平后的新旧整模耗时变化，FP32，单位 %。保留列只让受影响的 LayerNorm 沿用旧实现。↑、↓ 表示两个复测区间均越过 ±1% 的对应界限，· 在界内，? 未决。两种批量各有 138/697 个调用改变路径，与事先根据地址和分支所做的预测相符。

| 组 | 布局 | 设置 | 可比 | 慢 1 | 慢 2 | 慢 5 | 逐个 | 界内 | 未决 | 失效 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 命中 | 原位 | 22 | 21 | 0 | 0 | 0 | 0 | 20 | 1 | 1 |
| 命中 | 打平 | 22 | 21 | 17 | 13 | 6 | 17 | 4 | 0 | 1 |
| 命中 | 保留旧核 | 22 | 21 | 0 | 0 | 0 | 0 | 21 | 0 | 1 |
| 对照 | 原位 | 20 | 19 | 1 | 0 | 0 | 0 | 18 | 0 | 1 |
| 对照 | 打平 | 20 | 17 | 0 | 0 | 0 | 0 | 17 | 0 | 3 |
| 对照 | 保留旧核 | 20 | 17 | 0 | 0 | 0 | 0 | 17 | 0 | 3 |

慢 1、2、5 为越过各百分比界限的设置数。逐个还要求 14 个请求中位数均慢过 1%。失效均为对照漂移。17 项来自 9 个模型。原位对照也有 1 项慢 1.31%，无法用地址解释。这 21 个模型仍只验证一项 PR。

数据与方法　[FAMILY_SELECTION.md](../experiments/merge/FAMILY_SELECTION.md) · [FAMILY.md](../experiments/merge/FAMILY.md) · [family_cohort](../experiments/merge/results/tables/family_cohort.csv) · [family_panel](../experiments/merge/results/tables/family_panel.csv) · [family_aggregates](../experiments/merge/results/tables/family_aggregates.csv) · [family_numeric](../experiments/merge/results/tables/family_numeric.csv)

---

<a id="brief-estimate"></a>

## 调用次数、行数和元素数，哪种能解释回归大小

最初六个模型上，汇总 FP32 变路位置独立计时的额外耗时。按调用次数、行数或元素数算出单位代价，用另外 11 个命中模型的调用轨迹与旧版时间外推。首处与最大位置各用单点按元素估算，再乘以总调用数。

![菱形为预先选定的按元素估计，圆点为两轮复测，绿线为 1%。未因预测误差而排除样本。](merge/figures/address-projections.svg)

| 预测依据 | 平均误差 | 中位 | 最差 | 1% 检出 / 多报 | 2% | 5% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 预测无变化 | 3.97 | 3.13 | 16.79 | 0 / 0 | 0 / 0 | 0 / 0 |
| 首处外推 | 3.82 | 2.49 | 16.79 | 2 / 0 | 2 / 0 | 1 / 0 |
| 最大位置 | 3.83 | 3.13 | 16.79 | 4 / 0 | 3 / 0 | 1 / 1 |
| 变路次数 | 8.57 | 3.73 | 41.88 | 14 / 2 | 10 / 3 | 4 / 4 |
| 变路元素数 | 1.84 | 1.19 | 12.59 | 15 / 0 | 10 / 0 | 3 / 1 |
| 变路行数 | 0.67 | 0.21 | 2.98 | 16 / 0 | 10 / 0 | 3 / 1 |
| 任一变路 | — | — | — | 17 / 4 | 13 / 7 | 6 / 14 |

列出 21/22 项可比设置的绝对误差，单位百分点。分类统计另去掉区间未决项。MaxxVit 批量 16 有 458,752 行，按元素预计多耗时 4.20%，按行预计 19.77%，实际 16.79%。MetaFormer 只有 16 行，实际 −0.04%。这项分析在看到两轮运行后提出，第三轮前固定全部估计。仅用于比较同一地址条件下的外推方式。

数据与方法　[ADDRESS_TRANSFER.md](../experiments/merge/ADDRESS_TRANSFER.md) · [address_predictions_frozen.csv](../experiments/merge/address_predictions_frozen.csv) · [address_rates](../experiments/merge/results/tables/address_rates.csv) · [address_effects](../experiments/merge/results/tables/address_effects.csv) · [address_summary](../experiments/merge/results/tables/address_summary.csv)

---

<a id="score-strict"></a>

## 固定 1,025 个 token，整段加速与解码回归并存

PyTorch [#144679](https://github.com/pytorch/pytorch/pull/144679) 改了 Softmax 的分支选择。把两份历史实现接到 Pythia‑70M 的显式注意力上，在同样 9 篇会议记录上测 BF16 前向。改变已有前缀与本次新增长度，计时只含新增部分。旧前缀用原生实现预先构造。

| 输入 | 新增 | 裸核 | 含转换 | 首层 | 前三层 | 全部六层 | 复原 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 整段 | 1025 | −69.48 | −49.17 | −3.74 | −11.21 | −22.24 | −0.05 |
| 分块 | 128 | −50.00 | −34.78 | −1.13 | −3.39 | −4.59 | −0.07 |
| 解码 | 1 | 0.00 | +13.33 | +0.40 | +0.68 | +4.05 | +0.13 |

表中均为耗时变化 %。全换在整段和解码时方向相反，三轮均支持超过 2% 的差异。复原同时回到旧的 1,024 分界并关闭新增寄存器路径。三项的复原都在 2% 带内。全旧、全换与复原均通过半容差，下一词元均一致。旧实现副本偏差小于 1%。

### 回到四个模型，为每项修改保留全部 38 个 BF16 配置

| 改动 | 附加要求 | 可比 | 裸核慢 | 含转换慢 | 全换慢 | 快 | 带内 |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 122970 | 原容差 | 15 | 6 | 6 | 6 | 0 | 9 |
| 122970 | 加预测 | 12 | 3 | 3 | 3 | 0 | 9 |
| 122970 | 半容差 | 9 | 3 | 3 | 3 | 0 | 6 |
| 122970 | 两项都加 | 7 | 1 | 1 | 1 | 0 | 6 |
| 144679 | 原容差 | 23 | 0 | 1 | 3 | 8 | 12 |
| 144679 | 加预测 | 20 | 0 | 1 | 2 | 6 | 12 |
| 144679 | 半容差 | 13 | 0 | 1 | 2 | 4 | 7 |
| 144679 | 两项都加 | 11 | 0 | 1 | 2 | 2 | 7 |

原判据要求算子、核与整模数值有效。另查整模的两个端点，要求 9 条请求均保持首选词元，或将各数值容差减半。核与含转换慢要求多耗时 20%，整模用 2% 乘法界限。首选词元一致无法保证后续生成一致。这里只测显式注意力，默认后端需另查实际调用。

数据与方法　[SCORE_PATH.md](../experiments/merge/SCORE_PATH.md) · [SOFT.md](../experiments/merge/SOFT.md) · [score_path_scenarios](../experiments/merge/results/tables/score_path_scenarios.csv) · [score_path_cells](../experiments/merge/results/tables/score_path_cells.csv) · [score_path_checks](../experiments/merge/results/tables/score_path_checks.csv)

---

<a id="brief-native"></a>

## 上层调用消失，底层优化还会影响推理吗？

用四个预训练语言模型的 76 个输入配置切到默认 SDPA。Python 层都未显式调用 Softmax，12 个配置的 CUDA 图里仍有独立 Softmax 核。选出 Qwen2.5 0.5B，在原始模型内拦截 ATen 的底层算子。保留默认后端选择与掩码。

| 配置 | 总长 | 新增 | KV 头 | 命中 / 24 | #122970 | #144679 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 1024 | 1024 | 2 | 24 | −0.01% | 0.00% |
| FP32 | 1025 | 1 | 2 | 24 | −0.69% | +1.19% |
| FP32 | 1025 | 2 | 14 | 0 | 0.00% | 0.00% |
| FP32 | 1025 | 128 | 14 | 0 | +0.09% | +0.05% |
| FP32 | 1025 | 1024 | 14 | 0 | −0.01% | −0.02% |
| FP32 | 1025 | 1025 | 2 | 24 | +6.70% | −7.21% |
| 展开 | 1025 | 1025 | 14 | 0 | 0.00% | −0.01% |
| BF16 | 1025 | 1025 | 2 | 0 | +0.08% | 0.00% |

**只改表示。** FP32 整段 1,025，保持相同权重、输入和因果限制。在展开组，先让 Transformers 重复 KV 头，再调用 SDPA。两种表示各自对比两次历史提交的新旧版。没有触发替换时，两次赋值的输出必须完全相同，计时差只作对照。

| 改动 | 显式裸核 | 显式整模 | 默认首层 | 默认全换 | 默认复原 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 122970 | +178.91% | +7.05% | +0.31% | +6.70% | −0.23% |
| 144679 | −72.21% | −7.57% | −0.27% | −7.21% | +0.02% |

第二表固定为 FP32 整段 1,025，9 条真实会议文本。复原分别保留新版实现、恢复原线程块大小或同时恢复两个分支选择。裸核单独计时，其余测至末词元完整输出。这里研究两个特定历史提交能否进入默认路径，每项都只计一个 PR。

数据与方法　[SCORE_PATH.md](../experiments/merge/SCORE_PATH.md) · [SCORE_FP.md](../experiments/merge/SCORE_FP.md) · [SDPA_INTERNAL.md](../experiments/merge/SDPA_INTERNAL.md) · [score_fp_series](../experiments/merge/results/tables/score_fp_series.csv) · [sdpa_internal_cells](../experiments/merge/results/tables/sdpa_internal_cells.csv) · [sdpa_internal_nodes](../experiments/merge/results/tables/sdpa_internal_nodes.csv)

---

<a id="brief-two-panels"></a>

## 同一改动有三种不同的方向反转

首批 281 个整模设置中，舍去一个诊断 PR，同一注意力改动仅保留 Git 实现。剩 12 项、227 个设置。后批另有 8 项、314 个设置。两批都要求目标路径实际执行、输出合格且重复旧版稳定。未通过 RQ1 开发门槛的改动也可以用于机制分析。两批采用各自的输入和计时协议。

| 来源 | 可比 | 稀释 | 全换仍小 | 累积 | 累积快 | 累积慢 | 处反 | 局反 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 首批 | 211 | 81 / 9 | 29 / 5 | 52 / 7 | 44 / 6 | 8 / 2 | 3 / 1 | 5 / 1 |
| 后批 | 255 | 86 / 7 | 29 / 5 | 86 / 6 | 41 / 5 | 45 / 4 | 0 / 0 | 0 / 0 |

各格为设置数与涉及的 PR 数。稀释要求算子有明确损益而单处替换的模型变化落在 ±1% 内。全换仍小用同一算子判据，另看全换落在带内的有多少。累积要求单处在界内，全换超界，且同块增量同向超出 1 个百分点。各类现象允许重叠。

**处反**比较只换一处与全换，**局反**比较同一处的单测与全换。二者都固定输入。再固定全部位置，对**输入反转**逐对核查。每次只改同模型、同 PR 和同一实现的一项登记参数，包括用预填充长度同时决定查询长和总长的设置。

| 来源 | 配对 | 可比 | 有判定 | 反转对 | 涉及 PR | 涉及设置 | 筛查反转 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 首批 | 相邻 | 157 | 144 | 13 | 3 | 22 | 6 |
| 首批 | 任意 | 229 | 205 | 17 | 3 | 26 | 10 |
| 首批 | 相邻 2% | 157 | 147 | 10 | 1 | 17 | 4 |
| 后批 | 相邻 | 219 | 187 | 6 | 2 | 12 | 0 |
| 后批 | 任意 | 506 | 428 | 24 | 3 | 30 | 10 |
| 后批 | 相邻 2% | 219 | 206 | 2 | 1 | 4 | 0 |

相邻指计划列表上的相邻值，数值未必相差一。筛查反转再要求其中一端的第 0 轮全换加速至少 1.10×，并且这种收益在复测时确认。配对有共享输入。这里统计现象覆盖面，不把它们视作独立样本。

数据与方法　[VIEWS.md](../experiments/merge/VIEWS.md) · [LATER_TRANSFER.md](../experiments/merge/LATER_TRANSFER.md) · [MODEL_PAIRS.md](../experiments/merge/MODEL_PAIRS.md) · [transfer_views](../experiments/merge/results/tables/transfer_views.csv) · [later_transfer_summary](../experiments/merge/results/tables/later_transfer_summary.csv) · [model_sensitivity](../experiments/merge/results/tables/model_sensitivity.csv)

---

<a id="mix-outcome"></a>

## 同一个部署，哪类请求多了会抵消全部收益？

同一条 CUDA 流上连续重放八个完整前向，中间不插入计时和复位。对每组先在八次轮转中取配对中位数，再汇总四组。用后两轮的中位数平均作点估计。判定方向时要求这两轮中所有组相对两份旧图的效果均在同一侧。灰带是 ±1%，三个纵轴刻度不同。

![每组横轴为八次中的 B 类调用数。蓝点为全部改用新版，绿点仅在 A 类使用新版。叉号标注此前对全部使用新版的预测。横向错开便于辨认。](merge/figures/model-share.svg)

| 模型 | 预测占比 | 预测 k | 实测 k | 超过 1% | 左侧 % | 右侧 % | 最大误差 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TinyLlama | 22.9% | 1 / 2 | 1 / 2 | 1 / 3 | −3.17 | +0.58 | 0.34 |
| ResNet-50 | 81.9% | 6 / 7 | 6 / 7 | 5 / 8 | −0.59 | +0.39 | 1.02 |
| Qwen3 | 79.8% | 6 / 7 | 6 / 7 | 5 / 8 | −1.01 | +0.32 | 0.66 |
| Qwen2.5 | 16.4% | 1 / 2 | 排除 | 排除 | 排除 | 排除 | — |

**如何读表。** 每对 k 依次给出最后一次加速、第一次变慢。实测 k 只看正负。“超过 1%”要求效应越过灰带。左右两列是预测分界两侧实际测得的变化。最大误差取九种均匀穿插配比中预测和实测相差最大的百分点数。没有对测量点之间的时间做插值。

TinyLlama 保持总长 2,048 不变，变更查询长。ResNet-50 保持图像尺寸 224 × 224 不变。Qwen3 均只解码一个词元，把长请求截到 65 个词元也会改变当前内容和缓存。Qwen2.5 的混合估计因数值检查未过而保留空缺。

数据与方法　[MIX.md](../experiments/merge/MIX.md) · [MIX_DECODE.md](../experiments/merge/MIX_DECODE.md) · [mix_effects](../experiments/merge/results/tables/mix_effects.csv) · [mix_crossings](../experiments/merge/results/tables/mix_crossings.csv) · [mix_decode_effects](../experiments/merge/results/tables/mix_decode_effects.csv) · [mix_decode_crossings](../experiments/merge/results/tables/mix_decode_crossings.csv)

---

<a id="warning-limit"></a>

## 一条 PR 结论能否直接用于每个模型设置？

维护者要决定是否排查一次改动，部署方要判断它是否会拖慢某个工作负载。这里保留 RQ1 放行的改动，按 RQ3 的全换相对全旧作判断。前组、后组沿用各自的模型样本。未通过数值、重复基线或路径检查的设置不参加计算。

![仅画至少一处确认回归的 PR。绿色和橙色分别为整模变快和变慢的设置数。右侧另列在 ±1% 内和无法判定的设置。](merge/figures/deployment-conflicts.svg)

### 假设已知每个设置的结果

某 PR 有 H 个设置变慢，另有 B 个设置加速或在阈值内。若整项统一报警，连带标记 B 个。统一不报会漏掉 H 个。两种错误等价时，至少错 min(H, B) 个。每个 PR 单独取较小数再相加。未决项不计为安全。

| 样本 | 界线 | 可判 | 双向 PR | 最少错 | 仅快慢 | 全检出 | 留全收益 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 前组 | ±1% | 168 | 3 | 21 | 13 | 19 | 20 |
| 前组 | ±2% | 172 | 1 | 19 | 11 | 11 | 12 |
| 后组 | ±1% | 192 | 3 | 41 | 13 | 33 | 37 |
| 后组 | ±2% | 199 | 1 | 26 | 2 | 23 | 2 |

“仅快慢”删去持平项再算下界。末两列分别为不漏回归时至少会标记多少加速设置、保留所有加速设置时至少漏掉多少回归。界线改变时，原可判的设置也可能变为未决。这衡量统一决定的局限，不能据此认定项目不该合并。

数据与方法　[DEPLOYMENT_WARNINGS.md](../experiments/merge/DEPLOYMENT_WARNINGS.md) · [model_settings](../experiments/merge/results/tables/model_settings.csv) · [deployment_warning_prs](../experiments/merge/results/tables/deployment_warning_prs.csv) · [deployment_warning_summary](../experiments/merge/results/tables/deployment_warning_summary.csv)

---

<a id="traffic-forward"></a>

## 不同长度各测一次，能代表每次解码吗？

[LMDeploy #3510](https://github.com/InternLM/lmdeploy/pull/3510) 在短前缀和长前缀上方向不同。用 28,185 个公开请求的长度来分配权重。全体单词元调用记为所有步。首步取每个请求的第一次解码。长度等权给每种出现过的解码长度相同权重。 解码长度包含正在处理的词元。提示词未公开，这里用其他文档填充。

![颜色标出解码长度范围。条内数字为这种权重下的占比。数据经汇总，未使用原始时间戳。](merge/figures/traffic-mass.svg)

| 权重 | 均长 | Qwen3 % | 区间 % | Qwen2.5 % | 区间 % |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 代码 · 所有步 | 2133 | × | — | −7.24↓ | [−7.71, −6.64] |
| 代码 · 首步 | 2049 | −3.82↓ | [−4.18, −3.56] | −6.84↓ | [−7.32, −6.27] |
| 代码 · 长度等权 | 3893 | −8.02↓ | [−8.22, −7.77] | −13.08↓ | [−13.51, −12.67] |
| 对话 · 所有步 | 1227 | −2.03↓ | [−2.35, −1.60] | −3.65↓ | [−4.33, −3.01] |
| 对话 · 首步 | 1156 | × | — | −3.43↓ | [−3.93, −2.74] |
| 对话 · 长度等权 | 3612 | −7.48↓ | [−7.94, −7.15] | −12.19↓ | [−13.46, −11.66] |

单次完整前向，批量 1，FP16，改全部层。每轮每格独立分层抽 13 组，每组 16 个长度。分子为组内配对增时之和，分母为旧版耗时之和。取两轮确认中位数的均值和两份旧版分母下区间外沿。↑ 慢，↓ 快，≈ 在 ±1% 内，? 未定，× 数值未过，~ 重复基线不稳。

**对话样本。** Qwen2.5 按长度等权减时 12.19%，按所有步减时 3.65%。两者的组内配对差估计为 +8.43 个百分点。4,306,376 是由轨迹推算的步数。实际测的是 7,488 个单步整模样本，含首轮，未还原原服务、排队与批调度。[Azure 公开长度轨迹](https://github.com/Azure/AzurePublicDataset/blob/77ed9f007086c68a9780a2091a1259523fef508d/AzureLLMInferenceDataset2023.md)，CC BY，Patel 等，[Splitwise，ISCA 2024](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/)。

数据与方法　[TRAFFIC.md](../experiments/merge/TRAFFIC.md) · [traffic_lengths.csv](../experiments/merge/traffic_lengths.csv) · [traffic_draws.csv](../experiments/merge/traffic_draws.csv) · [traffic_impact](../experiments/merge/results/tables/traffic_impact.csv)

---

<a id="nms-heap"></a>

## 只多一个框，性能反转跟着哪个边界走？

Torchvision [#8766](https://github.com/pytorch/vision/pull/8766) 将非极大值抑制（NMS）的筛选从 CPU 移到 GPU。旧版把重叠掩码传回主机。每行需 ⌈框数 / 64⌉ 个 64 位数。16,383 和 16,384 个框都用 256 × 256 的线程块网格，掩码却在后者达到 32 MiB。固定 FP32、互不重叠和严格递减分数，短输入是长输入的前缀。

| 框数 | 列数 | MiB | 原环境 | 16,320 | 16,384 | 16,448 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,319 | 255 | 31.7485 | 3.33↑ | 3.34↑ | 3.32↑ | 3.32↑ |
| 16,320 | 255 | 31.7505 | 3.33↑ | 0.61↓ | 3.32↑ | 3.32↑ |
| 16,383 | 256 | 31.9980 | 3.26↑ | 0.59↓ | 3.23↑ | 3.23↑ |
| 16,384 | 256 | 32.0000 | 0.59↓ | 0.59↓ | 0.59↓ | 3.27↑ |
| 16,385 | 257 | 32.1270 | 0.65↓ | 0.65↓ | 0.65↓ | 3.55↑ |
| 16,447 | 257 | 32.2485 | 0.65↓ | 0.65↓ | 0.65↓ | 3.53↑ |
| 16,448 | 257 | 32.2505 | 0.65↓ | 0.65↓ | 0.65↓ | 0.64↓ |

末四列是新版与旧版的耗时比。↑ 慢逾 20%，↓ 加速逾 1.10×，? 未定，~ 基线不稳。后三列在独立进程里移动 glibc 的内存映射门槛，放在列名所指框数与前一框之间。每个位置单独比较两侧，排除掩码网格变化。

| 设置位置 | 框数 | 旧 ms | 新 ms | 耗时比 | 临时目标 ms | 复用目标 ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,320 | 16,319 | 5.00 | 16.68 | 3.34↑ | 1.92 | 1.91 |
| 16,320 | 16,320 | 27.57 | 16.71 | 0.61↓ | 22.13 | 2.14 |
| 16,384 | 16,383 | 5.09 | 16.45 | 3.23↑ | 2.03 | 1.94 |
| 16,384 | 16,384 | 27.71 | 16.48 | 0.59↓ | 22.28 | 2.15 |
| 16,448 | 16,447 | 5.13 | 18.12 | 3.53↑ | 2.10 | 1.99 |
| 16,448 | 16,448 | 28.17 | 18.15 | 0.64↓ | 22.57 | 2.23 |

末两列完全去掉 NMS，仅将同样大小的张量传回主机。每处改动在两个独立确认进程和两份旧版下都须过线。三个静态门槛有 3 处的相邻输入产生反转，多重比较检查保留 3 处。原环境随进程历史变化，单列观察。

数据与方法　[NMS_HEAP.md](../experiments/merge/NMS_HEAP.md) · [nms_heap_effects](../experiments/merge/results/tables/nms_heap_effects.csv) · [nms_heap_transitions](../experiments/merge/results/tables/nms_heap_transitions.csv) · [nms_heap_runs](../experiments/merge/results/tables/nms_heap_runs.csv)

---

<a id="nms-forward"></a>

## 换掉检测器里的全部 NMS，前向相差多少？

固定权重，在每个模型中将同一 PR 的所有位置换到新版，与其父提交比较。7 个检测器 × 3 套参数 × 5 次改动。每格是完整前向时间的相对变化（%）。↑ 慢逾 1%，↓ 快逾 1%，≈ 区间在 ±1% 内，? 未定，· 无切换，× 数值未过，~ 重复基线不稳。

| 配置与模型 | #1704 | #3426 | #4990 | #8766 | #8925 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 默认 · Faster R50 | −0.1≈ | +1.3↑ | −1.3↓ | +0.7≈ | · |
| 默认 · Faster 320 | −0.2≈ | · | · | +0.7? | · |
| 默认 · Mask R50 | −0.1≈ | +1.2↑ | −1.1↓ | +0.5≈ | · |
| 默认 · RetinaNet | −0.1≈ | × | × | +0.2≈ | · |
| 默认 · FCOS | 0.0≈ | 0.0? | 0.0? | +0.1≈ | · |
| 默认 · SSD300 | −0.2≈ | × | × | +1.7? | · |
| 默认 · SSDLite | −1.3? | × | × | × | × |
| 低分 · Faster R50 | −0.1≈ | +10.4↑ | −9.4↓ | +0.8≈ | · |
| 低分 · Faster 320 | −0.2≈ | · | · | +1.2? | · |
| 低分 · Mask R50 | −0.1≈ | × | × | +0.5≈ | · |
| 低分 · RetinaNet | −0.3≈ | × | × | +0.5≈ | · |
| 低分 · FCOS | −0.3≈ | × | × | +1.8↑ | · |
| 低分 · SSD300 | −2.3↓ | × | × | × | × |
| 低分 · SSDLite | × | × | × | × | × |
| 调限 · Faster R50 | −0.8≈ | × | × | +1.8↑ | +1.9↑ |
| 调限 · Faster 320 | −0.2≈ | +0.1≈ | 0.0≈ | +1.8? | · |
| 调限 · Mask R50 | −0.6≈ | × | × | × | × |
| 调限 · RetinaNet | −1.9↓ | × | × | × | × |
| 调限 · FCOS | −2.0↓ | × | × | × | × |
| 调限 · SSD300 | −0.6≈ | × | × | × | × |
| 调限 · SSDLite | −1.0? | × | × | × | × |

| 每组 35 格 | 慢 | 快 | 限内 | 未定 | 无切换 | 数值 | 不稳 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 默认 | 2 | 2 | 10 | 5 | 8 | 8 | 0 |
| 低分 | 2 | 2 | 8 | 1 | 7 | 15 | 0 |
| 调限 | 2 | 2 | 6 | 2 | 1 | 22 | 0 |

低分降低置信门槛，调限再改候选上限。共用 36 张图，后两轮各 12 张，每图 11 组配对。取两轮中位数均值，两轮和两份旧版均需过线。改用 ±2% 后，32 格限内，12 格未定，没有格子确认快慢。五项 PR 共享历史。

数据与方法　[NMS_MODELS.md](../experiments/merge/NMS_MODELS.md) · [nms_revisions.csv](../experiments/merge/nms_revisions.csv) · [nms_model_effects](../experiments/merge/results/tables/nms_model_effects.csv) · [nms_model_summary](../experiments/merge/results/tables/nms_model_summary.csv)

---

<a id="nms-retina"></a>

## 局部降幅缩小，整模反而省得更多

[#1704](https://github.com/pytorch/vision/pull/1704) 在 RetinaNet R50 v2 只有一处调用。固定 0.001 置信门槛、同一批图和权重。每个特征层的候选上限从 1,000 提到 4,000。两种配置各有 36 张图在旧版、重复旧版和新版上精确通过中间与末端检查。

| 每层上限 | 实发框数范围 | 局部 | 增时 µs | 时间比 | 整模 | 增时 µs |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 4,400 至 5,000 | −13.64% | −95.8 | 1.84% | −0.26% | −101.8 |
| 4,000 | 15,504 至 20,000 | −3.75% | −1384.0 | 50.56% | −1.87% | −1372.8 |

时间比是旧版局部单测耗时与旧版完整前向耗时之比。两者分开计时，不能把这个比值当作轨迹实测占比。两配置的模型输出可以不同。上表的节省都相对本行的旧实现，不能推断提高上限会加快整模。

**逐图做差。** 在每张确认图上取上限 4,000 的 PR 效果减去 1,000 的效果。增时为新版减旧版，负值表示更多节省。归一估计先将每个配置的局部增时除以该配置旧版整模时间。pp 是百分点。与先汇总再相减会略有差异。

| 变化量 | 配对估计 | 分轮包络 | 联合检查 | 正 | 负 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 局部相对 pp | +9.93 | +8.60 至 +10.93 | +8.43 至 +11.06 | 22 | 2 |
| 局部增时 µs | −1286.57 | −1503.91 至 −1014.56 | −1519.00 至 −1002.78 | 0 | 24 |
| 归一估计 pp | −1.59 | −1.86 至 −1.46 | −1.96 至 −1.43 | 0 | 24 |
| 实测整模 pp | −1.62 | −1.92 至 −1.41 | −2.01 至 −1.27 | 0 | 24 |

分轮取两轮中位数的均值及四种旧版组合的区间包络。联合检查在 24 张图中取第 3 和第 22 位，覆盖 70 对配置 × 4 个指标 × 4 种旧版组合 × 两端。末两列按原旧版计图。

**FCOS 上也看到这一排序。** 局部从 −12.35% 到 −3.65%，整模从 −0.26% 到 −1.99%。24 张确认图逐张均如此。两个模型共享 PR 和图片。本页的事后分析比较收益大小，两个配置里优化方向一致。

数据与方法　[NMS_SENSITIVITY.md](../experiments/merge/NMS_SENSITIVITY.md) · [nms_model_contrasts](../experiments/merge/results/tables/nms_model_contrasts.csv) · [nms_model_differences](../experiments/merge/results/tables/nms_model_differences.csv) · [nms_model_effects](../experiments/merge/results/tables/nms_model_effects.csv) · [nms_model_requests](../experiments/merge/results/tables/nms_model_requests.csv)

---

<a id="nms-cap"></a>

## 保持默认置信门槛，只提高提议框上限

在 Torchvision [#8925](https://github.com/pytorch/vision/pull/8925) 的公开基准中，真正改变分支的 4 个输入全部加速。第一批图上，调限同时改了置信门槛。Faster R-CNN R50 v2 全换增加 +1.90%，MobileNet 版没触发。看到这个结果后，按原抽样顺序另取 **36 张互不重叠的 COCO 图片**，在前一模型中固定最终门槛 0.05。

**只把提议网络每层进入 NMS 前的候选上限从 1,000 调到 4,000。** 同一张图片在两种上限下分别比较新旧版，保留骨干和检测头，批量 1。实际进入这次 NMS 的框数分别为 4,507–4,819 和 14,382–15,961。旧版超过 5,000 框后逐类执行，新版到 25,000 仍只调用一次。

| 上限 | 替换范围 | 有效 | 切换 | 增时 % | 区间 % | 判定 | 严格 |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| 1,000 | 只换提议 | 36 | 0 | 0.00 | −0.02 至 +0.04 | 无切换 | 无切换 |
| 1,000 | 只换分类 | 36 | 0 | 0.00 | −0.02 至 +0.03 | 无切换 | 无切换 |
| 1,000 | 两处全换 | 36 | 0 | 0.00 | −0.02 至 +0.03 | 无切换 | 无切换 |
| 4,000 | 只换提议 | 32 | 36 | — | — | 排除 | 排除 |
| 4,000 | 只换分类 | 32 | 0 | — | — | 排除 | 排除 |
| 4,000 | 两处全换 | 32 | 36 | — | — | 排除 | 排除 |

**这次复核不能确认性能回归。** 切换列按实际改变路径的图片计。高上限组有 4 张图的旧版未通过与发布版的中间检查，其中 4 张最终输出仍相同。包括两种上限间的配对比较在内，未通过的整组结果保留在原始记录里，不删除个别图片重算。

**复核规则。** 每个进程 12 张新图，每图 11 个交错块。三轮中位数取平均，区间包住三轮与两个旧版分母的各个区间。整模边界 ±1%，需全部 36 张图核对中间输入、有序索引和最终输出。严格列再合并图片，对 69 个检验的 276 个单侧尾统一修正。此例复核同一个 PR，不能扩充样本分母。

数据与方法　[NMS_CAP.md](../experiments/merge/NMS_CAP.md) · [nms_cap_images.csv](../experiments/merge/nms_cap_images.csv) · [nms_model_effects](../experiments/merge/results/tables/nms_model_effects.csv) · [nms_cap_images](../experiments/merge/results/tables/nms_cap_images.csv) · [nms_cap_arms](../experiments/merge/results/tables/nms_cap_arms.csv) · [nms_cap_effects](../experiments/merge/results/tables/nms_cap_effects.csv) · [nms_cap_contrasts](../experiments/merge/results/tables/nms_cap_contrasts.csv)

---

<a id="deployment-budget"></a>

## 每项改动只测两个部署，能查出整模回归吗？

**选到问题设置和在那里发出警告，是两个步骤。** 保留通过 RQ1 门槛且做过模型实验的 PR，前组 10 项、后组 7 项。两组各 4 项在至少一个设置中确认整模慢逾 1%。在每项 PR 内挑两个不同部署。每个部署测一次预定位置的局部工作负载，沿用首轮的多次配对。局部增时超过 20% 则报警。

| 优先项 | 前组选中 | 前组定位 | 后组选中 | 选中未报 | 后组定位 | 后组整模测 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 随机 | 2.38 | 1.80 | 1.57 | 0.39 | 1.19 | 1.55 |
| 最小 | 1.50 | 1.00 | 2.00 | 2.00 | 0.00 | 2.00 |
| 最大 | 3.67 | 2.67 | 1.83 | 0.00 | 1.83 | 1.83 |
| 两端交替 | 2.33 | 1.33 | 3.50 | 2.00 | 1.50 | 3.50 |
| 调用最多 | 2.61 | 1.61 | 1.07 | 0.00 | 1.07 | 1.07 |
| 次数 × 大小 | 3.67 | 2.67 | 2.00 | 0.00 | 2.00 | 2.00 |

单位为 PR 数，满分各 4 项。只要选中一个整模确认变慢的部署就算选中。**定位还要求在同一部署报警。** 末列只改筛查信号，用全位置替换后的整模首轮增时超过 1%，需要运行模型。各行部署数相同，未控制秒数。

**后组两端交替。** 预期选中 3.50 项，有 2 项在选中的回归设置上没有局部报警，定位 1.50 项。同一批选择改用整模筛查，定位 3.50 项。仅增加输入覆盖无法保证独立算子的门槛足够灵敏。

排序前排除没有调用的设置，保留数值失败与不稳定项并扣除名额。大小取所测位置的张量元素数或逻辑规模，次数取实际受影响的调用数。同值均匀随机，按组合精确求期望。事后重放已测清单，不能凭四项回归确定普遍有效的排序。

数据与方法　[DEPLOYMENT_BUDGET.md](../experiments/merge/DEPLOYMENT_BUDGET.md) · [deployment_budget_inputs](../experiments/merge/results/tables/deployment_budget_inputs.csv) · [deployment_budget_selection](../experiments/merge/results/tables/deployment_budget_selection.csv) · [deployment_budget_summary](../experiments/merge/results/tables/deployment_budget_summary.csv)

---

<a id="merge"></a>

## 合并之前，维护者可以做的四个检查

### 1　记录测试究竟覆盖了哪条路径

记录新旧提交、实际编译选项、硬件、输入生成器和数值要求。标明尺寸来自作者的公开测试、项目中的模型配置，还是研究者自选。确认推理时会调用目标实现，包括设备分配、融合和缓存分派。

### 2　让新增输入检验一个具体假设

| 源码变化 | 优先补的对照 | 需要固定的条件 |
| :--- | :--- | :--- |
| 分块或整除分支 | 边界前、边界、边界后 | 批量、其他维度与重叠数据 |
| 缓存读写或分派 | 单 token、混合批次、预填充 | 最终序列长度、页映射 |
| 索引或采样 | 真实频次、置换、压力分布 | 形状、访问集合或预期输出 |
| 按输入或输出分工 | 相同输出、不同重复次数 | 输出总量、数据类型 |
| 大量重复调用 | 关键位置、计划中的全部位置 | 同一全旧基线、真实权重 |

### 3　报警之后先复核，再决定是否拦截

先复现相同输入，检查两端正确性和重复旧版的波动。若未确认，继续使用剩余测试预算。相对回归幅度与新增微秒都要报告。分别检验“有问题的 PR 被标记”和“复现输入已定位”，记录实付的秒数。

### 4　用计划上线的替换范围验证收益

新增耗时可能被整模稀释，也可能随层数累积。位置间的正负效应还会相互抵消。若只在部分路径回归，可缩小适用范围，保留原实现作对照，然后重做数值和整模性能测试。

**范围。** 新测量来自一张 A100‑SXM4‑40GB，SM 频率 1,215 MHz。驱动 580.105.08、PyTorch 2.8.0+cu126、Triton 3.4.0、NVCC 12.8.93。没有使用硬件性能计数器。GH200、RTX 6000 Ada 等待同协议复测。完整数据、失败项、时间成本与逐项分析收录在[审计报告](merge_study_zh.md)中。

数据与方法　[environment.txt](../experiments/merge/environment.txt) · [README.md](../experiments/merge/README.md)

