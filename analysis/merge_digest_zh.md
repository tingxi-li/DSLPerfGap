<a id="opening"></a>

# When GPU Kernel Optimizations Regress

An Empirical Study of Workload Sensitivity and Model-Level Impact

## 公开样例的加速比都超过 22 倍，可以合并吗？

[Paddle #40941](https://github.com/PaddlePaddle/Paddle/pull/40941) 优化了 TopK。作者测了三个长度，每次都取最大的 5,000 个元素。公开加速的几何平均为 23.10 倍。在 A100 上重放这三项，首轮图回放为 26.04 倍。**再测 16 个留出输入，2 个确认变慢，6 个确认变快。**

![控制实验使用原 PR 的父版和合并版。每行三点按右侧长度顺序自上而下排列。橙色为确认回归，绿色为确认加速，灰色为未定。横线为同时界限。](merge/figures/digest-topk.svg)

**只改 k。** 在每个长度固定同一组打乱顺序的 FP32 数。以 104,903 为例，取 5,000 个时耗时从 26.42 降至 0.98 ms。取 1 个时却从 239.6 升至 893.4 µs。三种长度都出现反转。图中每次计时前都写过 256 MiB，各进程测 31 个随机排序块。

**把同一改动接到模型。** 将历史实现接入 TinyLlama 1.1B，替换下一词过滤器中唯一的 TopK。已有 511 个缓存位置时，单步完整前向到过滤输出，k 为 1 时慢 3.04%，为 256 时快 7.45%。固定 k 核对结果后比较两版。改变 k 会影响生成语义。这里检验影响能否传到真实权重的模型，未评估在线服务。

数据与方法　[fw_published_panels](../experiments/merge/results/tables/fw_published_panels.csv) · [framework_changes](../experiments/merge/results/tables/framework_changes.csv) · [PD_RANK.md](../experiments/merge/PD_RANK.md) · [pd_rank_cases](../experiments/merge/results/tables/pd_rank_cases.csv) · [WARPER.md](../experiments/merge/WARPER.md) · [warper_effects](../experiments/merge/results/tables/warper_effects.csv)

---

<a id="changes"></a>

## 通过开发测试的改动里，有多少出现回归？

**以一次上游改动为单位。** 原试点 32 项中，17 项按统一协议重测，15 项列明排除原因。重测后仍有 GroupNorm 和 Paged Attention 两例。扩样后，主样本有 **18 项**在其他输入上回归，涉及 9 个仓库。每项也都在另一个留出输入上确认加速。

| 范围 | 落地改动 | 可比 | 放行 | 确认回归 |
| :--- | ---: | ---: | ---: | ---: |
| 主样本 · 14 个仓库 | 174 | 164 | 125 | 18 |
| 其中的后续样本 | 52 | 50 | 39 | 10 |
| 另测 OneFlow 与 Paddle | 40 | 37 | 22 | 8 |

表中第二行包含在第一行内，最后一行单列。我们按统一规则模拟合并前的筛查。指定开发输入或整组样例通过数值检查、加速达到 1.10 倍才放行。部分输入由研究者指定，不能据此推断原项目运行过同一性能测试。

### 换成开发者自己报告过的数字呢？

后续样本中有 9 项，公开数据和本机复测都满足几何平均加速至少 1.10 倍，且单项增时不超过 20%。其中 **3 项**在额外输入上回归，分别是 [ONNX Runtime #11053](https://github.com/microsoft/onnxruntime/pull/11053) 的 Tile、[PyTorch #46170](https://github.com/pytorch/pytorch/pull/46170) 的 GroupNorm 和 [#122970](https://github.com/pytorch/pytorch/pull/122970) 的 Softmax。

两个新框架中按相同规则有 8 项放行、5 项回归。再要求公开与本机的**每一个**配对样例都加速至少 1.10 倍，仍有 6 项放行、3 项回归，包括首页的 TopK。

### 确认标准有多严格？

主样本在 1,533 个留出输入中确认了 38 个回归。两次独立复测进程中，配对自助法 95% 区间的下界都必须超过新旧耗时比 1.20。再要求多花 2 µs，仍涉及 18 项改动。对计划输入做同时校正，保留 17 项。若另行剔除公开提取样本和原试点的六个仓库，60 项放行中仍有 12 项回归。选样有针对性，不能将这些比例外推到开源社区。

数据与方法　[change_index](../experiments/merge/results/tables/change_index.csv) · [workload_index](../experiments/merge/results/tables/workload_index.csv) · [PILOT_OVERLAP.md](../experiments/merge/PILOT_OVERLAP.md) · [SIMULTANEOUS.md](../experiments/merge/SIMULTANEOUS.md) · [pilot_exclusions](../experiments/merge/results/tables/pilot_exclusions.csv) · [framework_summary](../experiments/merge/results/tables/framework_summary.csv) · [fw_published_panels](../experiments/merge/results/tables/fw_published_panels.csv)

---

<a id="nearby"></a>

## 把公开输入的一个参数加减一，会发生什么？

先在论文的后续组中取 9 项改动，另取 8 项 Paddle 改动。按作者给出的数字和 A100 上的历史实现复测，两次都达到研究门槛。**从他们的 171 个输入出发，每次只改一个整数参数。** 去重后补测 2,284 个输入。这里新增的是输入，PR 数保持不变。

![每个色块计一项改动，按数量排列。各行都保留同一组 PR 作为分母。原例指有作者数字的输入。](merge/figures/neighbors-counts.svg)

**逐对判反转。** 一条原例的公开加速至少 1.10 倍，新一轮实测也确认加速。仅把其中一个参数增减一，合并版便比父版慢逾 20%。满足这三条的改动有 后续组 0/9、Paddle 2/8。

| 样本 | PR | 原例 | 加减一配对 | 新输入 | 反转原例 | 反转输入 | 涉及 PR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 后续组 | 9 | 107 | 660 | 652 | 0 | 0 | 0 |
| Paddle | 8 | 64 | 315 | 315 | 5 | 8 | 2 |

同一输入有时能由多条原例产生。表中“新输入”按每项 PR 内去重计数。在全部 975 对加减一的比较中，仅有 967 个不同的补测输入。改一个维度不一定只多一个元素，改变 TopK 的 k 还会影响输出个数。

数据与方法　[NEIGHBORS.md](../experiments/merge/NEIGHBORS.md) · [neighbors_origins.csv](../experiments/merge/neighbors_origins.csv) · [neighbors_summary](../experiments/merge/results/tables/neighbors_summary.csv) · [neighbors_links](../experiments/merge/results/tables/neighbors_links.csv)

---

<a id="mechanism"></a>

## 同一项改动，改哪个参数就会反转？

在后续样本的 10 项回归上，先复现 22 对快慢输入，再测试其余参数组合。**其中 14 个慢输入只需改一个记录的参数就能确认加速，分布在 7 项改动中。** 输入对共享 PR，不能按 22 个独立样本计算。

### GroupNorm　只多一个位置，能靠换回小分块恢复吗？

[Liger #1112](https://github.com/linkedin/Liger-Kernel/pull/1112) 每组 4 个通道。长度加一，每组多四个元素。表内以 µs 计，每行保持输入不变，分别把合并版的分块换成边界前的大小，或让编译器在编译时获知每组大小与通道数。编译器版本固定，计时排除编译。

| 长度 | 合并版分块 | 旧版 | 合并版 | 小分块 | 尺寸特化 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 8,192 | 29.7 | 23.6 | 24.6 | 21.5 |
| 2,049 | 16,384 | 34.8 | 229.4 | 31.7 | 21.5 |
| 4,096 | 16,384 | 48.1 | 45.1 | 45.1 | 31.7 |
| 4,097 | 32,768 | 66.6 | 435.2 | 429.1 | 32.8 |

在 2,049 处，缩小分块能收回大部分损失。在 4,097 处，同样操作后仍需 429.1 µs，尺寸特化才把耗时降到 32.8 µs。两次跨过分块边界，干预效果不同。

### Paged Attention　多一个查询词元就走另一条路径

[vLLM #16828](https://github.com/vllm-project/vllm/pull/16828) 固定 16 个查询头和三条请求的最终长度 523、37、2,011。最后一条请求的查询从 1 个词元变成 2 个，旧版开始执行预填工作，缓存写入加读取的新旧耗时比从 **2.146 降至 0.116**。

在 1 个词元时，只给旧版换上新版 V 布局，比值为 2.194。只给合并版恢复旧布局，比值为 0.973。分母均为旧版。这个干预定位到布局，不能据耗时推断缓存命中率。96 项 BF16 比较都满足相对 L2 误差不超过 0.005，收紧到 0.002 则全部排除。

### Embedding　改变重复索引并未确认相同幅度的变化

两项索引改动中，168 次分布对照都未确认新旧耗时比改变超过 1.10 倍。137 个区间落在 1/1.10 至 1.10 内，另 31 个未定。绝对耗时仍可能随索引改变。

数据与方法　[later_grid_summary](../experiments/merge/results/tables/later_grid_summary.csv) · [group_factorial](../experiments/merge/results/tables/group_factorial.csv) · [kv_mixed_summary](../experiments/merge/results/tables/kv_mixed_summary.csv) · [kv_mixed_checks](../experiments/merge/results/tables/kv_mixed_checks.csv) · [index_effect](../experiments/merge/results/tables/index_effect.csv)

---

<a id="models"></a>

## 从调用一次到全网替换，整模多花多少时间？

两批选定的模型实验分别覆盖 12 和 8 项改动，227 个设置中 211 个、314 个中 255 个可比。按同一设置下的整模旧版耗时计算变化，确认增减要求超过 ±1% 的界限。区间跨界时保留未定。

### 稀释和累积　Qwen2.5-3B，批量 1，FP16

| 算子 | vLLM | 单次算子 | 替换一处 | 全部 36 处 |
| :--- | ---: | ---: | ---: | ---: |
| SwiGLU · 解码 | [#29512](https://github.com/vllm-project/vllm/pull/29512) | −35.71% | +0.06% | −1.90% |
| 注意力 · 查询 1 个 | [#16828](https://github.com/vllm-project/vllm/pull/16828) | +112.87% | +1.29% | +47.22% |
| 注意力 · 查询 2 个 | [#16828](https://github.com/vllm-project/vllm/pull/16828) | −88.28% | −2.27% | −81.73% |

**稀释。** SwiGLU 使用公开提取实现，缓存 128 个词元。第 19 层单测省下约 36%，但只换这一处时，整模点估计接近零。换完 36 处才节约约 2%。

**累积。** 注意力采用 Git 历史代码，最终长度固定在 2,048。一个查询词元时，单处替换的整模区间为 +0.87% 至 +1.34%，未能确认超过 1%。全部替换后慢 47.22%。两个查询词元时，全换快 81.73%。分母始终是相同工作负载的旧版。

### 反转　ResNet-50 GN，按执行顺序逐处换入 GroupNorm

![Liger #1112 历史代码，CUDA 图。横轴为已替换的调用数，纵轴为整模耗时变化。色带为 ±1%。橙色为确认变慢，绿色为确认变快。](merge/figures/en-prefix.svg)

只换第一处慢 2.85%，全换快 21.28%。前 11 处首次确认加速，到 12 处又回到 ±1% 内，从 15 处起才一直确认加速。同步即时执行下没有确认同样的反转。两批模型实验中，仅这一项改动确认单处与全换方向相反。

数据与方法　[transfer_settings](../experiments/merge/results/tables/transfer_settings.csv) · [model_settings](../experiments/merge/results/tables/model_settings.csv) · [gn_prefix_curves](../experiments/merge/results/tables/gn_prefix_curves.csv) · [gn_prefix_estimates](../experiments/merge/results/tables/gn_prefix_estimates.csv) · [model_reversals](../experiments/merge/results/tables/model_reversals.csv)

---

<a id="batches"></a>

## 查表的输入和次数都相同，为什么整模结论不同？

[Paddle #72225](https://github.com/PaddlePaddle/Paddle/pull/72225) 改动了按索引取行的方式。把父版和合并版分别接到 14 个有真实权重的分类器，替换所有相对位置偏置查表。用 FP16 和 FP32 各测批量 1 和 16，共 56 个设置。

**确认慢逾 1% 的 11 个设置都在批量 1。** 将同一张图片放到 16 张图片的首位，查表的内容、形状、索引、调用顺序与次数都不变。10 组的整模差异回到 ±1% 内，剩下一组未定。

![仅展示批量 1 确认变慢的 11 组。右侧为同一模型与精度下两种批量的整模增时。横线覆盖两次复测与两份旧版对照的区间。](merge/figures/gather-batches.svg)

**绝对增时与占比要一起看。** Swin S 半精度分别增加 82.9 和 87.0 µs，占比却从 3.08% 降到 0.91%。逐对比较绝对增时，9 组的差值区间跨零，另两组一高一低。

如果一条规则只看到查表本身、每个位置及调用次数，两种批量的判定就会相同。在上述 10 对里每对至少会错一次。把整模门槛提高到 2% 和 5%，这样的冲突只剩 4 对和 0 对。这里研究一项改动对部署条件的敏感性。

数据与方法　[BIAS_BATCH.md](../experiments/merge/BIAS_BATCH.md) · [bias_batch_pairs](../experiments/merge/results/tables/bias_batch_pairs.csv) · [bias_batch_contrasts](../experiments/merge/results/tables/bias_batch_contrasts.csv) · [bias_full_summary](../experiments/merge/results/tables/bias_full_summary.csv) · [bias_full_requests](../experiments/merge/results/tables/bias_full_requests.csv)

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

<a id="clock-matched"></a>

## 同一个计时器下，图回放与普通调用还会反转吗？

[bitsandbytes #1949](https://github.com/bitsandbytes-foundation/bitsandbytes/pull/1949) 更改 NF4 投影。用真实权重全换 154–196 个位置，重做 16 个设置。两种执行方式都测一次完整前向的同步墙钟时间，排除权重准备、图捕获和缓存填充。输入换成同一批新的 36 篇文档。

![每行是同一模型、同一批输入。圆点指普通调用，菱形指图回放。右列为合并版相对父版的耗时变化，正数表示变慢。](merge/figures/nf4-execution.svg)

**普通调用变快、图回放变慢的有 8 / 16 个设置。** 原有的八项反转中，8 项在同一墙钟下复现，8 项在同次调用的 CUDA 事件计时下也复现。新旧首选词有 10 / 3,168 次不同。若要求每次首选词一致，仍有 4 项确认反转。

数据与方法　[FORWARD_CLOCK.md](../experiments/merge/FORWARD_CLOCK.md) · [clock_effects](../experiments/merge/results/tables/clock_effects.csv) · [clock_matched](../experiments/merge/results/tables/clock_matched.csv) · [clock_validation](../experiments/merge/results/tables/clock_validation.csv)

---

<a id="budget"></a>

## 最多再测两个输入，该把预算花在哪？

先看主样本后续收集的 39 项放行改动。每项另备 16 个输入，其中 10 项改动有确认回归。按指定顺序测试，首次报警就停。**报警的那个输入必须经两轮确认，才算定位到该项回归。**

| 策略 | 补测 1 项 | 2 项 | 5 项 | 2 项时误拦 | 2 项时总秒数 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 均匀随机 | 1.38 | 2.59 | 5.42 | 0.12 | 6.8 |
| 最小优先 | 3.00 | 3.00 | 4.00 | 0.00 | 6.1 |
| 最大优先 | 1.00 | 1.00 | 4.00 | 0.00 | 11.9 |
| 两端交替 | 3.00 | 4.00 | 5.00 | 0.00 | 10.4 |
| 边界优先 | 1.00 | 2.00 | 5.00 | 0.00 | 5.6 |
| 路径优先 | 1.00 | 4.00 | 5.00 | 0.00 | 9.5 |

前三列为预计定位的改动数，满分 10。误拦是对本组 16 个输入未确认回归的改动报警。秒数是全部 39 项的首轮筛查开销。随机为无放回抽取的精确期望。边界指分块或整除边界，路径优先试另一语义分支。

### 计入准备时间，排序会改变

在 OneFlow 和 Paddle 中另做比较。22 项放行改动有 8 项回归。基于实际启动分组，在每项顶多补测两次时能定位 **6 项**，按大小两端交替能定位 **5 项**。若每个 PR 只给 100 ms 且计入图捕获，前者降至 **2 项**，后者仍有 **5 项**。不同项目和预算下没有一致的优胜者。

### 选到了出问题的部署，算子测试也可能不报警

在后组通过开发门槛又测过模型的 7 项改动里，4 项有整模回归。回放每项选两个部署的决策，按局部工作量两端交替，预计能覆盖 3.50 项。若还要求该部署的一次局部调用慢逾 20%，就只能定位 1.50 项。相同部署改测整模，按增时 1% 报警，能定位 3.50 项。优先选调用次数最多的部署，局部测试只定位 1.07 项。

这些比较用已记录的部署和计时回放决策。部署数相同，整模与局部测量的成本不同。路径、边界和调用位置值得覆盖，现有证据还不足以把某一种排序当作通用方法。

数据与方法　[FRONTIER.md](../experiments/merge/FRONTIER.md) · [frontier_decisions](../experiments/merge/results/tables/frontier_decisions.csv) · [FW_BUDGETS.md](../experiments/merge/FW_BUDGETS.md) · [framework_policies](../experiments/merge/results/tables/framework_policies.csv) · [fw_budget_limits](../experiments/merge/results/tables/fw_budget_limits.csv) · [DEPLOYMENT_BUDGET.md](../experiments/merge/DEPLOYMENT_BUDGET.md) · [deployment_budget_summary](../experiments/merge/results/tables/deployment_budget_summary.csv)

---

<a id="nearby-observed"></a>

## 真的在原表后追加两个测试，回放结果能复现吗？

对每个 PR、每种顺序分别启动进程，跑完作者的全部原例，紧接着跑两个补测。三轮共 **408 个进程**，每轮内固定原例输入和顺序。同一轮里，同一输入的父版和合并版计时次序在策略间一致。只用另一次实验的两轮复测作确认。

| 策略 | 后续回放 | 实测 | 限时实测 | Paddle 回放 | 实测 | 限时实测 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 均匀随机 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| 最小优先 | 0.00 | 0.00 | 0.00 | 2.00 | 2.00 | 2.00 |
| 最大优先 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| 两端交替 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| 加减一 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 边界优先 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| 新路径优先 | 0.00 | 0.00 | 0.00 | 2.00 | 2.00 | 2.00 |
| 参数最小值 | 0.00 | 0.00 | 0.00 | 2.00 | 2.00 | 2.00 |

表中是定位到回归的 PR 数。按三轮平均，每个 PR 权重相同。回放和实测采用相同的两个补测输入，首次报警就停。随机行也只用这三次实际抽到的输入，不宜据此给随机策略排名。

**限时实测**再要求报警时补测总耗时不超过本进程原例计时与校验的总和。原例本身的中位成本为 后续组 2.57 秒、Paddle 2.75 秒。成本含两种计时和数值检查。超时的完整输入仍计费。

本轮输入另取随机种子。因此回放与实测差别可来自输入值、运行次序、设备状态等，不能直接归因于次序。

数据与方法　[AUTHOR_ORDERS.md](../experiments/merge/AUTHOR_ORDERS.md) · [author_order_plan.csv](../experiments/merge/author_order_plan.csv) · [author_summary](../experiments/merge/results/tables/author_summary.csv) · [author_jobs](../experiments/merge/results/tables/author_jobs.csv)

---

<a id="decisions"></a>

## 测到了回归，汇总成绩仍可能放行

**反例一　最慢的输入也没能拉低平均分到门槛以下。** [ONNX Runtime #11053](https://github.com/microsoft/onnxruntime/pull/11053) 的 18 个公开尺寸在 A100 上都更快，另测的 16 个输入却有 4 个确认回归。把首轮最坏的一项加进原表，其耗时是旧版的 67.09 倍，19 项的几何平均加速仍达 **1.179 倍**。换用旧版和新版各行中位耗时之和的比值，降至 1.092 倍。

项目在后续的 [#11187](https://github.com/microsoft/onnxruntime/pull/11187) 报告了客户模型变慢。客户输入没有公开。我们在 T5 解码器打分图中换入同一改动，批量为 4，长度依次取 1,023、1,024、1,025，整图增时依次为 0.188%、1.613%、0.162%。

**反例二　一个已被平均分拦下的改动，再加一项就放行。** 对 [PyTorch #46170](https://github.com/pytorch/pytorch/pull/46170) 保留公开输入，加入第 12、13、16 项补测。第 13 项确认回归。再加第 2 项，不删除任何计时。

| 补测编号 | 首轮几何平均加速 | 确认轮同时界限 | 仅看平均值 |
| :--- | ---: | ---: | ---: |
| 12、13、16 | 1.0813× | 上界 1.0948× | 拦下 |
| 12、13、16、2 | 1.1379× | 下界 1.1012× | 放行 |

这是枚举子集后的存在性反例。在两个框架的 5 项公开与本机达标却回归的改动中，4 项的 65,535 种非空补测子集，无论按几何平均或总耗时计分，加入原表后都还达标。**选对输入和保留单项判定缺一不可。**

### 给维护者的合并检查

1. 记录目标工作负载、真实执行路径和准备开销。先补测改动涉及的边界两侧与不同分支。
2. 保留每个输入的新旧耗时与绝对差。复测同一报警输入，再决定是否针对这类输入保留旧实现。
3. 在目标模型比较原版、替换一处和按部署方案全换。根据实际服务可接受的幅度决定是否合并。

A100-SXM4-40GB，SM 1,215 MHz。驱动 580.105.08，PyTorch 2.8.0+cu126，Triton 3.4.0，NVCC 12.8.93。固定环境，仅测前向，未用硬件计数器。GH200 和 RTX 6000 Ada 留待复测。

数据与方法　[augment_panels](../experiments/merge/results/tables/augment_panels.csv) · [augment_sum_panels](../experiments/merge/results/tables/augment_sum_panels.csv) · [ADD_ONE.md](../experiments/merge/ADD_ONE.md) · [add_one_examples](../experiments/merge/results/tables/add_one_examples.csv) · [zoo_transport](../experiments/merge/results/tables/zoo_transport.csv) · [DEVICES.md](../experiments/merge/DEVICES.md)

