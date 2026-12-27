<a id="framework-start"></a>

# When GPU Kernel Optimizations Regress

An Empirical Study of Workload Sensitivity and Model-Level Impact

## 公开配置都加速，换个输入还会更快吗？

**来自 OneFlow 和 Paddle 的 40 项历史优化**　·　A100 单机复测

在可以逐行核对公开性能数字的改动中，有 6 项在作者报告和本机重放的每个配对配置上都达到 1.10 倍加速。每项再测 16 个事先留出的输入，**3 项在其中出现超过 20% 的确认回归**。单次和重复调用都能在这 3 项中找到反例。

### 合并前还需要知道什么

- **是否会漏。** 从 37 项数值与启动检查完整的改动出发，22 项在指定开发输入上达标，8 项在其他输入上确认回归。这组更宽的模拟筛查包含上面的公开配置子集。
- **测什么。** 若每项最多再测两次，基于实际启动的分组可以定位 6 个回归。若只给 100 ms 并计入图捕获，它只能定位 2 个。按大小交替能定位 5 个。
- **慢在哪里。** 切换执行参数并核对实际启动。另把宿主端提交与设备执行分开，检查相同 GPU 工作是否会因为测量接口出现不同结论。

两个新项目单独统计，保留不可比较的尝试。每个 PR 只计一次。采用历史实现的独立绑定、固定编译环境和可复核的前向输入。放行指本研究重放的规则，未推定项目原有 CI 或线上服务采用同一判据。

数据与方法　[FRAMEWORKS.md](../experiments/merge/FRAMEWORKS.md) · [FRAMEWORK_EXEC.md](../experiments/merge/FRAMEWORK_EXEC.md) · [framework_summary](../experiments/merge/results/tables/framework_summary.csv) · [fw_published_panels](../experiments/merge/results/tables/fw_published_panels.csv) · [fw_budget_limits](../experiments/merge/results/tables/fw_budget_limits.csv)

---

<a id="toc"></a>

## 目录与证据索引　1 / 3

**研究设计**　[01 公开配置都加速，换个输入还会更快吗？](#framework-start)

**跨工作负载的回归**　[05 两个新项目中，22 项放行，8 项确认回归](#fw-extended) · [06 公开输入逐个都快，另外 16 个还安全吗？](#fw-paired) · [07 11 个公开配对 PR，从开发者原表到本机重测](#fw-numbers) · [08 多测两个输入，能找到几个回归？](#fw-budget) · [09 从 47,729 条主线提交到 40 个改动](#fw-coverage) · [10 PR 分支和主线落地是同一份实现吗？](#fw-lineage) · [11 OneFlow 与 Paddle 较早的 20 项](#fw-earlier) · [12 Paddle 另 20 项](#fw-later) · [13 没有把五个失败配置计为性能回归](#fw-checks) · [14 相同的 352 个输入，换计时方式还会回归吗？](#fw-burst) · [15 公开输入全部达标的 6 项，回归始终在同 3 项](#fw-burst-pairs)

**预算与检出能力**　[16 预算按次数还是按秒，影响选点结论](#fw-seconds) · [17 八个反例能支持多强的测试建议？](#fw-probability) · [18 测试一个真实形状，选最常见还是最小？](#bias-budget) · [19 局部报警能筛出多少整模回归？](#bias-alerts) · [20 只测旧版整模耗时，能改善局部预估吗？](#gather-predict) · [21 每个形状只取第一次出现，会漏掉什么？](#vtrace-transfer) · [22 原先放行的 7 项，同样配额能定位多少风险？](#vtrace-gate) · [23 完整 17 项，同样配额能定位多少风险？](#vtrace-all) · [24 每个形状只测一个位置，首处和次处差多少？](#swin-choice) · [25 每类启动至少测一次，保证发现回归吗？](#launch-cover) · [26 组内代表恰好没报警，也可能报警却无法复现](#launch-choice) · [27 把相同的覆盖要求用在真实激活上](#launch-actual)

---

<a id="toc-2"></a>

## 目录与证据索引　2 / 3

**机制与干预**　[28 只换一个参数，快慢会对调吗？](#fw-arguments) · [29 选择快速路径会暴露新的边界](#fw-branches) · [30 一次普通调用包含多少宿主端开销？](#fw-submission) · [31 同一组 GPU 启动，测法足以改变方向](#fw-lookup) · [32 只加线程块，能让同一份设备代码恢复吗？](#geo-result) · [33 处理慢点，还要复测原来最快的点](#geo-cost) · [34 取完全相同的行，三条路径得出相反判断](#geo-matched) · [35 重复索引能改变用时，能否单独改变结论？](#geo-frequency) · [36 三项改动，强制走另一条路有多大作用？](#branch-overview) · [37 减少并排列数，还是增加参与归约的线程？](#branch-soft) · [38 相同的 524,288 个值，换一种归约方式](#branch-volume) · [39 LayerNorm 的外层分派和内层兼容判断](#branch-layer) · [40 多一列，TopK 何时真的因切换路径而翻转？](#branch-threshold) · [41 固定每一个输入值，只改要取的个数](#branch-k) · [42 固定形状和仿射参数，换成实际激活](#vtrace-controls) · [43 未见反转时，能给影响大小划出界限吗？](#vtrace-values) · [44 为什么同形状的首次调用会漏掉回归？](#swin-roles) · [45 换三张图片重测，原生得分还能触发回归吗？](#swin-repeat) · [46 掩码位置不变，只把扣分从 64 改为 100](#swin-penalty) · [47 哪一版对扣分更敏感？](#swin-control) · [48 同一位置连续改扣分，时间从哪里开始变？](#swin-sweep) · [49 只改最终除法的分子，先检查改到了哪里](#swin-numerator) · [50 分母不变，在两张固定的图中分别注入同一小数](#swin-division) · [51 耗时在分子变成次正规数之前就已经上升](#swin-exp) · [52 机器码中确实有一条可以绕过调用的路径](#swin-static) · [53 没有写回的 112 列，也会改变耗时吗？](#swin-columns) · [54 全零输入下，额外时间出现在不写回的一侧](#swin-unwritten) · [55 直接把边界检查提前，能复现人工干预的效果吗？](#swin-guard) · [56 改动作用在什么宽度的真实调用上？](#swin-edit-sites) · [57 只重排永远选不上的元素，TopK 耗时如何变？](#tails-fixed) · [58 六项优化中，哪些会被落选元素的排列影响？](#tails-all) · [59 固定答案和执行路径，仍能看到快慢反转吗？](#tails-reversal) · [60 父版和合并版对顺序同样敏感吗？](#tails-control)

---

<a id="toc-3"></a>

## 目录与证据索引　3 / 3

**机制与干预（续）**　[61 落选元素的次序会影响哪些 k 的判断？](#tails-grid) · [62 同一行数据，声明为向量还是矩阵会影响结论吗？](#topk-rank) · [63 保留公开输入的长度，只改取出元素的个数](#topk-rank-k) · [64 反转消失后，两种顺序可能都变慢](#topk-choices) · [65 另取三组数值，五个反转复现了几个？](#topk-replay) · [66 为什么候选容量的代价会随着 k 改变？](#topk-refill)

**模型中的净效果**　[67 真实分类器会用到这些窄行吗？](#bias-local) · [68 同一种表查找，在网络里重复多少次？](#bias-sites) · [69 把 244 个位置换掉，分类器前向会变慢吗？](#bias-complete) · [70 同一项 Gather 改动在每个模型上的结果](#bias-map) · [71 单测决定哪些位置回退，能否挽回整图损失？](#bias-choice) · [72 把孤立计时相加，能预测整图增幅吗？](#bias-forecast) · [73 查表输入完全相同，整模判定却随批量改变](#gather-batches) · [74 避免了整模回归，有多少位置仍在使用改动？](#gather-repair) · [75 替换下一词过滤器，影响能传到解码器吗？](#warper) · [76 同一项 #40941，从预填转到逐词解码](#warper-path) · [77 局部变慢的那些输入，整图是快是慢？](#warper-conditional) · [78 过滤器只取第 k 名的分数，需要完整排序吗？](#warper-set) · [79 改变整图告警门槛，结论稳定吗？](#warper-threshold) · [80 只改变 k，同一模型的前向性能就会反转](#warper-k) · [81 三个改动中，哪些在同一个模型和路径上反转？](#warper-family) · [82 把分类器运行时的中间张量交给历史实现](#vtrace) · [83 同一 PR 在合成清单和模型输入上都回归吗？](#vtrace-pr) · [84 同一套预训练权重换掉所有 Softmax，会慢多少？](#swin-network) · [85 两组调用单独替换都在界内，全换却会越界](#swin-scope) · [86 能不能把耗时差解释为同样输出下的额外代价？](#swin-output) · [87 选位置时区分掩码，整模预估会更准吗？](#swin-predict) · [88 同样的次数能否靠位置复现掩码分组的结果？](#swin-budget) · [89 从单点干预回到整模，三种改法都能保持输出吗？](#swin-real-edit) · [90 改后比合并版快，是否也比最初的父版快？](#swin-edit-model) · [91 在 384 像素输入上，哪种改法能消除原来的回归？](#swin-compare)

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

<a id="fw-numbers"></a>

## 11 个公开配对 PR，从开发者原表到本机重测

逐行用作者表中的旧版耗时除以新版耗时。正文 32 行，截图 58 行。表中为加速几何均值和最小值。本机列取第 0 轮。组过要求原表和本机均值都至少 1.10×，且无单项慢逾 20%。全过则要求两者逐项至少 1.10×。两项都要求全部留出输入有效。

| PR | 行 | 原均 | 原低 | 本均 | 本低 | 组过 | 全过 | 慢点 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [#30217](https://github.com/PaddlePaddle/Paddle/pull/30217) | 12 | 4.52 | 1.12 | 1.01 | 1.00 | 否 | 否 | 0 |
| [#32396](https://github.com/PaddlePaddle/Paddle/pull/32396) | 2 | 9.84 | 5.13 | 7.18 | 3.03 | 是 | 是 | 0 |
| [#38602](https://github.com/PaddlePaddle/Paddle/pull/38602) | 4 | 2.31 | 2.16 | 2.55 | 1.27 | 是 | 是 | 1 |
| [#38992](https://github.com/PaddlePaddle/Paddle/pull/38992) | 10 | 2.87 | 0.94 | 1.46 | 0.76 | 否 | 否 | 0 |
| [#40941](https://github.com/PaddlePaddle/Paddle/pull/40941) | 3 | 23.10 | 22.03 | 26.04 | 24.85 | 是 | 是 | 2 |
| [#45312](https://github.com/PaddlePaddle/Paddle/pull/45312) | 8 | 3.40 | 2.82 | 1.58 | 1.01 | 是 | 否 | 2 |
| [#46535](https://github.com/PaddlePaddle/Paddle/pull/46535) | 4 | 3.41 | 2.41 | 2.83 | 1.99 | 否 | 否 | — |
| [#51131](https://github.com/PaddlePaddle/Paddle/pull/51131) | 4 | 1.71 | 1.34 | 1.69 | 1.41 | 是 | 是 | 0 |
| [#72225](https://github.com/PaddlePaddle/Paddle/pull/72225) | 9 | 1.64 | 1.06 | 1.54 | 1.03 | 是 | 否 | 8 |
| [#77098](https://github.com/PaddlePaddle/Paddle/pull/77098) | 24 | 3.70 | 2.73 | 2.89 | 1.70 | 是 | 是 | 0 |
| [#78409](https://github.com/PaddlePaddle/Paddle/pull/78409) | 10 | 2.46 | 1.31 | 3.27 | 1.55 | 是 | 是 | 3 |

| 条件 | PR | 公开行 | 有回归 | 严检回归 | 留出行 | 慢点 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 数值完整 | 10 | 86 | 5 | 5 | 160 | 16 |
| 几何均值 | 9 | 74 | 5 | 5 | 144 | 16 |
| 再限单点增时 | 8 | 64 | 5 | 5 | 128 | 16 |
| 逐项 1.10× | 6 | 47 | 3 | 3 | 96 | 6 |
| 逐项三轮 | 6 | 47 | 3 | 3 | 96 | 6 |
| 逐项严检 | 6 | 47 | 3 | 3 | 96 | 6 |

对于 #46535，能重测公开行，两个留出输入不满足向量对齐要求，因此不作迁移判定。逐项三轮再要求两次独立测量全部达到门槛。逐项严检要求两份旧版分母的同时上界也能确认加速。严检回归另含增时下界 2 µs 和 A/A 稳定约束。原表缺乏逐点重复样本，只按展示值判断。

数据与方法　[FW_EVIDENCE.md](../experiments/merge/FW_EVIDENCE.md) · [framework_images.csv](../experiments/merge/framework_images.csv) · [framework_records.csv](../experiments/merge/framework_records.csv) · [fw_published_rows](../experiments/merge/results/tables/fw_published_rows.csv) · [fw_published_gates](../experiments/merge/results/tables/fw_published_gates.csv)

---

<a id="fw-budget"></a>

## 多测两个输入，能找到几个回归？

每项放行改动有 16 个留出输入。下表为在预算内至少有一处同时满足首轮报警与独立确认的 PR 数。分母是 8。配对列只看有前后数字与精度的子集，按单开发输入放行后有 4 个回归，预算为 2。随机无放回使用精确期望。

| 选择顺序 | 1 | 2 | 3 | 5 | 8 | 16 | 配对 2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 随机 | 1.50 | 2.67 | 3.61 | 5.04 | 6.50 | 8.00 | 1.48 |
| 从小到大 | 4 | 5 | 5 | 5 | 5 | 8 | 2 |
| 从大到小 | 1 | 1 | 1 | 2 | 3 | 8 | 1 |
| 两端交替 | 4 | 5 | 6 | 6 | 7 | 8 | 3 |
| 幂次边界 | 3 | 4 | 5 | 6 | 7 | 8 | 2 |
| 分支代理 | 3 | 4 | 5 | 6 | 7 | 8 | 3 |
| 实际启动 | 4 | 6 | 6 | 6 | 7 | 8 | 3 |

### 每项最多两个，遇首次报警停止

| 顺序 | 命中 | 定位 | 未证实 | 误报 | 调用数 | 耗时 s | 额外 s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 随机 | 2.88 | 2.65 | 0.35 | 0.12 | 42.31 | 2.66 | 0.00 |
| 从小到大 | 5 | 5 | 0 | 0 | 40 | 1.42 | 0.00 |
| 从大到小 | 1 | 1 | 0 | 0 | 43 | 5.76 | 0.00 |
| 两端交替 | 5 | 5 | 0 | 0 | 40 | 3.93 | 0.00 |
| 幂次边界 | 4 | 3 | 1 | 0 | 40 | 2.45 | 0.00 |
| 分支代理 | 4 | 4 | 0 | 0 | 41 | 3.94 | 0.00 |
| 实际启动 | 6 | 6 | 0 | 0 | 40 | 6.79 | 2.90 |

命中指有回归的 PR 出现报警，定位还要求首个报警点本身获复测确认。未证实计所有首个报警点中未确认的，误报只计没有确认回归的 PR。调用数按被测输入计，每个输入含多次计时。耗时为 22 项合计的进程内准备、核对与首轮计时，未计编译、加载和确认。

按输出量排序。分支代理用预先登记的路径条件，实际启动用两版捕获图中的核函数、线程块、共享内存等签名，忽略网格尺寸。要先跑完 16 项的准备和检查，额外列给出相对只准备所选输入的成本。**仅凭这里的 8 个反例无法确立通用最优策略。**

数据与方法　[FRAMEWORK_EXEC.md](../experiments/merge/FRAMEWORK_EXEC.md) · [framework_grid.csv](../experiments/merge/framework_grid.csv) · [framework_strategy](../experiments/merge/results/tables/framework_strategy.csv) · [framework_policies](../experiments/merge/results/tables/framework_policies.csv) · [policies.py](../experiments/merge/policies.py)

---

<a id="fw-coverage"></a>

## 从 47,729 条主线提交到 40 个改动

按 2019 年起的主线标题同时检索优化词和目标算子，保留每项排除理由。人工核对 50 个 PR 的合并记录，其中 10 个排除。用落地提交与它在主线上的父提交配对。排除项包括无既有实现、仅错误处理、无目标 CUDA 改动、仅反向或其他平台。候选来自有选择的两个项目，标题筛选会遗漏未点明算子的优化。

| 算子 | 尝试 | 可比 | 放行 | 回归 | 严检 | 含慢点 | 有反转 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LayerNorm | 9 | 9 | 2 | 1 | 1 | 4 | 3 |
| 融合 LayerNorm | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| RMSNorm | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| GroupNorm | 2 | 2 | 1 | 0 | 0 | 0 | 0 |
| PReLU | 3 | 3 | 3 | 1 | 0 | 1 | 1 |
| Gather | 3 | 3 | 2 | 1 | 1 | 1 | 0 |
| GatherND | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| 分段求和 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| TopK | 6 | 6 | 4 | 2 | 2 | 4 | 3 |
| Softmax | 8 | 7 | 5 | 2 | 1 | 2 | 2 |
| LogSoftmax | 4 | 4 | 3 | 0 | 0 | 0 | 0 |

末两列看所有可比改动，含未放行的。含慢点指留出集中至少一个确认回归，有反转指留出中同时有确认回归和确认加速。分别有 13 项和 10 项。每个 PR 只取一个目标操作。跨项目共享思路，项目内也有连续修改。8 项放行后回归涉及 6 类操作和 6 个项目内作者标识，标识按 Git 字段匿名区分。

Paddle #76890 随后被回退，#77337 重新启用部分实现。删去前者，余下 39 次尝试、36 项可比，放行与回归集合均不变。#43118 合并版停用一个宽度 1,024 的路径。保留其实际开关，开发输入未过门槛。

数据与方法　[FRAMEWORKS.md](../experiments/merge/FRAMEWORKS.md) · [framework_frame.csv](../experiments/merge/framework_frame.csv) · [framework_records.csv](../experiments/merge/framework_records.csv) · [framework_summary](../experiments/merge/results/tables/framework_summary.csv)

---

<a id="fw-lineage"></a>

## PR 分支和主线落地是同一份实现吗？

全部计时都比较落地提交与它的直接父提交。GitHub 所列基线与该父提交在 OneFlow 的 12 项中全部一致，在 Paddle 的 28 项中全部不同。**提交号不同，还要看真正构建的代码。**

在 PR 分支末端与其相对主线父提交的共同祖先分别重建新旧绑定，核对提取时读取的每个文件。再把 GitHub 所列基线当旧版复查，排除集合相同。下表后三列均为确认回归数除以通过该列门槛的改动数。最后两列限有配对性能数字的子集。

| 保留条件 | 尝试 | 可比 | 开发输入 | 公开配对 | 公开逐项 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 主线落地 | 40 | 37 | 8 / 22 | 5 / 8 | 3 / 6 |
| 编译单元相同 | 38 | 35 | 8 / 20 | 5 / 7 | 3 / 5 |
| 相关文件全同 | 35 | 32 | 8 / 18 | 5 / 6 | 3 / 4 |

五项有文件变化。只有两项影响生成的编译单元。固定工具链重新编译，先核对主线重建与实测库的宿主和设备代码段。#38992 新版因条件编译等差异导致源码不同，65 个 GPU 代码段仍全部相同。#32396 的写入边界在主线两版都多了批次判断，旧版 28 段、新版 13 段中各有 11 段不同。

**最严格的排除保留原来的每个回归。** 分母随之变小，三行样本重叠。无法由此确定作者测速时的具体提交，#32396 的后续结果也只针对落地版本。这里没有重新测量 PR 分支的运行时间。

数据与方法　[FW_LINEAGE.md](../experiments/merge/FW_LINEAGE.md) · [fw_lineage_changes](../experiments/merge/results/tables/fw_lineage_changes.csv) · [fw_lineage_compiled](../experiments/merge/results/tables/fw_lineage_compiled.csv) · [fw_lineage_panels](../experiments/merge/results/tables/fw_lineage_panels.csv)

---

<a id="fw-earlier"></a>

## OneFlow 与 Paddle 较早的 20 项

数为匹配的公开配置数，0 表示用代理开发输入。开发列为指定输入的首轮加速倍数，需达到 1.10 才放行。慢点是 16 个留出输入中复测确认的个数。最慢列为新版耗时与旧版之比。未放行时仍列出可用的留出结果。

| 项目 | PR | 算子 | 依据 | 数 | 开发 | 放行 | 慢点 | 最慢 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| OneFlow | [#3853](https://github.com/Oneflow-Inc/oneflow/pull/3853) | Softmax | 代理 | 0 | 1.08 | 否 | 0 | 1.19 |
| OneFlow | [#3987](https://github.com/Oneflow-Inc/oneflow/pull/3987) | PReLU | 代理 | 0 | 3.11 | 是 | 0 | 0.80 |
| OneFlow | [#4058](https://github.com/Oneflow-Inc/oneflow/pull/4058) | Softmax | 变体 | 9 | 3.21 | 是 | 0 | 1.15 |
| OneFlow | [#4977](https://github.com/Oneflow-Inc/oneflow/pull/4977) | Softmax | 代理 | 0 | 2.25 | 是 | 0 | 1.00 |
| OneFlow | [#6842](https://github.com/Oneflow-Inc/oneflow/pull/6842) | LayerNorm | 代理 | 0 | 1.09 | 否 | 2 | 1.42 |
| OneFlow | [#6869](https://github.com/Oneflow-Inc/oneflow/pull/6869) | PReLU | 代理 | 0 | 1.36 | 是 | 3 | 1.38 |
| OneFlow | [#7351](https://github.com/Oneflow-Inc/oneflow/pull/7351) | Gather | 代理 | 0 | 1.86 | 是 | 0 | 1.12 |
| OneFlow | [#7381](https://github.com/Oneflow-Inc/oneflow/pull/7381) | 分段求和 | 代理 | 0 | 1.00 | 否 | 0 | 1.03 |
| OneFlow | [#9195](https://github.com/Oneflow-Inc/oneflow/pull/9195) | LayerNorm | 尺寸 | 12 | 0.75 | 否 | 4 | 1.91 |
| OneFlow | [#9373](https://github.com/Oneflow-Inc/oneflow/pull/9373) | GroupNorm | 代理 | 0 | 0.88 | 否 | 0 | 1.01 |
| OneFlow | [#9518](https://github.com/Oneflow-Inc/oneflow/pull/9518) | LayerNorm | 代理 | 0 | 1.00 | 否 | 0 | 1.17 |
| OneFlow | [#10009](https://github.com/Oneflow-Inc/oneflow/pull/10009) | TopK | 代理 | 0 | 11.63 | 是 | 0 | 1.00 |
| Paddle | [#21087](https://github.com/PaddlePaddle/Paddle/pull/21087) | TopK | 代理 | 0 | 0.48 | 否 | 8 | 1.84 |
| Paddle | [#28458](https://github.com/PaddlePaddle/Paddle/pull/28458) | Gather | 代理 | 0 | 0.90 | 否 | 0 | 1.16 |
| Paddle | [#29404](https://github.com/PaddlePaddle/Paddle/pull/29404) | Softmax | 代理 | 0 | 1.11 | 是 | 0 | 1.00 |
| Paddle | [#30217](https://github.com/PaddlePaddle/Paddle/pull/30217) | Softmax | 配对 | 12 | 1.00 | 否 | 0 | 1.00 |
| Paddle | [#30403](https://github.com/PaddlePaddle/Paddle/pull/30403) | TopK | 代理 | 0 | 145.03 | 是 | 0 | 1.00 |
| Paddle | [#31630](https://github.com/PaddlePaddle/Paddle/pull/31630) | LogSoftmax | 代理 | 0 | 57.56 | 是 | 0 | 1.00 |
| Paddle | [#31821](https://github.com/PaddlePaddle/Paddle/pull/31821) | Softmax | 代理 | 0 | 1.21 | 是 | 2 | 1.29 |
| Paddle | [#32396](https://github.com/PaddlePaddle/Paddle/pull/32396) | LogSoftmax | 配对 | 2 | 3.03 | 是 | 0 | 1.18 |

配对、尺寸、开关、变体四类证据共 18 个 PR。变体是对另一实现的比较，尺寸未充分报告精度，开关涉及默认与指定选项的差别。计时使用 CUDA 图。缺失表示有数值或路径问题，详见失败记录。按 PR 编号排列，编号仅在项目内可比。

数据与方法　[FRAMEWORKS.md](../experiments/merge/FRAMEWORKS.md) · [framework_frame.csv](../experiments/merge/framework_frame.csv) · [framework_sources.csv](../experiments/merge/framework_sources.csv) · [framework_grid.csv](../experiments/merge/framework_grid.csv) · [framework_changes](../experiments/merge/results/tables/framework_changes.csv)

---

<a id="fw-later"></a>

## Paddle 另 20 项

数为匹配的公开配置数，0 表示用代理开发输入。开发列为指定输入的首轮加速倍数，需达到 1.10 才放行。慢点是 16 个留出输入中复测确认的个数。最慢列为新版耗时与旧版之比。未放行时仍列出可用的留出结果。

| 项目 | PR | 算子 | 依据 | 数 | 开发 | 放行 | 慢点 | 最慢 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paddle | [#38602](https://github.com/PaddlePaddle/Paddle/pull/38602) | Softmax | 配对 | 4 | 2.22 | 是 | 1 | 1.96 |
| Paddle | [#38992](https://github.com/PaddlePaddle/Paddle/pull/38992) | LogSoftmax | 配对 | 10 | 2.12 | 是 | 0 | 1.17 |
| Paddle | [#39167](https://github.com/PaddlePaddle/Paddle/pull/39167) | LayerNorm | 尺寸 | 10 | 4.56 | 是 | 0 | 1.00 |
| Paddle | [#39596](https://github.com/PaddlePaddle/Paddle/pull/39596) | GroupNorm | 尺寸 | 20 | 1.86 | 是 | 0 | 1.07 |
| Paddle | [#40612](https://github.com/PaddlePaddle/Paddle/pull/40612) | LogSoftmax | 代理 | 0 | 1.00 | 否 | 0 | 1.00 |
| Paddle | [#40941](https://github.com/PaddlePaddle/Paddle/pull/40941) | TopK | 配对 | 3 | 26.48 | 是 | 2 | 1.92 |
| Paddle | [#43118](https://github.com/PaddlePaddle/Paddle/pull/43118) | LayerNorm | 代理 | 0 | 1.00 | 否 | 4 | 2.71 |
| Paddle | [#43226](https://github.com/PaddlePaddle/Paddle/pull/43226) | 融合 LayerNorm | 代理 | 0 | 1.24 | 否 | — | — |
| Paddle | [#45312](https://github.com/PaddlePaddle/Paddle/pull/45312) | TopK | 配对 | 8 | 1.01 | 否 | 2 | 1.38 |
| Paddle | [#46535](https://github.com/PaddlePaddle/Paddle/pull/46535) | Softmax | 配对 | 4 | 1.99 | 否 | — | — |
| Paddle | [#50362](https://github.com/PaddlePaddle/Paddle/pull/50362) | LayerNorm | 开关 | 8 | 1.00 | 否 | 0 | 1.00 |
| Paddle | [#51131](https://github.com/PaddlePaddle/Paddle/pull/51131) | PReLU | 配对 | 4 | 1.41 | 是 | 0 | 1.00 |
| Paddle | [#65711](https://github.com/PaddlePaddle/Paddle/pull/65711) | 融合 LayerNorm | 代理 | 0 | 0.96 | 否 | — | — |
| Paddle | [#72225](https://github.com/PaddlePaddle/Paddle/pull/72225) | Gather | 配对 | 9 | 3.14 | 是 | 8 | 1.56 |
| Paddle | [#72623](https://github.com/PaddlePaddle/Paddle/pull/72623) | GatherND | 尺寸 | 4 | 4.76 | 是 | 3 | 1.44 |
| Paddle | [#76890](https://github.com/PaddlePaddle/Paddle/pull/76890) | LayerNorm | 代理 | 0 | 1.00 | 否 | 0 | 1.11 |
| Paddle | [#77098](https://github.com/PaddlePaddle/Paddle/pull/77098) | RMSNorm | 配对 | 24 | 3.43 | 是 | 0 | 1.08 |
| Paddle | [#77337](https://github.com/PaddlePaddle/Paddle/pull/77337) | LayerNorm | 代理 | 0 | 0.96 | 否 | 0 | 1.11 |
| Paddle | [#78321](https://github.com/PaddlePaddle/Paddle/pull/78321) | LayerNorm | 开关 | 27 | 1.87 | 是 | 2 | 1.68 |
| Paddle | [#78409](https://github.com/PaddlePaddle/Paddle/pull/78409) | TopK | 配对 | 10 | 1.75 | 是 | 3 | 1.54 |

配对、尺寸、开关、变体四类证据共 18 个 PR。变体是对另一实现的比较，尺寸未充分报告精度，开关涉及默认与指定选项的差别。计时使用 CUDA 图。缺失表示有数值或路径问题，详见失败记录。按 PR 编号排列，编号仅在项目内可比。

数据与方法　[FRAMEWORKS.md](../experiments/merge/FRAMEWORKS.md) · [framework_frame.csv](../experiments/merge/framework_frame.csv) · [framework_sources.csv](../experiments/merge/framework_sources.csv) · [framework_grid.csv](../experiments/merge/framework_grid.csv) · [framework_changes](../experiments/merge/results/tables/framework_changes.csv)

---

<a id="fw-checks"></a>

## 没有把五个失败配置计为性能回归

900 个预定配置中，895 个通过三轮数值检查。每个配置在独立参考下检查输出、输入是否被改写及分配区两端。普通浮点输出参考使用双精度计算再舍入。TopK 使用已知秩的无重复输入。失败影响整个 PR 的放行资格。

| PR | 编号 | 操作 | 精度 | 行 | 宽 | 处置 |
| ---: | ---: | :--- | :--- | ---: | ---: | :--- |
| 43226 | 2 | 融合 LayerNorm | F16 | 32 | 2048 | 双版本输出偏差 |
| 43226 | 8 | 融合 LayerNorm | F16 | 2048 | 2048 | 双版本输出偏差 |
| 46535 | 9 | Softmax | F16 | 32 | 100001 | 新路径对齐限制 |
| 46535 | 13 | Softmax | F32 | 4 | 100001 | 新路径对齐限制 |
| 65711 | 16 | 融合 LayerNorm | F32 | 256 | 32768 | 双版本启动失败 |

Paddle #46535 按行访问的向量要求 16 字节对齐。32 行半精度曾在预检触发错误。另一例按相同地址约束拒绝，没有运行可能出错的新路径。#43226 的均值、方差与主输出均有误。#65711 对应 131,072 字节动态共享存储，原路径未另行申请许可，启动返回错误 1。

| 限制 | 可比 | 放行 | 回归 | 加 2 µs | 双分母 | 校正 | 合并严检 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原协议 | 37 | 22 | 8 | 8 | 8 | 7 | 6 |
| 只接受普通方差 | 34 | 21 | 7 | 7 | 7 | 6 | 5 |
| 另验概率质量与 L2 | 37 | 22 | 8 | 8 | 8 | 7 | 6 |
| 两份旧版逐项相同 | 36 | 21 | 8 | 8 | 8 | 7 | 6 |
| 去除回退项 | 36 | 22 | 8 | 8 | 8 | 7 | 6 |

26 个有效输入的至少一侧用逆标准差作辅助输出，另按普通方差复核。两份旧版不完全相等的 32 个输入均来自 #39596，仍在容差内。Softmax 额外要求行和偏差与相对 L2 各不超过 0.002。

校正覆盖 900 个输入、两种计时、两个旧版分母、两轮确认和三个单侧方向，共 21,600 项。31 个块中取第 3 小值作同时下界。合并严检要求双分母的相对和绝对下界均过线，且旧版重复中位漂移在 1.05 倍内或小于 2 µs。推断条件为给定进程中的独立块。

数据与方法　[FRAMEWORK_CHECKS.md](../experiments/merge/FRAMEWORK_CHECKS.md) · [framework_check.py](../experiments/merge/framework_check.py) · [framework_inputs](../experiments/merge/results/tables/framework_inputs.csv) · [framework_summary](../experiments/merge/results/tables/framework_summary.csv)

---

<a id="fw-burst"></a>

## 相同的 352 个输入，换计时方式还会回归吗？

原测用 256 MiB 写入后的一次图重放。另开三组进程，在相同地址上随机交错测三种条件。单次复跑重复原测安排。紧邻调用先执行同一张图再测一次。八连测先执行一次含八次调用的图，再测同图并除以八。所有条件沿用相同的重测门槛。

### 固定原来放行的 22 项

| 方式 | 回归 PR | 回归点 | 原点仍亏 | 原 PR 交集 | 加 2 μs | 严判 PR | 收益点 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原测 | 8 | 24 | 24 | 8 | 24 | 6 | 139 |
| 单次复跑 | 7 | 23 | 22 | 7 | 23 | 7 | 140 |
| 紧邻调用 | 7 | 21 | 18 | 7 | 21 | 4 | 141 |
| 八连测 | 10 | 31 | 24 | 8 | 17 | 5 | 152 |

原点仍亏只计原来的 24 个回归输入，原 PR 交集只计至少保留一个原点的改动。加 2 μs 是另要求两次确认的配对增量下界均超过 2 μs 的点数。严判 PR 还要两套旧版分母、同时界和 A/A 稳定。**八连测保留全部 24 个回归点，按绝对增量复核时只有 17 个点过线。** 后者分母是八连测发现的全部 31 个点。

### 每种方式各自做开发测试

| 方式 | 放行 | 回归 PR | 同时界 PR | 留出点 | 回归点 | A/A 回归 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原测 | 22 | 8 | 7 | 352 | 24 | 0 |
| 单次复跑 | 23 | 7 | 7 | 368 | 23 | 0 |
| 紧邻调用 | 23 | 7 | 6 | 368 | 21 | 0 |
| 八连测 | 24 | 10 | 9 | 384 | 32 | 0 |

从 37 项完整改动重新放行后，分母随测试方式改变。八连测的每次均值同时受重复访问和提交方式影响。这里未测缓存命中率，写入暂存区也不保证清空所有层级的缓存。

数据与方法　[BURST.md](../experiments/merge/BURST.md) · [burst_summary](../experiments/merge/results/tables/burst_summary.csv) · [burst_matched](../experiments/merge/results/tables/burst_matched.csv) · [burst_transport](../experiments/merge/results/tables/burst_transport.csv) · [framework_summary](../experiments/merge/results/tables/framework_summary.csv)

---

<a id="fw-burst-pairs"></a>

## 公开输入全部达标的 6 项，回归始终在同 3 项

从 10 个可复测且有作者前后数字的改动出发，各自用首轮本地测量检查每个公开配置均达到 1.10 倍。四种条件选出了完全相同的 6 项，共 47 个公开输入。每次按 96 个补充输入复核，都在 #38602、#40941、#78409 找到至少一处确认回归。

| 方式 | 全部放行 | 回归 PR | 回归点 | 加 2 μs 的 PR | 严判 PR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 原测 | 6 | 3 | 6 | 3 | 3 |
| 单次复跑 | 6 | 3 | 6 | 3 | 3 |
| 紧邻调用 | 6 | 3 | 7 | 3 | 2 |
| 八连测 | 6 | 3 | 7 | 3 | 2 |

### 对照同一组输入的新旧耗时比

| PR / 编号 | 原测 | 单次复跑 | 紧邻调用 | 八连测 |
| :--- | ---: | ---: | ---: | ---: |
| #31821 / 1 | 1.286 * | 1.250 | 1.286 | 1.700 * |
| #31821 / 3 | 1.250 * | 1.125 | 1.286 * | 1.696 * |
| #6869 / 9 | 1.286 * | 1.250 * | 1.143 | 1.571 * |
| #6869 / 10 | 1.375 * | 1.375 * | 1.286 | 1.545 * |
| #7351 / 9 | 1.115 | 1.115 | 1.136 | 1.201 * |
| #38992 / 2 | 1.125 | 1.125 | 1.143 | 1.292 * |
| #78409 / 10 | 0.986 | 0.964 | 1.347 * | 1.364 * |
| #78409 / 11 | 0.475 | 0.471 | 0.656 | 0.648 |
| #38602 / 16 | 1.965 * | 1.976 * | 1.444 * | 1.476 * |
| #40941 / 4 | 1.280 * | 1.307 * | 1.574 * | 1.608 * |
| #40941 / 13 | 1.925 * | 2.000 * | 3.548 * | 3.846 * |

星号代表两次确认均超过 1.20 的判据。表中比值是三个进程的中位数，不能仅凭这一列判定。前六行来自更大的单点放行面板，用于展示对调用方式敏感的输入。

**#78409 的相邻输入** 在同一行取前 16 项。长度 19,999 时重复调用才显现回归，20,000 时进入另一条路径。#38602 与 #40941 列出的损失对调用方式相对稳定。

数据与方法　[BURST.md](../experiments/merge/BURST.md) · [framework_grid.csv](../experiments/merge/framework_grid.csv) · [burst_inputs](../experiments/merge/results/tables/burst_inputs.csv) · [burst_public](../experiments/merge/results/tables/burst_public.csv) · [burst_summary](../experiments/merge/results/tables/burst_summary.csv) · [framework_public](../experiments/merge/results/tables/framework_public.csv) · [framework_inputs](../experiments/merge/results/tables/framework_inputs.csv)

---

<a id="fw-seconds"></a>

## 预算按次数还是按秒，影响选点结论

锁定两个新项目原先放行的 22 项，8 项在其他输入发生回归。计首个报警点通过独立确认的 PR 数。两次测试与三种时间上限用同一指标。时间来自首轮日志回放，按 PR 单独分配。随机无放回列出精确期望。

![每行满格为 8 项。按实际启动分组要预先捕获 16 个输入的图，其他策略只准备实际选择的输入。](merge/figures/framework-cost.svg)

### 每个 PR 限 100 ms 时的代价

| 选择顺序 | 就绪 | 启动数 | 超时 | 未证实 | 按时 s | 实耗 s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 随机 | 22.00 | 62.30 | 19.00 | 0.42 | 1.56 | 3.31 |
| 从小到大 | 22 | 65 | 17 | 0 | 1.63 | 2.23 |
| 从大到小 | 22 | 54 | 21 | 0 | 1.29 | 4.77 |
| 两端交替 | 22 | 60 | 17 | 0 | 1.56 | 4.57 |
| 幂次边界 | 22 | 57 | 17 | 1 | 1.41 | 2.28 |
| 分支代理 | 22 | 62 | 18 | 0 | 1.58 | 4.63 |
| 实际启动 | 9 | 16 | 20 | 0 | 1.94 | 2.40 |

就绪指尚有时间开始第一项计时的 PR 数，启动数按输入计。超时指最后一个已开始步骤跨过上限的 PR 数。未证实计首个按时报警却未获复测支持。按时列只计限内完成的步骤，实耗还计入最后一步超出的成本。表中时间为 22 项合计，含进程内准备、检查、捕获和计时，不含编译、载入和另两轮确认。

**实际启动只在 9 项上有时间进入计时。** 两次测试下的领先在 100 ms 时消失。从小到大和两端交替均能定位 5 项，前者总耗时更低。超时的输入不贡献检出数。

数据与方法　[fw_budgets.py](../experiments/merge/fw_budgets.py) · [framework_policies](../experiments/merge/results/tables/framework_policies.csv) · [fw_budget_times](../experiments/merge/results/tables/fw_budget_times.csv) · [fw_budget_limits](../experiments/merge/results/tables/fw_budget_limits.csv)

---

<a id="fw-probability"></a>

## 八个反例能支持多强的测试建议？

这里比较两个候选输入中有没有至少一个同时满足首轮报警和独立确认。允许继续检查第二个点。前四列固定原来的 22 项，回归 PR 分母依次是 8、7、7、10。配对列为公开输入全部达标的 6 项，分母是 3。随机尾概率与胜负均按原测计算。

| 选择顺序 | 原测 | 复跑 | 紧邻 | 八连 | 配对 | 随机尾概率 | 对两端 胜 / 负 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 随机 | 2.67 | 2.52 | 2.19 | 3.40 | 0.72 | — | — |
| 从小到大 | 5 | 4 | 3 | 5 | 1 | 0.0715 | 1 / 1 |
| 从大到小 | 1 | 1 | 1 | 2 | 1 | 0.9755 | 0 / 4 |
| 两端交替 | 5 | 4 | 3 | 5 | 2 | 0.0715 | 0 / 0 |
| 幂次边界 | 4 | 4 | 4 | 4 | 1 | 0.2409 | 1 / 2 |
| 分支代理 | 4 | 4 | 3 | 4 | 2 | 0.2409 | 0 / 1 |
| 实际启动 | 6 | 5 | 3 | 6 | 2 | 0.0132 | 1 / 0 |

### 条件随机基线

每项从 16 点等概率无放回取 2 点。如果有 h 点能报警并确认，漏掉这些点的概率是从余下 16 − h 点选两点的组合数，除以 120。不同 PR 分别抽样，逐项卷积求检出总数的精确分布。按时定位则枚举首个报警前可能完成的无报警集合，按出现概率加权。两者都在已测输入集合内比较。

**原测检出至少 6 项的随机概率约 1.32%。** 这是一项事后比较，不能把多种预算与策略中挑出的尾概率当作验证新方法的证据。与两端交替直接配对时，实际启动只在一个 PR 上额外检出，反向为零，双侧精确符号检验为 1。更严格的公开子集两者同为 2/3。

紧邻调用时，实际启动比幂次边界少检出一项。考虑前置成本、样本量和多次比较，证据支持为不同路径留预算，尚不足以认定一种固定排序普遍领先。

数据与方法　[fw_budgets.py](../experiments/merge/fw_budgets.py) · [fw_budget_inference](../experiments/merge/results/tables/fw_budget_inference.csv) · [fw_budget_queries](../experiments/merge/results/tables/fw_budget_queries.csv) · [test_fw_budgets.py](../experiments/merge/test_fw_budgets.py)

---

<a id="bias-budget"></a>

## 测试一个真实形状，选最常见还是最小？

排除仅首填的位置。14 个模型和两种精度构成 28 组，其中 24 组有单测回归。每个形状只测第一次调用。用首轮进程的比值超过 1.20 报警，后两个进程在同一点确认。随机项是无放回抽样的精确期望。

| 选法 | 覆盖 1 | 检出 1 | 漏 1 | 覆盖 2 | 检出 2 | 漏 2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 按调用顺序 | 80 | 22.0 | 2.0 | 144 | 22.0 | 2.0 |
| 高频优先 | 312 | 12.0 | 12.0 | 378 | 22.0 | 2.0 |
| 最小输出 | 80 | 24.0 | 0.0 | 144 | 24.0 | 0.0 |
| 最大输出 | 168 | 12.0 | 12.0 | 370 | 18.0 | 6.0 |
| 小大交替 | 80 | 24.0 | 0.0 | 222 | 24.0 | 0.0 |
| 最短行优先 | 80 | 22.0 | 2.0 | 144 | 22.0 | 2.0 |
| 均匀抽样 | 142 | 19.0 | 5.0 | 257 | 22.3 | 1.7 |

覆盖列统计所选形状在 488 个位置与精度组合中出现的总次数。每组最多选 1 或 2 个形状，共计 28 或 52 次测试。每种选法在其余 4 组都没有误报。

**覆盖的调用多，找到的风险却可以更少。** 只测一个最大频次形状覆盖 312 次调用，找到 12 组。选输出元素最少的形状覆盖 80 次，找到 24 组。行宽至多 8 时有 133 / 184 个点回归，更宽时仍有 166 / 304。这份比较只涉及同一项改动，下游整模是否报警需另测。

数据与方法　[BIAS.md](../experiments/merge/BIAS.md) · [bias_local_policy](../experiments/merge/results/tables/bias_local_policy.csv) · [bias_local_budget](../experiments/merge/results/tables/bias_local_budget.csv) · [bias_local_cases](../experiments/merge/results/tables/bias_local_cases.csv)

---

<a id="bias-alerts"></a>

## 局部报警能筛出多少整模回归？

56 个稳态设置中，11 个确认全换后整模慢逾 1%。每个模型及精度只做一次单测决策，分别对照两个批量的结果。行中预算为最多测几个形状。随机项是无放回抽样的精确期望。

| 选法 | 预算 | 报警 | 报中 | 漏掉 | 可免 | 待核 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 按调用顺序 | 1 | 44.0 | 11.0 | 0.0 | 29.0 | 4.0 |
| 按调用顺序 | 2 | 44.0 | 11.0 | 0.0 | 29.0 | 4.0 |
| 高频优先 | 1 | 24.0 | 9.0 | 2.0 | 12.0 | 3.0 |
| 高频优先 | 2 | 44.0 | 11.0 | 0.0 | 29.0 | 4.0 |
| 最小输出 | 1 | 48.0 | 11.0 | 0.0 | 33.0 | 4.0 |
| 最小输出 | 2 | 48.0 | 11.0 | 0.0 | 33.0 | 4.0 |
| 最大输出 | 1 | 24.0 | 9.0 | 2.0 | 12.0 | 3.0 |
| 最大输出 | 2 | 36.0 | 11.0 | 0.0 | 21.0 | 4.0 |
| 小大交替 | 1 | 48.0 | 11.0 | 0.0 | 33.0 | 4.0 |
| 小大交替 | 2 | 48.0 | 11.0 | 0.0 | 33.0 | 4.0 |
| 最短行优先 | 1 | 44.0 | 11.0 | 0.0 | 29.0 | 4.0 |
| 最短行优先 | 2 | 44.0 | 11.0 | 0.0 | 29.0 | 4.0 |
| 均匀抽样 | 1 | 38.0 | 10.5 | 0.5 | 23.8 | 3.8 |
| 均匀抽样 | 2 | 44.7 | 11.0 | 0.0 | 29.7 | 4.0 |

可免表示报警但整模确认快或已在 ±1% 内。待核表示报警而整模方向未决或对照漂移。这些计数衡量一次单测决策能否迁移到整模，预算不含整模测量成本。

数据与方法　[bias_local_policy](../experiments/merge/results/tables/bias_local_policy.csv) · [bias_full_transfer](../experiments/merge/results/tables/bias_full_transfer.csv) · [bias_full_budgets](../experiments/merge/results/tables/bias_full_budgets.csv)

---

<a id="gather-predict"></a>

## 只测旧版整模耗时，能改善局部预估吗？

初测中把各处查表的微秒增量相加。首处只测第一个位置，乘总次数。分形状测每种形状首次出现的位置，按频次加权。分母用批量 1 或相应批量的父版前向耗时。除最后一行，预测只用首轮局部对照与父版整图时间。

| 回放 | 估计 | 分母 | 局部数 | 命中 | 漏 | 误 | 未决警 | 误差 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| — | 预测零 | — | 0 | 0 | 11 | 0 | 0 | 0.739 |
| 单次 | 首处 | 只用 1 | 28 | 11 | 0 | 27 | 4 | 1.097 |
| 单次 | 首处 | 按批量 | 28 | 11 | 0 | 8 | 4 | 0.440 |
| 单次 | 分形状 | 只用 1 | 100 | 11 | 0 | 16 | 3 | 0.665 |
| 单次 | 分形状 | 按批量 | 100 | 11 | 0 | 2 | 3 | 0.132 |
| 单次 | 逐处 | 只用 1 | 488 | 11 | 0 | 16 | 3 | 0.648 |
| 单次 | 逐处 | 按批量 | 488 | 11 | 0 | 2 | 3 | 0.122 |
| 八次 | 首处 | 只用 1 | 28 | 11 | 0 | 15 | 2 | 0.671 |
| 八次 | 首处 | 按批量 | 28 | 11 | 0 | 2 | 1 | 0.328 |
| 八次 | 分形状 | 只用 1 | 100 | 9 | 2 | 8 | 1 | 0.552 |
| 八次 | 分形状 | 按批量 | 100 | 9 | 2 | 0 | 0 | 0.310 |
| 八次 | 逐处 | 只用 1 | 488 | 9 | 2 | 8 | 1 | 0.552 |
| 八次 | 逐处 | 按批量 | 488 | 9 | 2 | 0 | 0 | 0.311 |
| — | 整图初测 | 配对 | 0 | 11 | 0 | 1 | 2 | 0.092 |

在 51 个可判定设置中，11 个回归。未决警另计报警且整图不确定或漂移的设置。误差为 55 个稳定设置的平均绝对误差，单位为百分点。局部数没有计入两种批量对应的整图测试。八次表示同图连续调用八遍，按单次计算。

分形状单次回放中，只改分母就把误报从 16 降到 2。第二组捕获中，两个误报都成了未定，不能说它们得到纠正。这个比较已知原结果，限一项改动。连续八次漏掉了两项，不能依靠该估计替代整模计时。

数据与方法　[bias_batch_policy](../experiments/merge/results/tables/bias_batch_policy.csv) · [bias_batch_forecasts](../experiments/merge/results/tables/bias_batch_forecasts.csv) · [bias_full_runs](../experiments/merge/results/tables/bias_full_runs.csv) · [BIAS_BATCH.md](../experiments/merge/BIAS_BATCH.md)

---

<a id="vtrace-transfer"></a>

## 每个形状只取第一次出现，会漏掉什么？

第一张表按改动计数。按早先合成清单分行，单次模型激活分列。没有确认回归时，仅在全部有效且稳定时记作未检出，否则保留不完整。

| 原状态 | 原清单 | 有回归 | 未检出 | 不完整 | 激活回归 PR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 开发达标 | 有回归 | 1 | 2 | 0 | 31821 |
| 开发达标 | 未检出 | 0 | 4 | 0 | — |
| 开发达标 | 不完整 | 0 | 0 | 0 | — |
| 其余 | 有回归 | 3 | 0 | 0 | 6842、9195、43118 |
| 其余 | 未检出 | 1 | 4 | 1 | 30217 |
| 其余 | 不完整 | 0 | 1 | 0 | — |

第二张表按 PR、精度和形状分组。首慢为代表位置确认回归，首报中还要代表位置在第一轮便报警。反转为同组中既有回归也有确认收益。不同位置还可能改变归一化权重，不能只归因于激活值。

| 算子 | 模式 | 组数 | 任一慢 | 首慢 | 首报中 | 反转 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| LayerNorm | 单次 | 720 | 54 | 49 | 49 | 0 |
| LayerNorm | 重复 | 720 | 29 | 25 | 25 | 0 |
| Softmax | 单次 | 528 | 24 | 2 | 2 | 0 |
| Softmax | 重复 | 528 | 33 | 7 | 7 | 0 |

单次回放时，首处覆盖了 54 个有慢点的归一化组中的 49 个，Softmax 则仅覆盖 24 组中的 2 个。组内没有方向完全相反的确认结果，仍然可以有的越过回归阈值，有的没有。

数据与方法　[vtrace_repeats](../experiments/merge/results/tables/vtrace_repeats.csv) · [vtrace_transport](../experiments/merge/results/tables/vtrace_transport.csv) · [vtrace_changes](../experiments/merge/results/tables/vtrace_changes.csv)

---

<a id="vtrace-gate"></a>

## 原先放行的 7 项，同样配额能定位多少风险？

每项分别测两种精度。按首次报警与后续复测在同一代表位置都成立计分。风险数来自所有真实位置。末两列为预算 2 时覆盖的调用点和报警却未定位的组数。

| 选法 | 模式 | 风险 | 测 1 | 测 2 | 测 4 | 测 8 | 覆盖 | 未定位 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 出现顺序 | 单次 | 2 | 0 | 0 | 0 | 0 | 244 | 0 |
| 出现顺序 | 重复 | 2 | 0 | 0 | 0 | 0 | 244 | 0 |
| 高频 | 单次 | 2 | 0 | 0 | 0 | 0 | 1092 | 0 |
| 高频 | 重复 | 2 | 0 | 0 | 0 | 0 | 1092 | 0 |
| 模型最多 | 单次 | 2 | 0 | 0 | 0 | 0 | 244 | 0 |
| 模型最多 | 重复 | 2 | 0 | 0 | 0 | 0 | 244 | 0 |
| 最小 | 单次 | 2 | 0 | 0 | 0 | 0 | 52 | 0 |
| 最小 | 重复 | 2 | 0 | 0 | 0 | 0 | 52 | 0 |
| 最大 | 单次 | 2 | 0 | 0 | 0 | 0 | 60 | 0 |
| 最大 | 重复 | 2 | 1 | 1 | 2 | 2 | 60 | 0 |
| 小大交替 | 单次 | 2 | 0 | 0 | 0 | 0 | 60 | 0 |
| 小大交替 | 重复 | 2 | 0 | 1 | 1 | 2 | 60 | 0 |
| 路径 | 单次 | 2 | 0 | 0 | 0 | 0 | 54 | 0 |
| 路径 | 重复 | 2 | 0 | 1 | 1 | 2 | 54 | 0 |
| 边界 | 单次 | 2 | 0 | 0 | 0 | 0 | 60 | 0 |
| 边界 | 重复 | 2 | 0 | 0 | 0 | 0 | 60 | 0 |
| 均匀随机 | 单次 | 2 | 0.06 | 0.12 | 0.24 | 0.48 | 230 | 0.12 |
| 均匀随机 | 重复 | 2 | 0.21 | 0.41 | 0.75 | 1.27 | 230 | 0.21 |

单次模式中全部代表位置都测遍，2 组风险中 2 组有代表位置确认回归，2 组能同点报警并确认。无效尝试也占配额。随机为无放回精确期望。

两组风险是同一项 #31821 的两种精度。单次回放下，这些固定顺序即使各取八个代表也都漏掉它们。立即重复时，最大优先取四个便能找到两组。

数据与方法　[vtrace_budget](../experiments/merge/results/tables/vtrace_budget.csv) · [vtrace_policy](../experiments/merge/results/tables/vtrace_policy.csv) · [vtrace_design.py](../experiments/merge/vtrace_design.py)

---

<a id="vtrace-all"></a>

## 完整 17 项，同样配额能定位多少风险？

每项分别测两种精度。按首次报警与后续复测在同一代表位置都成立计分。风险数来自所有真实位置。末两列为预算 2 时覆盖的调用点和报警却未定位的组数。

| 选法 | 模式 | 风险 | 测 1 | 测 2 | 测 4 | 测 8 | 覆盖 | 未定位 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 出现顺序 | 单次 | 10 | 0 | 0 | 3 | 4 | 634 | 0 |
| 出现顺序 | 重复 | 10 | 0 | 0 | 1 | 2 | 634 | 0 |
| 高频 | 单次 | 10 | 2 | 2 | 2 | 4 | 3464 | 0 |
| 高频 | 重复 | 10 | 0 | 0 | 0 | 1 | 3464 | 0 |
| 模型最多 | 单次 | 10 | 0 | 0 | 3 | 4 | 634 | 0 |
| 模型最多 | 重复 | 10 | 0 | 0 | 1 | 2 | 634 | 0 |
| 最小 | 单次 | 10 | 0 | 0 | 3 | 6 | 118 | 2 |
| 最小 | 重复 | 10 | 0 | 0 | 0 | 5 | 118 | 0 |
| 最大 | 单次 | 10 | 0 | 2 | 6 | 6 | 154 | 0 |
| 最大 | 重复 | 10 | 1 | 3 | 6 | 6 | 154 | 0 |
| 小大交替 | 单次 | 10 | 0 | 0 | 2 | 6 | 154 | 2 |
| 小大交替 | 重复 | 10 | 0 | 1 | 3 | 6 | 154 | 0 |
| 路径 | 单次 | 10 | 2 | 2 | 2 | 6 | 139 | 2 |
| 路径 | 重复 | 10 | 2 | 3 | 3 | 6 | 139 | 0 |
| 边界 | 单次 | 10 | 0 | 2 | 4 | 6 | 154 | 0 |
| 边界 | 重复 | 10 | 0 | 2 | 2 | 4 | 154 | 0 |
| 均匀随机 | 单次 | 10 | 1.29 | 2.27 | 3.64 | 5.16 | 638 | 0.69 |
| 均匀随机 | 重复 | 10 | 0.84 | 1.60 | 2.92 | 4.89 | 638 | 0.91 |

单次模式中全部代表位置都测遍，10 组风险中 8 组有代表位置确认回归，8 组能同点报警并确认。无效尝试也占配额。随机为无放回精确期望。

单次回放时，高频优先测两处能覆盖 3,464 次调用，定位两组风险。最大优先只覆盖 154 次调用，也定位两组。两种策略的测试组合不同。

数据与方法　[vtrace_budget](../experiments/merge/results/tables/vtrace_budget.csv) · [vtrace_policy](../experiments/merge/results/tables/vtrace_policy.csv) · [vtrace_design.py](../experiments/merge/vtrace_design.py)

---

<a id="swin-choice"></a>

## 每个形状只测一个位置，首处和次处差多少？

**同样测 192 次，单次回放取首处命中 2 组，次处、末处和掩码优先都命中 21 组。** 四项改动与两种精度的每个组合各花 24 次。按行列数跨模型分组，每组选一个原生输入。阳为至少一个位置确认回归的组，疑为未确认回归且有无效或漂移的组。命中还要在所选点首轮报警，余警为未确认的报警。末列按改动和精度合并。

| 模式 | 选法 | 阳 | 疑 | 报警 | 命中 | 余警 | 检出单元 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 单次 | 首处 | 24 | 0 | 4 | 2 | 2 | 2 / 4 |
| 单次 | 次处 | 24 | 0 | 28 | 21 | 7 | 4 / 4 |
| 单次 | 末处 | 24 | 0 | 27 | 21 | 6 | 4 / 4 |
| 单次 | 优先掩码 | 24 | 0 | 27 | 21 | 6 | 4 / 4 |
| 单次 | 随机 | 24.00 | 0.00 | 15.58 | 11.42 | 4.17 | 3.97 / 4 |
| 重复 | 首处 | 34 | 0 | 11 | 7 | 4 | 2 / 4 |
| 重复 | 次处 | 34 | 0 | 32 | 29 | 3 | 4 / 4 |
| 重复 | 末处 | 34 | 0 | 32 | 30 | 2 | 4 / 4 |
| 重复 | 优先掩码 | 34 | 0 | 32 | 29 | 3 | 4 / 4 |
| 重复 | 随机 | 34.00 | 0.00 | 21.35 | 17.97 | 3.38 | 4.00 / 4 |

| 单次图回放 | #30217 命中 / 阳 | #31821 命中 / 阳 |
| :--- | ---: | ---: |
| 首处 | 0 / 18 | 2 / 6 |
| 次处 | 15 / 18 | 6 / 6 |
| 末处 | 16 / 18 | 5 / 6 |
| 优先掩码 | 15 / 18 | 6 / 6 |
| 随机 | 7.53 / 18 | 3.89 / 6 |

16 个混合形状中首处都无掩码，次处和末处都有。缺少掩码或次处时回退到首处。随机为独立抽取的期望。掩码优先没有稳定胜过位置规则。成本只对齐次数。此处已知模型结构和先前观测。

数据与方法　[SHIFT_REPLAY.md](../experiments/merge/SHIFT_REPLAY.md) · [shift_shapes](../experiments/merge/results/tables/shift_shapes.csv) · [shift_policy](../experiments/merge/results/tables/shift_policy.csv) · [check_consumers.py](../experiments/merge/check_consumers.py)

---

<a id="launch-cover"></a>

## 每类启动至少测一次，保证发现回归吗？

给 22 项放行改动的 352 个留出输入分组。每一组在组内随机取一个代表，全部测完。补测要求在留出输入里覆盖每一组。抵扣允许开发测试充当它所在组的代表。比较同一 PR 用相同次数从整个清单随机抽取的结果。

| 分组 | 方式 | 次数 | 必检 | 可静默 | 组内 | 随机 | 用时 s | 随机 s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 静态分组 | 补测 | 133 | 1 | 7 | 5.01 | 5.10 | 9.3 | 8.3 |
| 静态分组 | 抵扣 | 111 | 1 | 7 | 3.99 | 4.45 | 8.2 | 6.9 |
| 函数与块 | 补测 | 202 | 3 | 3 | 6.50 | 6.39 | 13.8 | 11.7 |
| 函数与块 | 抵扣 | 187 | 3 | 3 | 6.50 | 6.13 | 12.9 | 10.7 |
| 加网格 | 补测 | 279 | 6 | 1 | 7.33 | 7.42 | 18.2 | 16.6 |
| 加网格 | 抵扣 | 276 | 6 | 1 | 7.33 | 7.42 | 18.1 | 16.2 |
| 再加静态 | 补测 | 317 | 7 | 0 | 7.67 | 7.73 | 19.3 | 18.4 |
| 再加静态 | 抵扣 | 314 | 7 | 0 | 7.67 | 7.73 | 19.2 | 18.1 |

8 项确认回归中，必检要求无论怎么选代表，都有输入首轮报警且同点复现。可静默表示存在测遍各组而没有任何报警的选法。组内和随机均为精确期望。用时统计首轮补测总秒数。实测分组需先准备所有输入。随机列假定已知每项应测几次，不收费获取次数。

**定义覆盖的粒度很重要。** 函数与块按两版内核名称、线程块尺寸和动态共享内存配对，保留节点数量。加网格进一步匹配网格尺寸，最后加上静态条件。每组只看节点多重集，不能等同于覆盖内核内部所有分支。

数据与方法　[PATH_COVERAGE.md](../experiments/merge/PATH_COVERAGE.md) · [launch_classes.py](../experiments/merge/launch_classes.py) · [fw_launch_adequacy](../experiments/merge/results/tables/fw_launch_adequacy.csv) · [fw_launch_coverage](../experiments/merge/results/tables/fw_launch_coverage.csv) · [framework_runs](../experiments/merge/results/tables/framework_runs.csv)

---

<a id="launch-choice"></a>

## 组内代表恰好没报警，也可能报警却无法复现

每个 PR 内下面三个输入的两版启动记录分别一致，网格也相同。百分比为新旧耗时差相对父版。严列要求同时界、绝对增时超过 2 µs、两份分母和重复对照稳定。

| Paddle | 编号 | 行 × 列 | k | 初测 | 复测 1 | 复测 2 | 报 | 严 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40941 | 4 | 1 × 8,192 | 8 | +34.2% | +28.0% | +24.0% | 是 | 是 |
| 40941 | 13 | 1 × 32,768 | 1 | +88.6% | +92.5% | +113.8% | 是 | 是 |
| 40941 | 14 | 1 × 32,768 | 32 | +8.8% | +4.8% | −1.3% | 否 | 否 |
| 78321 | 3 | 1024 × 1,025 | — | +20.8% | +20.8% | +16.0% | 是 | 否 |
| 78321 | 8 | 1024 × 4,095 | — | +51.4% | +51.4% | +51.4% | 是 | 是 |
| 78321 | 10 | 1024 × 4,097 | — | +64.7% | +67.6% | +67.6% | 是 | 是 |

**#40941 可以完全静默。** 16 个留出输入产生 7 组启动。选 1、2、6、7、14、15、16，均不报警。把 14 换成 13，行列数和启动类别不变，却能检出真实慢例。选取静默集合时使用了结果，它只用来说明存在这样的选法。

**#78321 会报，但未必能在原点复现。** 选编号 3，首轮超过 20%，两次复测不能都确认。另两个代表可以确认。这是同一批历史记录的事后分析。

数据与方法　[fw_launch_classes](../experiments/merge/results/tables/fw_launch_classes.csv) · [fw_launch_coverage](../experiments/merge/results/tables/fw_launch_coverage.csv) · [framework_inputs](../experiments/merge/results/tables/framework_inputs.csv) · [framework_nodes](../experiments/merge/results/tables/framework_nodes.csv)

---

<a id="launch-actual"></a>

## 把相同的覆盖要求用在真实激活上

在分类器回放正式计时前，锁定了同一套计算规则。按 PR 和精度分别分组，保留所有批量 1 的真实调用。一次代表测试只换一次实际输入。没有免费代表。表中为单次图回放。

| 范围 | 分组 | 次数 | 有慢 | 未知 | 同组反转 | 必检 | 静默 | 组内 | 随机 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 放行 | 静态分组 | 30 | 2 | 0 | 1 | 0 | 2 | 0.16 | 0.17 |
| 放行 | 函数与块 | 62 | 2 | 0 | 1 | 0 | 2 | 0.38 | 0.33 |
| 放行 | 加网格 | 437 | 2 | 0 | 0 | 2 | 0 | 2.00 | 1.58 |
| 放行 | 再加静态 | 447 | 2 | 0 | 0 | 2 | 0 | 2.00 | 1.58 |
| 放行 | 相同行列 | 490 | 2 | 0 | 0 | 2 | 0 | 2.00 | 1.58 |
| 全部 | 静态分组 | 90 | 10 | 1 | 5 | 0 | 8 | 3.65 | 2.99 |
| 全部 | 函数与块 | 209 | 10 | 1 | 3 | 2 | 4 | 6.45 | 4.73 |
| 全部 | 加网格 | 1068 | 10 | 1 | 0 | 8 | 2 | 9.95 | 9.02 |
| 全部 | 再加静态 | 1124 | 10 | 1 | 0 | 8 | 2 | 9.95 | 9.02 |
| 全部 | 相同行列 | 1248 | 10 | 1 | 0 | 8 | 2 | 9.95 | 9.30 |

未知为没有确认回归且存在缺失或不稳的组合。同组反转表示至少一组有确认的回归和收益。必检要求每种选法都能在同一点报警并确认，静默表示存在完全不报警的选法。末两列为期望定位的组合数，随机项在每项改动和精度上匹配测试次数。

按函数和块分组时，即使覆盖所有 62 组，放行集合中两组风险都可能没有报警。加上网格能保证两组都有报警且确认，但需要 437 次测试。全体 17 项中，按行列取代表也可能在两组存在回归时保持静默。

每个缺失的启动签名单独成组。不同位置可能使用相同的计算形状。两种精度、相邻的改动和共享权重的模型不提供独立的发生率估计。

数据与方法　[PATH_COVERAGE.md](../experiments/merge/PATH_COVERAGE.md) · [vtrace_launch_adequacy](../experiments/merge/results/tables/vtrace_launch_adequacy.csv) · [vtrace_launch_coverage](../experiments/merge/results/tables/vtrace_launch_coverage.csv) · [vtrace_launch_classes](../experiments/merge/results/tables/vtrace_launch_classes.csv)

---

<a id="fw-arguments"></a>

## 只换一个参数，快慢会对调吗？

在 3 个 PR 内逐对固定尺寸、数据、精度和代码版本。每个版本单独切换一个参数，用不同进程重抽输入。相同的参数对共享随机种子，检查输入前缀。下面是每侧确认的收益与回归次数。末两列计各自改参后核函数、线程块和共享内存签名相同的对数，不比较网格大小。

| PR | 参数 | 对数 | 原赢 | 原亏 | 改赢 | 改亏 | 旧同 | 新同 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| #40941 | 有序→选集 | 13 | 9 | 2 | 11 | 1 | 13 | 1 |
| #50362 | 默认→快速 | 24 | 0 | 0 | 15 | 3 | 24 | 2 |
| #72225 | 第 0→第 1 轴 | 11 | 2 | 4 | 2 | 4 | 0 | 11 |

### #40941 的可选排序

每组用单行 FP32。第二、三列分别是要求有序结果和仅要求选出最大 k 个时的新旧耗时比。后两列在同一版内用选集耗时除以有序耗时，取三进程中位耗时之比。

| 长度 / k | 有序 | 选集 | 旧版内 | 新版内 |
| :--- | ---: | ---: | ---: | ---: |
| 1024 / 128 | 0.207 | 0.066 | 1.000 | 0.317 |
| 8192 / 8 | 1.280 | 0.747 | 1.000 | 0.583 |
| 8192 / 128 | 0.293 | 0.175 | 0.994 | 0.592 |
| 32768 / 1 | 1.925 | 1.557 | 0.987 | 0.794 |
| 32768 / 32 | 1.048 | 0.881 | 1.000 | 0.837 |
| 32768 / 256 | 0.344 | 0.290 | 0.999 | 0.844 |
| 136480 / 5000 | 0.043 | 0.040 | 0.999 | 0.926 |

**8,192 取 8** 时，父版启动签名与耗时都基本不变。新版省去结果排序后耗时降至原来的约 58%，两侧由确认回归切换为确认收益。**32,768 取 1** 时，取消排序后仍慢约 56%。仅用最后的排序无法解释这组回归。

排序选项改变了调用方的输出契约。只对消费无序集合的下游有替换意义。主面板维持原有排序要求，诊断数据不并入主分母。

数据与方法　[FRAMEWORK_EXEC.md](../experiments/merge/FRAMEWORK_EXEC.md) · [framework_paddle.py](../experiments/merge/framework_paddle.py) · [framework_matched](../experiments/merge/results/tables/framework_matched.csv) · [framework_inputs](../experiments/merge/results/tables/framework_inputs.csv)

---

<a id="fw-branches"></a>

## 选择快速路径会暴露新的边界

### #50362 的 LayerNorm

以下为 FP16，最后一行是 FP32。前两列比值为默认、打开快速开关时的新旧耗时比。末两列分别在每个版本内算打开与关闭之比。

| 行 × 宽 | 默认 | 打开 | 旧版内 | 新版内 |
| :--- | ---: | ---: | ---: | ---: |
| 8192 × 32 | 1.000 | 0.737 | 1.000 | 0.737 |
| 8192 × 256 | 1.000 | 0.852 | 1.000 | 0.885 |
| 8192 × 257 | 1.000 | 1.179 | 1.000 | 1.214 |
| 8192 × 510 | 1.000 | 1.244 | 1.000 | 1.222 |
| 8192 × 511 | 1.000 | 1.267 | 1.000 | 1.267 |
| 8192 × 512 | 1.000 | 0.327 | 0.990 | 0.324 |
| 8192 × 1022 | 1.000 | 1.016 | 1.000 | 1.016 |
| 8192 × 1023 | 1.000 | 1.040 | 1.000 | 1.040 |
| 8192 × 1024 | 1.000 | 0.616 | 1.000 | 0.616 |
| 8192 × 1025 | 1.000 | 1.000 | 1.000 | 1.000 |
| 32 × 1020 | 1.000 | 1.818 | 1.000 | 1.818 |

开关关闭时 24 组均未触发收益或回归判决。打开后出现 15 组收益和 3 组回归。宽度从 511 增至 512 时，同一版内开关的影响从延时增约 27% 变为降约 68%。这项改动默认未通过开发门槛，不能把这 3 组追加为主样本漏检。

### #72225 的 Gather

取 8,192 行中的 4,096 个索引。FP16 输入在最外面加一个长度为 1 的轴，把被索引的维度从第 0 轴改到第 1 轴。扁平数据与输出保持一致。

| 内宽 / 索引 | 轴 0 | 轴 1 | 旧版内 | 新版内 |
| :--- | ---: | ---: | ---: | ---: |
| 7 / iid | 1.444 | 1.500 | 0.889 | 1.000 |
| 7 / same | 1.375 | 1.375 | 1.000 | 1.000 |
| 8 / iid | 1.556 | 1.444 | 1.000 | 1.000 |
| 8 / same | 1.375 | 1.375 | 1.000 | 1.000 |
| 128 / iid | 1.000 | 1.077 | 0.929 | 1.000 |
| 128 / same | 1.000 | 1.000 | 1.000 | 1.000 |
| 129 / iid | 1.143 | 1.143 | 1.000 | 1.000 |
| 129 / same | 1.083 | 1.083 | 1.000 | 1.000 |

全部 11 对中，旧版签名都改变，新版签名都相同。两个轴在内宽 7、8 都能复现损失。只更换轴未能消除回归。

数据与方法　[FRAMEWORK_EXEC.md](../experiments/merge/FRAMEWORK_EXEC.md) · [framework_matched](../experiments/merge/results/tables/framework_matched.csv) · [framework_inputs](../experiments/merge/results/tables/framework_inputs.csv) · [framework_nodes](../experiments/merge/results/tables/framework_nodes.csv)

---

<a id="fw-submission"></a>

## 一次普通调用包含多少宿主端开销？

在 37 个完整改动的 846 个输入上，用同一编译单元内的开关，控制每次都查询设备属性或使用同一设备的已保存描述。两者都记录显式查询位置经过的次数，不计其他库内部查询。表中计确认回归的输入个数，涵盖放行和未放行的改动。

| 查询数 | 输入 | 图 | 普通 | 查 | 存 | 排除 | 同时界 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 均为零 | 584 | 32 | 30 | 31 | 32 | 0 | 0 |
| 同为正 | 82 | 4 | 0 | 0 | 4 | 0 | 0 |
| 新版更少 | 67 | 3 | 0 | 0 | 3 | 0 | 0 |
| 新版更多 | 113 | 20 | 103 | 92 | 19 | 63 | 39 |
| 合计 | 846 | 59 | 133 | 123 | 58 | 63 | 39 |

图与普通来自最初的图重放、直接提交。查与存来自同一新二进制内的六臂交错计时，每种模式都含两份旧版和一份新版。两组运行使用不同的随机种子。**排除**要求逐次查时确认回归，改用保存描述后两次确认的上界都低于 1.20，且新版逐次查相对保存描述的比值下界超过 1.10，增量下界超过 2 μs。要求两份旧版分母和 A/A 稳定，同时界为事后加严。

### 只计每项的 16 个留出点

| 查询数 | 输入 | 图 | 普通 | 查 | 存 | 排除 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 均为零 | 398 | 18 | 16 | 18 | 18 | 0 |
| 同为正 | 53 | 4 | 0 | 0 | 4 | 0 |
| 新版更少 | 52 | 3 | 0 | 0 | 3 | 0 |
| 新版更多 | 89 | 19 | 86 | 82 | 18 | 54 |
| 合计 | 592 | 44 | 102 | 100 | 43 | 54 |

新版查询更多时，92 个确认点中 73 个在保存描述后没有再次确认，其中 63 个满足上述双向证据。**这 63 个在原图重放均没有确认回归。** 无查询的输入没有出现符合条件的案例。这里的直接计时反映独立绑定的提交开销，不能据此推断历史框架实际执行时间。

数据与方法　[PROPERTIES.md](../experiments/merge/PROPERTIES.md) · [properties_controls](../experiments/merge/results/tables/properties_controls.csv) · [properties_groups](../experiments/merge/results/tables/properties_groups.csv) · [properties_escapes](../experiments/merge/results/tables/properties_escapes.csv) · [properties_report.py](../experiments/merge/properties_report.py)

---

<a id="fw-lookup"></a>

## 同一组 GPU 启动，测法足以改变方向

下表给出七项开发输入。查询数是单次稳定调用的显式属性读取位置经过次数。四列为新旧耗时比，小于一表示新版快。查和存共用二进制，逐项核对图中的完整启动描述。普通和图使用最初的二进制。

| PR | 旧 → 新 | 图 | 普通 | 查 | 存 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| #45312 | 0 → 4 | 0.986 | 50.760 | 45.961 | 0.986 |
| #51131 | 0 → 4 | 0.708 | 17.272 | 14.934 | 0.712 |
| #72225 | 1 → 4 | 0.319 | 2.480 | 1.327 | 0.321 |
| #72623 | 1 → 4 | 0.210 | 0.210 | 0.210 | 0.210 |
| #40941 | 0 → 2 | 0.043 | 0.043 | 0.041 | 0.041 |
| #78409 | 4 → 1 | 0.570 | 0.190 | 0.219 | 0.595 |
| #78321 | 0 → 0 | 0.529 | 0.537 | 0.537 | 0.537 |

**#51131 的 PReLU** 从无查询增加为四次。普通计时中新版耗时约为旧版的 17 倍。改成保存描述后只需约 71%，与图重放接近。#45312 的 TopK 在相同控制下从约 46 倍变为约 0.99 倍。

**#72623 也从一次增加到四次**，但在这个大输入上，查、存和图的耗时比都在 0.21 附近。不能按每次查询一个固定常数去扣除延迟。反过来，#78409 的新版查询更少，逐次查会放大这个输入上的相对收益。

### 这项实验能归因到哪里

每个时间段从 GPU 起始事件到完成事件，包含等待宿主提交的空档。同步方式、之前排队的任务和实际计算量都会影响结果。每次查询的主机延迟、缓存命中和实际硬件利用率均未单独测量。

在计时前检查首次初始化和稳定调用。NVCC 重编译可能改写私有命名空间，跨二进制比较只屏蔽该标记。查与存之间比较原始名、线程块、网格、共享内存和出现次数。两次未计时的预检失败及修正一并保存。

数据与方法　[PROPERTIES.md](../experiments/merge/PROPERTIES.md) · [fw_variant.py](../experiments/merge/fw_variant.py) · [properties.py](../experiments/merge/properties.py) · [properties_runs](../experiments/merge/results/tables/properties_runs.csv) · [properties_controls](../experiments/merge/results/tables/properties_controls.csv)

---

<a id="geo-result"></a>

## 只加线程块，能让同一份设备代码恢复吗？

Paddle 的两项索引改动采用同一套规划逻辑。合入后，每个线程按四个向量来分配工作。保留每块的线程数、向量宽度、参数、共享内存和设备函数，只把网格放大至每线程一个向量足够覆盖输出。核对实际启动并逐值比对。原版、合入版、带干预开关但沿用合入决策的副本分别实测。

| 输入 | 方式 | PR | 测点 | 原回归 | 加 2 μs | 消除 / 重现 | 同时界 | 余回归 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原有 | 单次 | 72225 | 28 | 8 | 8 | 8 / 8 | 8 / 8 | 0 |
| 原有 | 单次 | 72623 | 20 | 4 | 4 | 4 / 4 | 0 / 0 | 0 |
| 原有 | 八连测 | 72225 | 28 | 9 | 6 | 8 / 9 | 8 / 8 | 0 |
| 原有 | 八连测 | 72623 | 20 | 4 | 0 | 4 / 4 | 4 / 4 | 0 |
| 新增 | 单次 | 72225 | 452 | 357 | 357 | 355 / 355 | 305 / 316 | 0 |
| 新增 | 单次 | 72623 | 226 | 85 | 85 | 80 / 81 | 36 / 36 | 0 |
| 新增 | 八连测 | 72225 | 452 | 375 | 298 | 374 / 375 | 370 / 372 | 0 |
| 新增 | 八连测 | 72623 | 226 | 118 | 0 | 118 / 118 | 110 / 110 | 0 |

**新增的单次测量中，两版本共同重现的 436 点有 435 点满足消除判据。** 原回归计合入版。加 2 μs 另要求增量下界过线。重现要求合入版及副本在两次确认中相对两个旧版分母都慢过 20%，且旧版复测稳定。消除还要求干预耗时比的上界对副本低于 1 / 1.10，对旧版低于 1.20。余回归统计干预后全部确认回归。

同时界横跨两种计时和两项改动，新增单次中仍有 341 / 352 点达标。其余点证据不足。原有 48 点独立复跑，不与新增面板合计。两个 PR 只代表同一项目中的一种设计选择。

数据与方法　[GEOMETRY.md](../experiments/merge/GEOMETRY.md) · [geometry_summary](../experiments/merge/results/tables/geometry_summary.csv) · [geometry_cases](../experiments/merge/results/tables/geometry_cases.csv) · [geometry_runs](../experiments/merge/results/tables/geometry_runs.csv)

---

<a id="geo-cost"></a>

## 处理慢点，还要复测原来最快的点

以下只看新增单次测量。同一可切换版本不干预时，#72225 有 20 个明确收益点，#72623 有 68 个。保留要求对旧版仍达到 1.10 倍。失去表示未再达标，新增回归要求跨过 20% 的另一条线。变慢一列直接与未干预副本相比。

| PR | 干预 | 消除 | 新增回归 | 保留收益 | 失去收益 | 变慢 >20% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 72225 | 只加块 | 355 | 0 | 20 | 0 | 0 |
| 72225 | 重新规划 | 355 | 0 | 20 | 0 | 0 |
| 72225 | 只改标量 | 0 | 57 | 0 | 20 | 221 |
| 72225 | 沿用旧网格与块 | 355 | 0 | 20 | 0 | 2 |
| 72225 | 小网格才加块 | 355 | 0 | 20 | 0 | 0 |
| 72623 | 只加块 | 80 | 0 | 42 | 26 | 10 |
| 72623 | 重新规划 | 80 | 0 | 42 | 26 | 12 |
| 72623 | 只改标量 | 0 | 63 | 38 | 30 | 110 |
| 72623 | 沿用旧网格与块 | 80 | 0 | 1 | 67 | 33 |
| 72623 | 小网格才加块 | 80 | 0 | 54 | 14 | 2 |

**对 GatherND，一律加块会失去 26 个原收益。** 仅在网格小于 216 块时干预可多留 12 个。216 取自本机 SM 数的两倍，参照已有规划器，设计时看过早期结果。该规则只在这批点上分析，尚待独立验证。

只改标量保留原网格，不消除这批回归。只加块唯一未过线的重现点是 #72623 的 FP32 宽 7、4096 次热点索引。相对副本的耗时比中位为 0.818，上界约 0.9091，没有严格小于 1 / 1.10。它已不再确认回归。

数据与方法　[geometry_effects](../experiments/merge/results/tables/geometry_effects.csv) · [geometry_summary](../experiments/merge/results/tables/geometry_summary.csv) · [geometry_layouts](../experiments/merge/results/tables/geometry_layouts.csv) · [GEOMETRY.md](../experiments/merge/GEOMETRY.md)

---

<a id="geo-matched"></a>

## 取完全相同的行，三条路径得出相反判断

将 8192 行按位置一一映射到 8 × 1024。用首轴和带单例前轴的 Gather，以及行列成对的 GatherND，读取相同数值。逐进程核对源数据、展平后索引与输出的散列。下表按三条路径中合入后回归的条数计组。两向指同一组同时存在确认收益与确认回归。固定输出为 32,768 个元素，与精度行重叠。

| 方式 | 范围 | 组数 | 0 条 | 1 条 | 2 条 | 3 条 | 两向 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 单次 | 全部 | 226 | 47 | 1 | 93 | 85 | 28 |
| 单次 | FP16 | 113 | 23 | 1 | 47 | 42 | 15 |
| 单次 | FP32 | 113 | 24 | 0 | 46 | 43 | 13 |
| 单次 | 固定输出 | 22 | 0 | 0 | 16 | 6 | 0 |
| 八连测 | 全部 | 226 | 33 | 11 | 64 | 118 | 47 |
| 八连测 | FP16 | 113 | 18 | 4 | 32 | 59 | 22 |
| 八连测 | FP32 | 113 | 15 | 7 | 32 | 59 | 25 |
| 八连测 | 固定输出 | 22 | 0 | 0 | 0 | 22 | 0 |

### FP16，宽 8，均匀抽 16,384 行，单次耗时以 μs 计

| PR | 路径 | 旧版 | 合入 | 合入 / 旧 | 加块后 | 块数 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 72225 | 首轴 | 9.216 | 13.312 | 1.444 | 9.216 | 512 |
| 72225 | 第二轴 | 9.216 | 13.312 | 1.444 | 9.216 | 512 |
| 72623 | 二维索引 | 16.384 | 13.312 | 0.812 | 10.240 | 512 |

合入版都是 128 块，每块 64 线程。**三条路径合入后的耗时相同，各自的旧实现耗时不同。** 判断能否迁移时要保留对应的历史分母。这三条路径处理相同任务，索引表示和历史设备函数有别。

数据与方法　[geometry_matched](../experiments/merge/results/tables/geometry_matched.csv) · [geometry_triples](../experiments/merge/results/tables/geometry_triples.csv) · [geometry_cases](../experiments/merge/results/tables/geometry_cases.csv) · [geometry_layouts](../experiments/merge/results/tables/geometry_layouts.csv)

---

<a id="geo-frequency"></a>

## 重复索引能改变用时，能否单独改变结论？

固定取 4096 行，选宽 7、8、31、32 和 128。每种方式和分布各有 30 对，来自五种宽度、两种精度和三条路径。每对仅换索引序列。核对源数据和各自版本的设备函数、网格、块与共享内存相同。比较独立均匀抽样与三种访问序列。

### 各版本用时相对自身均匀抽样用时的中位比

| 方式 | 分布 | 旧版 | 合入 | 加块后 | 回归变 | 收益变 | 反转 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 单次 | 顺序循环 | 1.000 | 1.000 | 1.000 | 2 | 0 | 0 |
| 单次 | 16 个热点 | 0.934 | 0.846 | 0.900 | 2 | 2 | 0 |
| 单次 | 重复一行 | 0.900 | 0.846 | 0.889 | 3 | 2 | 0 |
| 八连测 | 顺序循环 | 0.992 | 0.980 | 0.969 | 0 | 0 | 0 |
| 八连测 | 16 个热点 | 1.000 | 0.939 | 1.000 | 0 | 0 | 0 |
| 八连测 | 重复一行 | 0.968 | 0.910 | 0.970 | 1 | 0 | 0 |

比值低于 1 表示该版本在新分布上较快。回归变、收益变分别统计相应判断改变的对数。反转要求一侧确认收益，另一侧确认回归。**180 个对比中，分布变化没有单独造成一次这样的反转。** 同一均匀参照多次使用，180 不能视为独立样本量。

### 测试上的含义

分布可能同时加快两版程序。若只报告单一版本，容易把访问序列带来的整体变化读成改动的收益。对这两个 PR，测试预算有限时还需覆盖不同切片宽度和索引路径。这里没有测量硬件缓存命中率，其他 Embedding 实现和更大的表要单独验证。

数据与方法　[geometry_frequencies](../experiments/merge/results/tables/geometry_frequencies.csv) · [geometry_layouts](../experiments/merge/results/tables/geometry_layouts.csv) · [geometry_matched.py](../experiments/merge/geometry_matched.py)

---

<a id="branch-overview"></a>

## 三项改动，强制走另一条路有多大作用？

选取 Paddle 的三个回归案例。保留 50 个原输入，增加 622 个组合。另用三个新进程测量，每次 31 轮配对。所有输入通过数值和启动检查。单次在 256 MiB 写入后测量，紧邻指先执行一次相同的图再计时。每项预先指定一个重点对照。

| PR | 方式 | 输入 | 原有 | 合入回归 | 消除 / 重现 | 同时界 | 仍亏 | 新增回归 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 38602 | 单次 | 120 | 3 | 16 | 0 / 16 | 0 / 15 | 15 | 1 |
| 38602 | 紧邻 | 120 | 3 | 13 | 0 / 13 | 0 / 10 | 11 | 1 |
| 78321 | 单次 | 267 | 40 | 92 | 90 / 90 | 76 / 76 | 0 | 0 |
| 78321 | 紧邻 | 267 | 40 | 80 | 77 / 77 | 60 / 60 | 0 | 0 |
| 78409 | 单次 | 285 | 7 | 84 | 4 / 83 | 4 / 80 | 77 | 10 |
| 78409 | 紧邻 | 285 | 7 | 99 | 13 / 99 | 10 / 96 | 83 | 19 |

- **#38602 Softmax**　减少每块处理的列数，保持归约方向 32 个线程。单次的 16 个重现点都未达到消除标准。
- **#78321 LayerNorm**　保留最外层选择，绕过新增的兼容路径。重现点全部消除，同时失去原先达标的收益。
- **#78409 TopK**　保留排序，仅切至另一种块数策略。两种方式下大部分回归仍存在。

重现和消除沿用索引实验证据标准。仍亏计重现点干预后继续确认回归的个数，界跨阈值的点可能两端都不计。新增回归计副本原先未回归的点。新组合用于解释机制，不进入原始放行统计。

数据与方法　[FW_DISPATCH.md](../experiments/merge/FW_DISPATCH.md) · [fw_dispatch_totals](../experiments/merge/results/tables/fw_dispatch_totals.csv) · [fw_dispatch_checks](../experiments/merge/results/tables/fw_dispatch_checks.csv) · [fw_dispatch_effects](../experiments/merge/results/tables/fw_dispatch_effects.csv)

---

<a id="branch-soft"></a>

## 减少并排列数，还是增加参与归约的线程？

Paddle #38602 合入版每块为 32 × 32。x 表示并行处理的列数，y 表示归约方向的线程数。先只改 x。再把 x 固定为 4，只改 y，最高到归约长度与 256 的较小值。启动上限沿用源码，网格可能跟着变。均保留同一设备函数。

| x × y | 消除 / 16 | 转为收益 | 失去收益 | 收益转亏 | 紧邻消除 / 13 | 紧邻转亏 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 × 32 | 0 | 0 | 0 | 0 | 1 | 0 |
| 8 × 32 | 2 | 0 | 0 | 0 | 2 | 0 |
| 4 × 32 | 0 | 0 | 2 | 1 | 0 | 1 |
| 1 × 32 | 0 | 0 | 10 | 6 | 0 | 5 |
| 4 × 64 | 8 | 3 | 1 | 0 | 8 | 0 |
| 4 × 128 | 15 | 8 | 2 | 1 | 13 | 1 |
| 4 × 至多 256 | 16 | 13 | 4 | 2 | 13 | 2 |

前四个数字列是单次，最后两列是紧邻。收益转亏要求原有达标收益在干预后达到回归门槛。两种方式各有 87 个合入版与副本都明确加速的点。

### 直接比较 4 × 32 与 4 × 256

单次 16 个重现点的两种 4 列配置实际网格逐一相同。后一种对前一种都确认快过 1.10 倍，配对耗时比的中位为 **0.244**。这是看完面板后追加的配对分析。其余尺寸可能触发网格上限，不能套用这项解释。

数据与方法　[fw_dispatch_totals](../experiments/merge/results/tables/fw_dispatch_totals.csv) · [fw_dispatch_softmax](../experiments/merge/results/tables/fw_dispatch_softmax.csv) · [fw_dispatch_nodes](../experiments/merge/results/tables/fw_dispatch_nodes.csv) · [fw_dispatch_pairs.py](../experiments/merge/fw_dispatch_pairs.py)

---

<a id="branch-volume"></a>

## 相同的 524,288 个值，换一种归约方式

Paddle #38602，FP32，前导维为 1。固定展平数据及元素总数，维持相同精度和输入散列。把数据解释成不同长度的归约和不同数量的独立列。单次耗时以 μs 计。耗时比以各行自己的父版本为分母。

| 归约长 | 列数 | 父版 | 合入 | 耗时比 | 4 × 32 | 4 × 256 | 后者比值 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 2048 | 139.3 | 19.5 | 0.14 | 21.5 | 23.6 | 0.17 |
| 512 | 1024 | 261.1 | 27.6 | 0.11 | 29.7 | 22.5 | 0.09 |
| 1024 | 512 | 513.0 | 47.1 | 0.09 | 48.1 | 22.5 | 0.04 |
| 2048 | 256 | 73.7 | 93.2 | 1.26 | 84.0 | 24.6 | 0.33 |
| 4096 | 128 | 86.0 | 171.0 | 1.99 | 153.6 | 35.8 | 0.42 |
| 8192 | 64 | 101.4 | 323.6 | 3.21 | 288.8 | 60.4 | 0.60 |
| 16384 | 32 | 148.5 | 632.8 | 4.27 | 536.6 | 106.5 | 0.72 |

归约长度 4096，列数 128，合入耗时接近父版两倍。增加归约线程后降到父版的 42%。每列保留同一种 Softmax 操作，但不同分行方式产生的输出不同。

### 回到作者的尺寸，归约长 128，列数 32,768

| 精度 | 父版 | 合入 | 合入 / 父 | 4 × 128 | 干预 / 父 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| F16 | 71.7 | 56.3 | 0.79 | 114.7 | 1.59 |
| F32 | 138.2 | 59.4 | 0.43 | 124.9 | 0.91 |

**FP16 的原始收益直接翻成回归。** 只复测慢点会错过这笔代价。这里的两种精度是公开配置中的一部分，另外两项列数为 48，未纳入干预。

数据与方法　[fw_dispatch_inputs](../experiments/merge/results/tables/fw_dispatch_inputs.csv) · [fw_dispatch_checks](../experiments/merge/results/tables/fw_dispatch_checks.csv) · [fw_dispatch_grid.csv](../experiments/merge/fw_dispatch_grid.csv)

---

<a id="branch-layer"></a>

## LayerNorm 的外层分派和内层兼容判断

Paddle #78321 的通用入口为超过 1024 且不是 2 的幂的宽度增加了兼容分支。外层还可能直接使用专门实现。对同样的 267 个输入保留两层选择，逐层换路。单次重现 90 个回归、46 个收益。紧邻重现 77 个回归、48 个收益。

| 干预 | 单次消除 | 失去收益 | 新增回归 | 紧邻消除 | 失去收益 | 新增回归 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 仅绕过兼容判断 | 90 | 46 | 0 | 77 | 48 | 0 |
| 强制通用入口 | 0 | 0 | 39 | 0 | 0 | 42 |
| 通用且总选兼容 | 0 | 0 | 38 | 0 | 0 | 44 |
| 通用且总选旧归约 | 90 | 46 | 45 | 77 | 48 | 36 |

### 1024 行 FP32，单次耗时以 μs 计，后四列是对父版的比值

| 宽度 | 合入路径 | 父版 | 合入 | 合入比 | 仅绕过 | 全旧归约 | 全兼容 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4092 | vector | 51.2 | 46.1 | 0.88 | 1.00 | 1.00 | 0.88 |
| 4095 | moments | 52.2 | 69.6 | 1.35 | 1.00 | 1.00 | 1.33 |
| 4096 | v1 | 32.8 | 32.8 | 1.00 | 1.00 | 1.22 | 1.31 |
| 4097 | moments | 45.1 | 69.6 | 1.57 | 1.00 | 1.00 | 1.56 |
| 4100 | vector | 44.0 | 44.0 | 1.00 | 1.00 | 1.00 | 1.00 |

**宽度 4096 时，外层专门实现在两版都运行。** 强制走通用入口会把本来没有的差异引进来。相邻的 4095 与 4097 落到另一条计算统计量的路径，绕过内层判断就恢复到旧耗时。宽度 4092 又能从兼容分支获益。

作者也关注数值精度。所有结论限于通过本次验证的输入。回退未必满足其他数值范围，不能据此删除该分支。

数据与方法　[fw_dispatch_inputs](../experiments/merge/results/tables/fw_dispatch_inputs.csv) · [fw_dispatch_totals](../experiments/merge/results/tables/fw_dispatch_totals.csv) · [fw_dispatch_nodes.py](../experiments/merge/fw_dispatch_nodes.py)

---

<a id="branch-threshold"></a>

## 多一列，TopK 何时真的因切换路径而翻转？

Paddle #78409 的新实现按行列数选择每行一个或多个块。固定 k，沿七个列数阈值和六个行数分界测相邻输入。每个输入还强制单块和多块，保留最后的排序，核对排序启动一致。每种计时有 93 对。

| 方式 | 改变 | 对数 | 回归判断变 | 两向 | 同时界两向 | 固定单块两向 | 固定多块两向 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 单次 | 列数 | 75 | 3 | 3 | 3 | 0 | 0 |
| 单次 | 行数 | 18 | 0 | 0 | 0 | 0 | 0 |
| 紧邻 | 列数 | 75 | 11 | 5 | 4 | 0 | 0 |
| 紧邻 | 行数 | 18 | 1 | 0 | 0 | 0 | 0 |

回归判断变允许一边未决。两向要求一侧确认回归，另一侧确认收益。以下列出单次所有两向对。左、右是合入相对父版的耗时比，末四列是同一实现右侧耗时除以左侧耗时。

| 行 | k | 宽度 | 左 | 右 | 父版 | 合入 | 单块 | 多块 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 2 | 19999 → 20000 | 1.36 | 0.71 | 1.00 | 0.53 | 1.00 | 1.00 |
| 81 | 2 | 4999 → 5000 | 0.88 | 1.25 | 1.00 | 1.43 | 1.00 | 0.99 |
| 4000 | 32 | 799 → 800 | 1.34 | 0.84 | 1.00 | 0.63 | 0.99 | 1.00 |

**81 行时，列数从 4999 到 5000，父版和固定路径几乎不变，自然分派耗时却增加约 43%。** 20 行时方向相反。紧邻条件下的反转点也会变化，只有 4000 行、宽 799 到 800、k 为 32 的一对在两种方式下都反转。相邻形状的数据随尺寸重建，强制路径对照使用各自完全相同的输入。

数据与方法　[fw_dispatch_borders](../experiments/merge/results/tables/fw_dispatch_borders.csv) · [fw_dispatch_adjacent](../experiments/merge/results/tables/fw_dispatch_adjacent.csv) · [fw_dispatch_nodes.py](../experiments/merge/fw_dispatch_nodes.py)

---

<a id="branch-k"></a>

## 固定每一个输入值，只改要取的个数

每个进程内，#78409 的 61 个矩阵各测 3 到 6 个 k。每组验证源张量散列、行列数和合入路径相同。两向指组内存在确认收益与确认回归。首尾指最小 k 回归、最大 k 加速。单块与多块列分别统计固定路径后的两向组数。这里按矩阵分组，不能用上一页的相邻对数当分母。

| 方式 | 矩阵 | 两向 | 同时界 | 首尾 | 副本 | 固定单块 | 固定多块 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 单次 | 61 | 34 | 33 | 34 | 33 | 32 | 35 |
| 紧邻 | 61 | 41 | 40 | 40 | 41 | 39 | 42 |

### 4096 × 1024，单次测量，三列比值都以该行父版为分母

| k | 父版 μs | 合入 μs | 合入比 | 单块比 | 多块比 | 合入增时 μs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 53.2 | 217.1 | 4.08 | 7.31 | 4.08 | +163.8 |
| 8 | 118.8 | 218.1 | 1.84 | 3.33 | 1.84 | +100.4 |
| 16 | 171.0 | 220.2 | 1.29 | 2.32 | 1.28 | +49.2 |
| 32 | 292.9 | 223.2 | 0.76 | 1.38 | 0.76 | −69.6 |
| 64 | 414.7 | 235.5 | 0.57 | 1.01 | 0.57 | −179.2 |
| 128 | 706.6 | 241.7 | 0.34 | 0.61 | 0.34 | −465.9 |

**k 从 16 改到 32，始终使用同一多块策略，合入从回归转为收益。** 父版在该范围用时增长更快。只切换单块和多块，在 83 个单次重现点里仅能消除 4 个，另有 77 个仍确认回归。测试该算子时应单独记录 k，即使所有输入形状都没变。

数据与方法　[fw_dispatch_k](../experiments/merge/results/tables/fw_dispatch_k.csv) · [fw_dispatch_inputs](../experiments/merge/results/tables/fw_dispatch_inputs.csv) · [fw_dispatch_effects](../experiments/merge/results/tables/fw_dispatch_effects.csv) · [fw_dispatch_pairs.py](../experiments/merge/fw_dispatch_pairs.py)

---

<a id="vtrace-controls"></a>

## 固定形状和仿射参数，换成实际激活

每种形状只取预定的第一处。换值从合成输入到实际激活，分别固定批量 1 或 16。换批量用同一模型位置的真实输入，从一张图变成含它的 16 张。后者也改变内容。对照中不动归一化权重。

| 算子 | 模式 | 比较 | 计划 | 可比 | 左慢 | 右慢 | 反转 | 严 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 归一化 | 单次 | 换值 ×1 | 720 | 714 | 49 | 49 | 0 | 0 |
| 归一化 | 单次 | 换值 ×16 | 720 | 711 | 52 | 51 | 0 | 0 |
| 归一化 | 单次 | 换批量 | 720 | 711 | 47 | 51 | 5 | 3 |
| 归一化 | 重复 | 换值 ×1 | 720 | 714 | 28 | 25 | 0 | 0 |
| 归一化 | 重复 | 换值 ×16 | 720 | 709 | 33 | 33 | 0 | 0 |
| 归一化 | 重复 | 换批量 | 720 | 710 | 23 | 33 | 1 | 0 |
| 概率 | 单次 | 换值 ×1 | 528 | 528 | 2 | 2 | 0 | 0 |
| 概率 | 单次 | 换值 ×16 | 528 | 528 | 14 | 14 | 0 | 0 |
| 概率 | 单次 | 换批量 | 528 | 528 | 2 | 14 | 0 | 0 |
| 概率 | 重复 | 换值 ×1 | 528 | 528 | 6 | 7 | 0 | 0 |
| 概率 | 重复 | 换值 ×16 | 528 | 528 | 14 | 14 | 0 | 0 |
| 概率 | 重复 | 换批量 | 528 | 528 | 7 | 14 | 0 | 0 |

慢为可比配对中各自的确认回归。反转要求一侧确认回归、另一侧确认加速。严列要求两侧都通过同时界。未观察到反转也不能排除更小的影响，尤其当两边都未越过确认门槛时。

单次回放下，换值没有观察到反转。改变批量的 5 对反转都来自 OneFlow #6842，3 对在同时界下仍成立。该改动未通过原开发门槛。

数据与方法　[VTRACE.md](../experiments/merge/VTRACE.md) · [vtrace_matched](../experiments/merge/results/tables/vtrace_matched.csv) · [vtrace_cases](../experiments/merge/results/tables/vtrace_cases.csv)

---

<a id="vtrace-values"></a>

## 未见反转时，能给影响大小划出界限吗？

在每个计时块内比较真实激活与合成输入，分别对父版、合并版和新旧耗时比计算。比值为 1 表示没有变化。以 ×1.10 为例，降要求上界低于 1/1.10，升要求下界高于 1.10，界内要求所有区间严格包含在两者之间。

| 模式 | 目标 | 倍数 | 降 | 升 | 界内 | 未定 | 缺或漂 | 严界内 | 严升降 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 单次 | 父版 | ×1.10 | 0 | 0 | 2181 | 300 | 15 | 1727 | 0 |
| 单次 | 合并 | ×1.10 | 0 | 0 | 2266 | 215 | 15 | 1772 | 0 |
| 单次 | 新旧比 | ×1.05 | 0 | 0 | 1133 | 1348 | 15 | 601 | 0 |
| 单次 | 新旧比 | ×1.10 | 0 | 0 | 2021 | 460 | 15 | 1067 | 0 |
| 单次 | 新旧比 | ×1.20 | 0 | 0 | 2468 | 13 | 15 | 2076 | 0 |
| 重复 | 父版 | ×1.10 | 0 | 0 | 2132 | 347 | 17 | 1323 | 0 |
| 重复 | 合并 | ×1.10 | 0 | 0 | 2238 | 241 | 17 | 1383 | 0 |
| 重复 | 新旧比 | ×1.05 | 0 | 3 | 1004 | 1472 | 17 | 427 | 0 |
| 重复 | 新旧比 | ×1.10 | 0 | 0 | 1749 | 730 | 17 | 851 | 0 |
| 重复 | 新旧比 | ×1.20 | 0 | 0 | 2476 | 3 | 17 | 1864 | 0 |

每行 2,496 对，覆盖两种精度和两种批量。用两个复测进程和两份父版分别检查。严列使用每侧第 3 个次序统计量，校正所有配对、两种模式和五种对比。对改动效果的判断取决于第三种比较。

单次回放时，2,021 对新旧比的变化在 ×1.10 以内，460 对未定，15 对无效。临界值按计时记录精度交叉相乘，恰在界上算未定。这项分析在首轮开始后加入。仅覆盖预选的代表位置。两类输入的权重、形状及启动相同，但各自有单独的对齐缓冲区，不能完全排除地址影响。

数据与方法　[VTRACE_PAIRS.md](../experiments/merge/VTRACE_PAIRS.md) · [vtrace_pair_inputs](../experiments/merge/results/tables/vtrace_pair_inputs.csv) · [vtrace_pair_estimates](../experiments/merge/results/tables/vtrace_pair_estimates.csv) · [vtrace_pair_summary](../experiments/merge/results/tables/vtrace_pair_summary.csv)

---

<a id="swin-roles"></a>

## 为什么同形状的首次调用会漏掉回归？

回看八个 Swin 模型的 144 个 Softmax 调用。49 个会给部分分数加 −100，屏蔽移位后跨界的注意力。另有 49 个形状相同的前一位置和 46 个其他普通位置。**按形状在整个分类器清单上取第一次，49 个加掩码的位置全都没有入选。**

![Swin-B 输入 384 像素，第三阶段共 18 个块。取单次图回放。点为两轮比值中位数的均值，竖线为两轮与两份父版的区间外界。虚线是回归门槛。](merge/figures/swin-alternation.svg)

| 改动 | 移位 | 慢 | 严 | 前一 | 慢 | 严 | 其他 | 慢 | 严 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| #30217 | 98 | 56 | 25 | 98 | 0 | 0 | 92 | 0 | 0 |
| #31821 | 98 | 18 | 3 | 98 | 2 | 2 | 92 | 0 | 0 |

合并两种精度。八个 Softmax 改动中上表两项在这些模型发生回归。76 个慢点中 74 个带掩码。#30217 的 56 个慢点都在移位位置，#31821 有两个例外。层间还有权重和输入差异，先用这个事后观察提出问题，再单独干预掩码。

数据与方法　[VTRACE.md](../experiments/merge/VTRACE.md) · [vtrace_cases](../experiments/merge/results/tables/vtrace_cases.csv) · [vtrace_repeats](../experiments/merge/results/tables/vtrace_repeats.csv) · [shift_sites.csv](../experiments/merge/shift_sites.csv) · [SHIFT.md](../experiments/merge/SHIFT.md)

---

<a id="swin-repeat"></a>

## 换三张图片重测，原生得分还能触发回归吗？

保留上一批的八个 Swin。用三张不同的新图，每轮取一张，每个改动均跑全部 144 个位置。旧版、重复旧版和新版分别重放。图像特征、模型路径和实际注意力输入取自对应模型和精度。此表仅用原生得分。

| PR | 精 | 图 | 错 | 漂 | 快 | 慢 | 加绝对 | 移 | 前 | 余 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30217 | 半 | 单次 | 0 | 0 | 0 | 28 | 28 | 28 | 0 | 0 |
| 30217 | 半 | 重复 | 0 | 0 | 0 | 33 | 33 | 33 | 0 | 0 |
| 30217 | 单 | 单次 | 0 | 0 | 0 | 25 | 25 | 25 | 0 | 0 |
| 30217 | 单 | 重复 | 0 | 0 | 0 | 30 | 30 | 30 | 0 | 0 |
| 31821 | 半 | 单次 | 0 | 0 | 16 | 13 | 13 | 12 | 1 | 0 |
| 31821 | 半 | 重复 | 0 | 0 | 5 | 16 | 16 | 12 | 4 | 0 |
| 31821 | 单 | 单次 | 0 | 0 | 7 | 9 | 9 | 8 | 1 | 0 |
| 31821 | 单 | 重复 | 0 | 0 | 6 | 16 | 16 | 11 | 5 | 0 |
| 38602 | 半 | 单次 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 38602 | 半 | 重复 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 38602 | 单 | 单次 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 38602 | 单 | 重复 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4058 | 半 | 单次 | 0 | 0 | 121 | 0 | 0 | 0 | 0 | 0 |
| 4058 | 半 | 重复 | 0 | 0 | 130 | 0 | 0 | 0 | 0 | 0 |
| 4058 | 单 | 单次 | 0 | 0 | 102 | 0 | 0 | 0 | 0 | 0 |
| 4058 | 单 | 重复 | 0 | 0 | 133 | 0 | 0 | 0 | 0 | 0 |

精度为 FP16 或 FP32。错为数值无效，漂为重复旧版不稳定。快要求两轮复测在两份旧版下均快逾 1.10 倍，慢要求增时逾 20%。加绝对另需增加逾 2 µs。移、前、余是 49 个移位、49 个前一、46 个剩余位置各自确认慢的数量。

先前的慢点集中在 Paddle #30217 与 #31821，另加入 Paddle #38602 和 OneFlow #4058。前两项参与了问题的提出。不能把新图像当作新的 PR。

数据与方法　[SHIFT.md](../experiments/merge/SHIFT.md) · [shift_sites.csv](../experiments/merge/shift_sites.csv) · [shift_native](../experiments/merge/results/tables/shift_native.csv) · [shift_cases](../experiments/merge/results/tables/shift_cases.csv) · [shift_checks](../experiments/merge/results/tables/shift_checks.csv)

---

<a id="swin-penalty"></a>

## 掩码位置不变，只把扣分从 64 改为 100

采集真实加法前的分数和掩码，保持全部输入输出地址和计算图实例不变。在 49 个移位位置改扣分，在另 49 个普通位置借用相邻掩码。分数写入不计时。下表只看单次图回放，精度为半精度或单精度。

| PR | 位置 | 精 | 慢100 | 慢64 | 增 | 严 | 降 | 内 | 同值 | 同且增 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30217 | 掩码 | 半 | 28 | 4 | 17 | 9 | 0 | 2 | 49 | 17 |
| 30217 | 掩码 | 单 | 25 | 2 | 12 | 4 | 0 | 2 | 0 | 0 |
| 30217 | 借用 | 半 | 29 | 5 | 27 | 8 | 0 | 4 | 49 | 27 |
| 30217 | 借用 | 单 | 22 | 3 | 10 | 7 | 0 | 4 | 0 | 0 |
| 31821 | 掩码 | 半 | 12 | 3 | 0 | 0 | 0 | 19 | 49 | 0 |
| 31821 | 掩码 | 单 | 8 | 1 | 0 | 0 | 0 | 14 | 0 | 0 |
| 31821 | 借用 | 半 | 12 | 3 | 0 | 0 | 0 | 16 | 49 | 0 |
| 31821 | 借用 | 单 | 11 | 1 | 1 | 0 | 0 | 17 | 0 | 0 |
| 38602 | 掩码 | 半 | 0 | 0 | 0 | 0 | 0 | 28 | 49 | 0 |
| 38602 | 掩码 | 单 | 0 | 0 | 0 | 0 | 0 | 24 | 0 | 0 |
| 38602 | 借用 | 半 | 0 | 0 | 0 | 0 | 0 | 31 | 49 | 0 |
| 38602 | 借用 | 单 | 0 | 0 | 0 | 0 | 0 | 22 | 0 | 0 |
| 4058 | 掩码 | 半 | 0 | 0 | 9 | 9 | 0 | 4 | 49 | 9 |
| 4058 | 掩码 | 单 | 0 | 0 | 9 | 9 | 0 | 5 | 0 | 0 |
| 4058 | 借用 | 半 | 0 | 0 | 10 | 10 | 0 | 6 | 49 | 10 |
| 4058 | 借用 | 单 | 0 | 0 | 10 | 9 | 0 | 8 | 0 | 0 |

慢列分别测试历史改动。增直接检验 100 下的新旧耗时比是否大于 64 下的 1.10 倍。严列对全部干预对比同时校正。降低于 1/1.10，内为区间严格在两界间。每行剩余项含未定、漂移、无效。

同值要求三轮的两个旧版、新版以及从 FP64 参照舍入的结果各自跨扣分完全相同，末列还要求确认增大。这里检验的是实验输入，不能直接修改其他网络的掩码。

数据与方法　[SHIFT.md](../experiments/merge/SHIFT.md) · [shift_counts](../experiments/merge/results/tables/shift_counts.csv) · [shift_cases](../experiments/merge/results/tables/shift_cases.csv) · [shift_changes](../experiments/merge/results/tables/shift_changes.csv) · [shift_paired](../experiments/merge/results/tables/shift_paired.csv)

---

<a id="swin-control"></a>

## 哪一版对扣分更敏感？

每行合并两种精度，共 98 个位置与精度的组合。除右侧两列外，都以 64 为起点，检验改到 100 的影响。升指配对区间下界均超过 1.10，分别在两个复测进程和两份父版中成立。

| PR | 图 | 位置 | 父升 | 新升 | 比升 | 严 | 未定 | 排 | 比升0 | 内160 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30217 | 单次 | 掩码 | 0 | 50 | 29 | 13 | 65 | 0 | 89 | 1 |
| 30217 | 单次 | 借用 | 0 | 51 | 37 | 15 | 53 | 0 | 89 | 2 |
| 30217 | 重复 | 掩码 | 0 | 68 | 26 | 16 | 67 | 0 | 90 | 0 |
| 30217 | 重复 | 借用 | 0 | 70 | 29 | 20 | 61 | 0 | 92 | 1 |
| 31821 | 单次 | 掩码 | 44 | 27 | 0 | 0 | 65 | 0 | 1 | 26 |
| 31821 | 单次 | 借用 | 50 | 36 | 1 | 0 | 64 | 0 | 5 | 26 |
| 31821 | 重复 | 掩码 | 63 | 34 | 0 | 0 | 60 | 0 | 0 | 29 |
| 31821 | 重复 | 借用 | 70 | 40 | 0 | 0 | 62 | 0 | 0 | 24 |
| 38602 | 单次 | 掩码 | 0 | 0 | 0 | 0 | 46 | 0 | 0 | 55 |
| 38602 | 单次 | 借用 | 0 | 0 | 0 | 0 | 45 | 0 | 0 | 51 |
| 38602 | 重复 | 掩码 | 0 | 0 | 0 | 0 | 53 | 0 | 0 | 43 |
| 38602 | 重复 | 借用 | 0 | 0 | 0 | 0 | 56 | 0 | 0 | 42 |
| 4058 | 单次 | 掩码 | 0 | 25 | 18 | 18 | 71 | 0 | 37 | 7 |
| 4058 | 单次 | 借用 | 0 | 29 | 20 | 19 | 64 | 0 | 43 | 7 |
| 4058 | 重复 | 掩码 | 0 | 25 | 19 | 18 | 73 | 0 | 56 | 2 |
| 4058 | 重复 | 借用 | 0 | 26 | 21 | 20 | 68 | 0 | 62 | 1 |

父和新看自身耗时，比升看两者相除后的相对效果。严是同时界下的比升。未定和排分别计入对比值的证据不足、漂移或无效。末两列改用 0 和 160 为分母，分别计升和界内。

对每次重放，单次先写 256 MiB，重复先执行一次同图。扣分为 0 会改变模型语义。借用掩码也只是控制实验。固定启动和地址仍不能从耗时确定具体指令的执行次数。

数据与方法　[shift_counts](../experiments/merge/results/tables/shift_counts.csv) · [shift_changes](../experiments/merge/results/tables/shift_changes.csv) · [shift_checks](../experiments/merge/results/tables/shift_checks.csv) · [shift_report.py](../experiments/merge/shift_report.py)

---

<a id="swin-sweep"></a>

## 同一位置连续改扣分，时间从哪里开始变？

Swin-B，输入 384 像素，位置 454。固定 9,216 行、每行 144 项，在掩码选定的 580,608 项上扣分。每轮一张图，每份实现和精度复用同一个计算图实例。横轴是扣分值。

![单次图回放。上图为两轮复测点估计的均值及区间外界，虚线为 1.20。下图按行减去最大值后，计算低于 FP32 最小正规数自然对数的比例。两种精度的点左右微移。](merge/figures/swin-penalty-curve.svg)

| PR | 精 | 0 | 32 | 64 | 88 | 100 | 160 | 256 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30217 | 半 | 1.04 | 1.08 | 1.15 | 1.62 | 1.52 | 1.22 | 1.19 |
| 30217 | 单 | 1.00 | 1.00 | 1.10 | 1.43 | 1.40 | 1.10 | 1.13 |
| 31821 | 半 | 1.14 | 1.14 | 1.19 | 1.33 | 1.28 | 1.13 | 1.13 |
| 31821 | 单 | 1.13 | 1.13 | 1.18 | 1.32 | 1.26 | 1.15 | 1.12 |

表为 27 档中的 7 档。扣分从 64 到 88 时两项改动的耗时比都上升，增到 160 时回落。下图占比仍高。输入中有多少分数低于参考线无法单独解释耗时。未采集硬件计数器。

数据与方法　[shift_cases](../experiments/merge/results/tables/shift_cases.csv) · [shift_checks](../experiments/merge/results/tables/shift_checks.csv) · [shift_design.py](../experiments/merge/shift_design.py) · [shift_observe.py](../experiments/merge/shift_observe.py)

---

<a id="swin-numerator"></a>

## 只改最终除法的分子，先检查改到了哪里

**探索性干预。** 看到扣分曲线后，另取三张图和两个合并版。固定 Swin-B 384 第 454 处的分数，9,216 行，每行 144 列。输入输出为 FP16，内部用 FP32。两种实现共用指数与行和的源代码。只在最后一步，对小于 2⁻³⁵ 的分子换入设备端标量，分母照旧。

| PR | 分数 | 有效 | 候选 | 标记 | 异 | 稳 | 倒数差 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30217 | 原始 100 | 3 | 1,741,824 | 1,741,824 | 0 | 3 | 84 |
| 30217 | 扣分 64 | 3 | 1,741,824 | 1,741,824 | 0 | 3 | 84 |
| 30217 | 扣分 160 | 3 | 1,741,824 | 1,741,824 | 0 | 3 | 84 |
| 30217 | 扣分 0 | 3 | 0 | 0 | 0 | 3 | 135 |
| 30217 | 全零分数 | 3 | 0 | 0 | 0 | 3 | 0 |
| 31821 | 原始 100 | 3 | 1,741,824 | 1,741,824 | 0 | 3 | 82 |
| 31821 | 扣分 64 | 3 | 1,741,824 | 1,741,824 | 0 | 3 | 82 |
| 31821 | 扣分 160 | 3 | 1,741,824 | 1,741,824 | 0 | 3 | 82 |
| 31821 | 扣分 0 | 3 | 0 | 0 | 0 | 3 | 136 |
| 31821 | 全零分数 | 3 | 0 | 0 | 0 | 3 | 0 |

有效和稳按三轮计。每轮用不计时的标量 1 标记受影响的位置。候选用 FP64 平移后的分数判定，标记为实测改动的输出位置，异为两者不一致的个数。位置数都跨三轮相加。

两个对照分别直接除、乘舍入的倒数。计时含保留原值、写零、17 个二的负整数次幂。正的替代值至多 2⁻⁶⁴，分母至少为 1。稳要求各实现内 19 种标量的结果完全相同。直接除在保留原值时还需逐值复现历史合并版。倒数差单列乘倒数与合并版不相同的元素数。

这里验证的是这些输入的半精度输出。换掉除法可能影响其他值，不能由此推断任意数据类型或模型都能接受这种改动。

数据与方法　[SOFT_ROUND.md](../experiments/merge/SOFT_ROUND.md) · [soft_round_checks](../experiments/merge/results/tables/soft_round_checks.csv) · [soft_round.py](../experiments/merge/soft_round.py) · [soft_round_build.py](../experiments/merge/soft_round_build.py)

---

<a id="swin-division"></a>

## 分母不变，在两张固定的图中分别注入同一小数

定义响应为把标量从 2⁻⁶⁴ 改为 2⁻¹⁴⁰ 的耗时比。比值之比以乘倒数的响应为分母。按同一计时块配对后取中位数，两轮独立复测的点估计取均值。字符取同时界，升为超过 1.10 倍，降为低于其倒数，内为严格在两界内，未为未定，漂为旧版漂移。

| PR | 分数 | 单次除 | 乘 | 比 | 重复除 | 乘 | 比 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30217 | 原始 100 | 1.40升 | 1.00内 | 1.40升 | 1.35升 | 1.00未 | 1.34升 |
| 30217 | 扣分 64 | 1.43升 | 1.00内 | 1.43升 | 1.35升 | 1.00内 | 1.36升 |
| 30217 | 扣分 160 | 1.43升 | 1.00内 | 1.45升 | 1.36升 | 1.00内 | 1.33升 |
| 30217 | 扣分 0 | 1.00内 | 1.00内 | 1.00内 | 1.00内 | 1.00内 | 1.00未 |
| 30217 | 全零分数 | 1.00内 | 1.00内 | 1.00内 | 1.00未 | 1.00未 | 1.00未 |
| 31821 | 原始 100 | 2.00升 | 1.00内 | 2.00升 | 2.04升 | 1.00未 | 2.02升 |
| 31821 | 扣分 64 | 2.00升 | 1.00内 | 2.00升 | 2.04升 | 1.00未 | 2.07升 |
| 31821 | 扣分 160 | 2.00升 | 1.00内 | 2.00升 | 1.97升 | 1.00未 | 1.93升 |
| 31821 | 扣分 0 | 1.53升 | 1.00内 | 1.53升 | 1.50升 | 1.00未 | 1.50升 |
| 31821 | 全零分数 | 1.53升 | 1.00内 | 1.53升 | 1.50升 | 1.00未 | 1.57升 |

原始分数下，单次图回放时，#30217 和 #31821 的直接除分别变为 1.40 和 2.00 倍。两种乘倒数对照均在界内。重复回放时，乘倒数在更宽的同时界下未定，两个比值之比依然超过 1.10 倍。

| PR | 图 | 父 | 合并 | 除 64 | 除 140 | 乘 64 | 乘 140 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30217 | 单次 | 13.3 | 20.5 | 15.4 | 21.5 | 14.3 | 14.3 |
| 30217 | 重复 | 14.8 | 19.5 | 15.4 | 20.5 | 15.4 | 15.4 |
| 31821 | 单次 | 20.5 | 26.6 | 15.4 | 30.7 | 13.3 | 13.8 |
| 31821 | 重复 | 19.5 | 25.6 | 14.3 | 29.2 | 14.8 | 14.8 |

第二张表单位为微秒，取原始分数。父与合并保留历史计算。除、乘两组列名的数字是指数的绝对值。地址、输入和分母在每张图内固定。每种标量都从设备读取，写入在计时之前。

数据与方法　[soft_round_effects](../experiments/merge/results/tables/soft_round_effects.csv) · [soft_round_runs](../experiments/merge/results/tables/soft_round_runs.csv) · [soft_round_checks](../experiments/merge/results/tables/soft_round_checks.csv) · [SOFT_ROUND.md](../experiments/merge/SOFT_ROUND.md)

---

<a id="swin-exp"></a>

## 耗时在分子变成次正规数之前就已经上升

原始分数上，替代分子从 2⁻⁶⁴ 缩到 2⁻¹¹² 后，直接除的时间已分别增至 1.20 和 1.40 倍。把变化简单归因于分子越过 FP32 最小正规数，解释不了这么早出现的差异。

![单次图回放，取三轮中的两轮复测。竖线为同时区间的外界。#30217 乘倒数的中位比也在 1.00 附近，为避免重叠省略。连线只连接实测点。](merge/figures/swin-late-division.svg)

| PR | 分数 | 保留 | 零 | 100 | 112 | 126 | 127 | 140 | 149 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30217 | 原始 100 | 1.40 | 1.13 | 1.00 | 1.20 | 1.33 | 1.40 | 1.40 | 1.33 |
| 30217 | 全零分数 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 31821 | 原始 100 | 1.80 | 1.33 | 1.00 | 1.40 | 1.73 | 2.00 | 2.00 | 1.87 |
| 31821 | 全零分数 | 1.13 | 1.13 | 1.00 | 1.20 | 1.37 | 1.53 | 1.53 | 1.40 |

表中只列直接除。未改写分子时，原始分数下两项仍比换成 2⁻⁶⁴ 慢。#31821 在全零分数上也响应，尽管没有命中有效列。这个反例促成了下一组分列干预。

数据与方法　[soft_round_runs](../experiments/merge/results/tables/soft_round_runs.csv) · [soft_round_effects](../experiments/merge/results/tables/soft_round_effects.csv) · [soft_round_design.py](../experiments/merge/soft_round_design.py) · [SOFT_ROUND.md](../experiments/merge/SOFT_ROUND.md)

---

<a id="swin-static"></a>

## 机器码中确实有一条可以绕过调用的路径

同一 A100 编译目标上，按实测函数名提取 6 份指令清单。逐一比对构建时记录的摘要。单位是二进制内出现的位置数。总行数含所有列出的指令，指数和倒数分别数 MUFU.EX2 与 MUFU.RCP。

| PR | 程序 | 总行数 | 指数 | 倒数 | CALL | FCHK | 可绕过 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30217 | 合并 | 440 | 8 | 9 | 8 | 8 | 8 |
| 30217 | 直接除 | 456 | 8 | 9 | 8 | 8 | 8 |
| 30217 | 乘倒数 | 328 | 8 | 5 | 1 | 0 | 0 |
| 31821 | 合并 | 392 | 8 | 9 | 8 | 8 | 8 |
| 31821 | 直接除 | 536 | 8 | 17 | 16 | 16 | 16 |
| 31821 | 乘倒数 | 296 | 8 | 5 | 1 | 0 | 0 |

查看 FCHK 写出的谓词。若后续的条件分支在谓词为假时跳过一条 CALL，且其间没有其他谓词写入或转移，记为一处可绕过。下表列出每个程序第一处匹配的十六进制偏移。

| PR | 程序 | 检查 | 谓词 | 分支 | 调用 | 跳到 | 调用目标 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30217 | 合并 | 0xac0 | P0 | 0xb20 | 0xb40 | 0xb60 | 0x1400 |
| 30217 | 直接除 | 0xb50 | P0 | 0xb80 | 0xba0 | 0xbb0 | 0x1530 |
| 31821 | 合并 | 0x9b0 | P0 | 0xa30 | 0xa60 | 0xa80 | 0x1160 |
| 31821 | 直接除 | 0xa20 | P0 | 0xa80 | 0xaa0 | 0xac0 | 0x1a70 |

两个历史合并版各有 8 处。加入替换逻辑后，#31821 直接除版本有 16 处，不能按合并版的成本解读。乘倒数仍各有 1 条 CALL，但没有这一模式。不同程序的布局和调度也可能变化。

静态清单只能核实路径存在。固定图下改变标量可以检验运行时间对分子的敏感性。没有采集硬件计数器，无法据此报告动态分支频次、线程分歧率或一条指令的耗时。

数据与方法　[ROUND_LISTING.md](../experiments/merge/ROUND_LISTING.md) · [soft_round_static](../experiments/merge/results/tables/soft_round_static.csv) · [soft_round_branches](../experiments/merge/results/tables/soft_round_branches.csv) · [round_listing.py](../experiments/merge/round_listing.py)

---

<a id="swin-columns"></a>

## 没有写回的 112 列，也会改变耗时吗？

上一轮全零分数的反应促使我们改用两个独立参数。在原来的最后一步按列号 144 分开，左侧管有效列，右侧管补齐列。其他条件保持不动。图中顺序来自历史源码，不能仅凭它断言设备实际执行了哪些指令。

![#31821 的这个向量实例每轮覆盖 128 列。真实输入共 9,216 行，补齐列在指数运算前对应负无穷。](merge/figures/swin-hidden-columns.svg)

| 分数 | 通过 | 左侧标记 | 右侧标记 | 左侧偏差 | 倒数差 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 原始 100 | 6 | 580,608 | 1,032,192 | 0 | 143 |
| 扣分 64 | 6 | 580,608 | 1,032,192 | 0 | 143 |
| 扣分 160 | 6 | 580,608 | 1,032,192 | 0 | 143 |
| 扣分 0 | 6 | 0 | 1,032,192 | 0 | 222 |
| 全零分数 | 6 | 0 | 1,032,192 | 0 | 0 |

每种分数跨两个 PR 和三张另取的新图。先在 144 列验证右侧标记不改变任何输出，再把同一行显式补成 256 列，用同一内核使标记可见。左右列为每次标出的元素数。偏差与倒数差为六次合计。只对 144 列计时。

16 种参数组合在各自算术实现内都输出相同。补齐检查核实了位置映射，未读取短行内的临时寄存器。

数据与方法　[SOFT_PAD.md](../experiments/merge/SOFT_PAD.md) · [soft_pad_checks](../experiments/merge/results/tables/soft_pad_checks.csv) · [soft_pad_build.py](../experiments/merge/soft_pad_build.py) · [soft_pad.py](../experiments/merge/soft_pad.py)

---

<a id="swin-unwritten"></a>

## 全零输入下，额外时间出现在不写回的一侧

两侧均以 2⁻⁶⁴ 为起点。只把满足条件的左侧、右侧或两侧分子改成 2⁻¹⁴⁰。下表为直接除、单次回放的配对耗时比和同时区间。交互为两侧都改的效应除以两个单独效应之积，按块计算。

| PR | 分数 | 只改有效 | 只改补齐 | 都改 | 交互 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 30217 | 原始 100 | 1.47 [1.38, 1.47] | 1.00 [0.94, 1.07] | 1.47 | 1.00 |
| 30217 | 扣分 64 | 1.43 [1.38, 1.47] | 1.00 [0.94, 1.07] | 1.47 | 1.00 |
| 30217 | 扣分 160 | 1.47 [1.38, 1.47] | 1.00 [0.94, 1.07] | 1.43 | 1.00 |
| 30217 | 扣分 0 | 1.00 [0.94, 1.07] | 1.00 [0.94, 1.00] | 1.00 | 1.00 |
| 30217 | 全零分数 | 1.00 [0.94, 1.07] | 1.00 [0.94, 1.07] | 1.00 | 1.00 |
| 31821 | 原始 100 | 1.81 [1.75, 1.87] | 1.53 [1.44, 1.60] | 2.00 | 0.72 |
| 31821 | 扣分 64 | 1.81 [1.75, 1.87] | 1.52 [1.44, 1.60] | 1.97 | 0.73 |
| 31821 | 扣分 160 | 1.81 [1.69, 1.87] | 1.49 [1.44, 1.60] | 1.97 | 0.73 |
| 31821 | 扣分 0 | 1.00 [0.94, 1.07] | 1.52 [1.44, 1.60] | 1.52 | 1.00 |
| 31821 | 全零分数 | 1.00 [0.94, 1.07] | 1.52 [1.44, 1.53] | 1.52 | 1.00 |

全零输入上两项的有效列都没有命中。#31821 只动右侧后耗时仍增至 1.52 倍，而 #30217 在界内。原始分数下，#31821 两侧都有影响，但合起来的 2.00 倍小于两个比值的乘积。

| PR | 分数 | 除左 | 除右 | 都改 | 乘左 | 乘右 | 都改 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30217 | 原始 100 | 1.41升 | 1.00内 | 1.41升 | 1.00内 | 1.00未 | 1.00内 |
| 30217 | 全零分数 | 1.00内 | 1.00内 | 1.00内 | 1.00内 | 1.00内 | 1.00内 |
| 31821 | 原始 100 | 1.80升 | 1.53升 | 1.97升 | 1.00未 | 1.00未 | 1.00未 |
| 31821 | 全零分数 | 1.00内 | 1.53升 | 1.53升 | 1.00未 | 1.00未 | 1.00未 |

第二张表取重复回放，尾字为同时判定。升为超过 1.10 倍，内为严格在该界及其倒数之间，未为未定。乘倒数对照在单次回放的 80 个对比都在界内。每侧、每种组合使用同一张图和地址。同时界覆盖 2,000 个尾部事件。

数据与方法　[soft_pad_effects](../experiments/merge/results/tables/soft_pad_effects.csv) · [soft_pad_runs](../experiments/merge/results/tables/soft_pad_runs.csv) · [soft_pad_report.py](../experiments/merge/soft_pad_report.py) · [SOFT_PAD.md](../experiments/merge/SOFT_PAD.md)

---

<a id="swin-guard"></a>

## 直接把边界检查提前，能复现人工干预的效果吗？

只看 #31821。前三个比值以保留自然分子的直接除实现为分母，换成 2⁻⁶⁴ 的位置各不相同。最右列固定有效侧为 2⁻⁶⁴，对比补齐分子为 0 和 2⁻⁶⁴。字符为同时判定。降为低于 1/1.10。

| 图 | 分数 | 换有效 | 换补齐 | 都换 | 零 / 小数 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 单次 | 原始 100 | 0.64降 | 0.96内 | 0.56降 | 1.20升 |
| 单次 | 扣分 64 | 0.86降 | 0.90未 | 0.76降 | 1.16升 |
| 单次 | 扣分 160 | 0.86降 | 0.95内 | 0.76降 | 1.16升 |
| 单次 | 扣分 0 | 1.00内 | 0.86降 | 0.86降 | 1.19升 |
| 单次 | 全零分数 | 1.00内 | 0.86降 | 0.84降 | 1.16升 |
| 重复 | 原始 100 | 0.65降 | 0.96内 | 0.56降 | 1.17升 |
| 重复 | 扣分 64 | 0.85降 | 0.90降 | 0.75降 | 1.13升 |
| 重复 | 扣分 160 | 0.87降 | 0.95内 | 0.75降 | 1.13未 |
| 重复 | 扣分 0 | 1.00内 | 0.86降 | 0.86降 | 1.17升 |
| 重复 | 全零分数 | 1.00内 | 0.83降 | 0.83降 | 1.13升 |

| 图 | 分数 | 合并 | 提前 | 耗时比 | 同时区间 | 判定 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 单次 | 原始 100 | 26.6 | 25.6 | 0.962 | [0.93, 1.00] | 内 |
| 单次 | 扣分 64 | 19.5 | 17.4 | 0.895 | [0.85, 0.94] | 未 |
| 单次 | 扣分 160 | 19.5 | 18.4 | 1.000 | [0.95, 1.00] | 内 |
| 单次 | 扣分 0 | 16.4 | 14.3 | 0.875 | [0.82, 0.93] | 未 |
| 单次 | 全零分数 | 16.4 | 14.3 | 0.875 | [0.82, 0.88] | 降 |
| 重复 | 原始 100 | 25.6 | 24.6 | 0.960 | [0.92, 1.00] | 内 |
| 重复 | 扣分 64 | 18.4 | 16.4 | 0.889 | [0.84, 0.94] | 未 |
| 重复 | 扣分 160 | 18.4 | 17.4 | 0.944 | [0.89, 1.00] | 未 |
| 重复 | 扣分 0 | 16.4 | 14.8 | 0.935 | [0.80, 1.00] | 未 |
| 重复 | 全零分数 | 15.4 | 14.8 | 0.933 | [0.80, 1.00] | 未 |

第二张表换回历史程序，只把向量写回条件提前到除法之前。单位为 μs。单次回放全零分数下，提前检查耗时为合并版的 0.875 倍。原始分数下比值为 0.962，区间在界内。人工改变分子与真实源码修改的效果不能互相替代。

数据与方法　[soft_pad_effects](../experiments/merge/results/tables/soft_pad_effects.csv) · [soft_pad_checks](../experiments/merge/results/tables/soft_pad_checks.csv) · [soft_pad_build.py](../experiments/merge/soft_pad_build.py)

---

<a id="swin-edit-sites"></a>

## 改动作用在什么宽度的真实调用上？

用每个模型真实输入下的 144 个位置，将三组修改直接与 #31821 合并版比较。中位比按可比较位置取中位数。快、慢、内用两个复测进程和两份合并版的同时区间。重复回放列出快和慢。

| 改法 | 行宽 | 数 | 中位比 | 快 | 慢 | 内 | 重比 | 快 | 慢 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 提前检查 | 49 | 66 | 1.00 | 0 | 0 | 4 | 1.00 | 0 | 0 |
| 提前检查 | 64 | 16 | 0.89 | 1 | 0 | 3 | 0.88 | 1 | 0 |
| 提前检查 | 144 | 24 | 0.88 | 8 | 0 | 9 | 0.87 | 9 | 0 |
| 提前检查 | 196 | 6 | 0.91 | 0 | 0 | 0 | 0.89 | 0 | 0 |
| 提前检查 | 256 | 32 | 1.00 | 0 | 0 | 26 | 1.00 | 0 | 0 |
| 提前检查 | 合计 | 144 | 1.00 | 9 | 0 | 42 | 1.00 | 10 | 0 |
| 乘倒数 | 49 | 66 | 1.00 | 8 | 0 | 0 | 1.00 | 10 | 0 |
| 乘倒数 | 64 | 16 | 0.84 | 8 | 0 | 0 | 0.88 | 10 | 0 |
| 乘倒数 | 144 | 24 | 0.72 | 22 | 0 | 0 | 0.65 | 24 | 0 |
| 乘倒数 | 196 | 6 | 0.84 | 0 | 0 | 0 | 0.89 | 1 | 0 |
| 乘倒数 | 256 | 32 | 0.92 | 4 | 0 | 4 | 0.90 | 4 | 0 |
| 乘倒数 | 合计 | 144 | 0.90 | 42 | 0 | 4 | 0.89 | 49 | 0 |
| 两项都改 | 49 | 66 | 1.00 | 10 | 0 | 0 | 1.00 | 8 | 0 |
| 两项都改 | 64 | 16 | 0.82 | 11 | 0 | 0 | 0.88 | 10 | 0 |
| 两项都改 | 144 | 24 | 0.72 | 22 | 0 | 0 | 0.65 | 23 | 0 |
| 两项都改 | 196 | 6 | 0.86 | 0 | 0 | 0 | 0.89 | 2 | 0 |
| 两项都改 | 256 | 32 | 0.92 | 4 | 0 | 2 | 0.90 | 4 | 0 |
| 两项都改 | 合计 | 144 | 0.90 | 47 | 0 | 2 | 0.89 | 47 | 0 |

快要求区间低于 1/1.10，慢高于 1.20，内严格在 1/1.10 和 1.10 之间。每轮 31 块，同时界用第 4、28 位。其余位置包括未定、漂移和数值不合格。没有更换输入、权重或归一化前的计算。

数据与方法　[soft_scope_counts](../experiments/merge/results/tables/soft_scope_counts.csv) · [soft_scope_sites](../experiments/merge/results/tables/soft_scope_sites.csv) · [soft_scope_runs](../experiments/merge/results/tables/soft_scope_runs.csv) · [SOFT_SCOPE.md](../experiments/merge/SOFT_SCOPE.md)

---

<a id="tails-fixed"></a>

## 只重排永远选不上的元素，TopK 耗时如何变？

预先指定 Paddle #40941，一行 32,768 个 FP32 分数，取最大的 32 项并排序。每个实现复用同一个图实例。输入地址、输出地址、直方图和正确答案的每一位都不变。最后 1,024 个分数保持原位，只调换之前各块的次序。父版和合并版耗时单位为 µs。

| 模式 | 块次序 | 插入 | 父版 | 合并 | 变化 | 判定 | 严 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 单次 | 升序 | 128 | 215.04 | 280.06 | +30.2% | 慢 | 慢 |
| 单次 | 降序 | 12 | 151.55 | 279.55 | +84.5% | 慢 | 慢 |
| 单次 | 乱序 | 44 / 20 | 159.74 | 279.55 | +75.5% | 慢 | 慢 |
| 单次 | 先升后降 | 72 | 183.30 | 279.55 | +52.5% | 慢 | 慢 |
| 重复 | 升序 | 128 | 182.78 | 269.82 | +47.3% | 慢 | 慢 |
| 重复 | 降序 | 12 | 112.13 | 269.82 | +140.2% | 慢 | 慢 |
| 重复 | 乱序 | 44 / 20 | 120.83 | 269.82 | +123.5% | 慢 | 慢 |
| 重复 | 先升后降 | 72 | 147.46 | 269.82 | +83.0% | 慢 | 慢 |

**两种次序下都变慢，幅度不同。** 单次重放时合并版约 280 µs。升序把父版从约 152 µs 拉长到 215 µs，所以相对增时较小。

插入指从源码推算的父版每线程初次扫描中成功更新候选表的次数。每隔 256 个位置取一值，最多留 5 项。下表在同一计时块内先取升序与降序之比，再比较新旧耗时比的变化。

| 模式 | 父升/降 | 新升/降 | 比值之比 | 区间 | 同时界 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 单次 | 1.42 | 1.00 | 0.706 | [0.702, 0.710] | [0.696, 0.719] |
| 重复 | 1.63 | 1.00 | 0.614 | [0.611, 0.616] | [0.607, 0.618] |

输入复制在计时之外。单次先写 256 MiB，重复则先执行同一图。升降仅指除末块外的块顺序，每组 256 个值仍随机打散。每轮使用新的组内次序。

数据与方法　[TAIL_ORDER.md](../experiments/merge/TAIL_ORDER.md) · [tail_order_variants](../experiments/merge/results/tables/tail_order_variants.csv) · [tail_order_order](../experiments/merge/results/tables/tail_order_order.csv) · [tail_order_checks](../experiments/merge/results/tables/tail_order_checks.csv)

---

<a id="tails-all"></a>

## 六项优化中，哪些会被落选元素的排列影响？

覆盖扩样里的全部 TopK 改动。四种行宽，13 个 k，单行有序输出。#78409 排除 k 为 1。合并版始终对比自己的父版。OneFlow #10009 只返回索引，其余为 Paddle。每种模式共 308 个设置。

| PR | 模式 | 设置 | 有效 | 慢 | 快 | 反转 | 严反转 | 乱序中 | 任一中 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10009 | 单次 | 52 | 52 | 0 | 20 | 0 | 0 | 0 | 0 |
| 10009 | 重复 | 52 | 52 | 0 | 20 | 0 | 0 | 0 | 0 |
| 21087 | 单次 | 52 | 52 | 5 | 3 | 0 | 0 | 5 | 5 |
| 21087 | 重复 | 52 | 52 | 5 | 3 | 0 | 0 | 5 | 5 |
| 30403 | 单次 | 52 | 52 | 0 | 0 | 0 | 0 | 0 | 0 |
| 30403 | 重复 | 52 | 52 | 0 | 0 | 0 | 0 | 0 | 0 |
| 40941 | 单次 | 52 | 52 | 44 | 6 | 0 | 0 | 43 | 44 |
| 40941 | 重复 | 52 | 52 | 44 | 6 | 0 | 0 | 44 | 44 |
| 45312 | 单次 | 52 | 52 | 16 | 34 | 0 | 0 | 14 | 16 |
| 45312 | 重复 | 52 | 52 | 20 | 35 | 5 | 5 | 17 | 20 |
| 78409 | 单次 | 48 | 48 | 0 | 48 | 0 | 0 | 0 | 0 |
| 78409 | 重复 | 48 | 48 | 1 | 46 | 0 | 0 | 0 | 1 |

**单次模式没有确认反转。重复模式有五个，均为 #45312。** 预先指定的 #40941 连同加密网格都没有确认反转。

慢或快要求至少一个顺序在两次复测、两份父版下都慢逾 20% 或加速逾 1.10 倍。反转要求同一设置同时满足两者。严列对全部 572 个设置、两种模式、两次复测、两侧与 23 个对比校正。

中指首轮报警且该顺序确认回归。乱序中只用一次随机块排列，任一中取四种的并集，测试量不同。不同 PR 可能共享历史代码。这里的设置未要求先通过开发输入。

数据与方法　[tail_order_grid.csv](../experiments/merge/tail_order_grid.csv) · [tail_order_effects](../experiments/merge/results/tables/tail_order_effects.csv) · [tail_order_totals](../experiments/merge/results/tables/tail_order_totals.csv) · [tail_order_design.py](../experiments/merge/tail_order_design.py)

---

<a id="tails-reversal"></a>

## 固定答案和执行路径，仍能看到快慢反转吗？

所有确认反转的设置都来自 Paddle #45312。此改动在原开发输入上未达到 1.10 倍门槛，只作机制研究。列出五个设置和对应的单次对照。各格是新旧耗时的百分比变化，每个顺序使用同一对实现。

| 列数 | k | 模式 | 升序 | 降序 | 乱序 | 先升后降 | 升 / 降 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 64 | 单次 | +36.5% | +2.1% | +17.2% | +19.8% | 慢 / 未定 |
| 8,192 | 64 | 重复 | +22.0% | −13.9% | +1.5% | +4.6% | 慢 / 快 |
| 131,072 | 4 | 单次 | −23.7% | +2.4% | +0.8% | −14.1% | 快 / 未定 |
| 131,072 | 4 | 重复 | −20.5% | +59.8% | +52.2% | +1.6% | 快 / 慢 |
| 131,072 | 5 | 单次 | −19.1% | +19.1% | +15.7% | −5.7% | 快 / 未定 |
| 131,072 | 5 | 重复 | −15.2% | +95.1% | +80.1% | +11.8% | 快 / 慢 |
| 262,144 | 4 | 单次 | −23.2% | +3.4% | +2.6% | −13.3% | 快 / 未定 |
| 262,144 | 4 | 重复 | −19.8% | +68.4% | +65.8% | +3.7% | 快 / 慢 |
| 262,144 | 5 | 单次 | −17.6% | +23.4% | +22.1% | −3.3% | 快 / 未定 |
| 262,144 | 5 | 重复 | −13.1% | +112.3% | +105.7% | +16.3% | 快 / 慢 |

| 重复时列数 | k | 父升/降 | 新升/降 | 比值之比 | 同时界 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 64 | 1.08 | 1.54 | 1.42 | [1.40, 1.44] |
| 131,072 | 4 | 2.66 | 1.32 | 0.50 | [0.49, 0.50] |
| 131,072 | 5 | 3.06 | 1.33 | 0.43 | [0.43, 0.44] |
| 262,144 | 4 | 2.79 | 1.33 | 0.48 | [0.46, 0.49] |
| 262,144 | 5 | 3.25 | 1.33 | 0.41 | [0.40, 0.42] |

例如 131,072 列取前四项，重复时升序使父版耗时增加到降序的 2.66 倍，新版只增加到 1.32 倍。8,192 列取前 64 项时方向相反。这些例子从结果中选出，五组均通过同时校正。

数据与方法　[tail_order_effects](../experiments/merge/results/tables/tail_order_effects.csv) · [tail_order_order](../experiments/merge/results/tables/tail_order_order.csv) · [tail_order_variants](../experiments/merge/results/tables/tail_order_variants.csv) · [framework_changes](../experiments/merge/results/tables/framework_changes.csv)

---

<a id="tails-control"></a>

## 父版和合并版对顺序同样敏感吗？

仅看 #40941 的单次图重放。一行覆盖 k 从 1 到 64 及 128、256。两行按原菜单。父升、新升表示升序比降序确认慢逾 10%。比降表示升序的新旧耗时比低于降序的 1/1.10。反转只比较升、降两组。

| 行 | 宽 | 数 | 稳 | 父升 | 新升 | 比降 | 反转 | 严 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8,192 | 66 | 66 | 39 | 0 | 39 | 0 | 0 |
| 1 | 32,768 | 66 | 66 | 64 | 0 | 64 | 0 | 0 |
| 1 | 131,072 | 66 | 66 | 65 | 0 | 65 | 0 | 0 |
| 1 | 262,144 | 66 | 66 | 65 | 0 | 65 | 0 | 0 |
| 2 | 8,192 | 13 | 13 | 8 | 8 | 0 | 0 | 0 |
| 2 | 32,768 | 13 | 13 | 11 | 11 | 0 | 0 | 0 |
| 2 | 131,072 | 13 | 13 | 12 | 12 | 0 | 0 | 0 |
| 2 | 262,144 | 13 | 13 | 12 | 12 | 0 | 0 | 0 |

| 行 | k | 父升/降 | 新升/降 | 升序改动 | 降序改动 | 升 / 降 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1.06 | 1.00 | +108.8% | +119.7% | 慢 / 慢 |
| 1 | 8 | 1.63 | 1.00 | +72.9% | +182.0% | 慢 / 慢 |
| 1 | 32 | 1.42 | 1.00 | +30.2% | +84.5% | 慢 / 慢 |
| 2 | 1 | 1.05 | 1.05 | 0.0% | 0.0% | 未定 / 未定 |
| 2 | 8 | 1.63 | 1.63 | 0.0% | 0.0% | 未定 / 未定 |
| 2 | 32 | 1.42 | 1.41 | −0.5% | 0.0% | 未定 / 未定 |

下表固定宽 32,768。新版单行走基数选择，双行不走该路径。改变行数也改变工作量，所以只在同一行数内比较两种排列。不能凭初次插入次数解释全部时间差。

数据与方法　[tail_order_order](../experiments/merge/results/tables/tail_order_order.csv) · [tail_order_effects](../experiments/merge/results/tables/tail_order_effects.csv) · [tail_order_totals](../experiments/merge/results/tables/tail_order_totals.csv) · [tail_order_check.py](../experiments/merge/tail_order_check.py)

---

<a id="tails-grid"></a>

## 落选元素的次序会影响哪些 k 的判断？

Paddle #40941，单次图回放。每组覆盖单行前 64 个整数 k。每个点对应一个新旧耗时比。纵轴和 k 均相同。只在同一列数和同一 k 下比较同一对输入。

![同一组分数的块升序和块降序，固定末块和所有选中值及索引。图中展示两轮复测点估计的均值，是否确认仍须查区间。](merge/figures/tail-order-curve.svg)

| 列数 | 均慢 | 仅升慢 | 仅降慢 | 均未确认慢 | 比降 | 严 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 21 | 0 | 6 | 37 | 39 | 30 |
| 32,768 | 40 | 0 | 24 | 0 | 63 | 63 |
| 131,072 | 64 | 0 | 0 | 0 | 63 | 63 |
| 262,144 | 64 | 0 | 0 | 0 | 63 | 63 |

前四列计数合计为 64。只在一种次序下确认回归时，另一种可以是加速或未定。比降另行检验两种次序下新旧耗时比的差距是否超过 1.10 倍。严列采用同时界。未列出的 k 为 128 和 256，前页统计包含两者。

数据与方法　[tail_order_effects](../experiments/merge/results/tables/tail_order_effects.csv) · [tail_order_order](../experiments/merge/results/tables/tail_order_order.csv) · [tail_order_variants](../experiments/merge/results/tables/tail_order_variants.csv)

---

<a id="topk-rank"></a>

## 同一行数据，声明为向量还是矩阵会影响结论吗？

Paddle #40941 合并三天后，[#41296](https://github.com/PaddlePaddle/Paddle/pull/41296) 为修复索引维数限制，将分支条件从单行改成一维。用修复后的同一个程序，固定地址、数据、排序要求和 k。对比 [N] 与 [1,N]。三维对照只在矩阵前补 1，用 [1,1,N]。

| 图 | 来源 | 数 | 慢 | 快 | 内 | 未 | 原慢 | 原快 | 三维内 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 单次 | 留出 | 10 | 2 | 6 | 1 | 1 | 2 | 6 | 10 |
| 单次 | 向量扩展 | 15 | 9 | 3 | 0 | 3 | 9 | 3 | 15 |
| 单次 | 矩阵来源 | 4 | 4 | 0 | 0 | 0 | 4 | 0 | 4 |
| 单次 | 词表 | 40 | 26 | 6 | 1 | 7 | 26 | 6 | 40 |
| 单次 | 全部 | 69 | 41 | 15 | 2 | 11 | 41 | 15 | 69 |
| 重复 | 留出 | 10 | 3 | 6 | 1 | 0 | 3 | 6 | 10 |
| 重复 | 向量扩展 | 15 | 9 | 3 | 1 | 2 | 9 | 3 | 15 |
| 重复 | 矩阵来源 | 4 | 4 | 0 | 0 | 0 | 4 | 0 | 4 |
| 重复 | 词表 | 40 | 31 | 5 | 1 | 3 | 31 | 5 | 40 |
| 重复 | 全部 | 69 | 47 | 14 | 3 | 5 | 47 | 14 | 69 |

| 图 | k | 矩阵 μs | 向量 μs | 向量比 | 原改动比 | 三维比 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 单次 | 1 | 239.1 | 893.4 | 3.733 | 3.729 | 0.998 |
| 单次 | 5000 | 26418.2 | 978.4 | 0.037 | 0.037 | 1.000 |
| 重复 | 1 | 112.6 | 860.2 | 7.641 | 7.645 | 1.000 |
| 重复 | 5000 | 26287.1 | 947.7 | 0.036 | 0.036 | 1.000 |

第二张表 N 为 104,903。向量比和三维比共用矩阵为分母。原改动比在向量上实测 #40941 与父版，未把修复前的矩阵交给受限分支。修复动机是正确性，未增加优化样本。

上表慢、快、内、未依次是向量确认变慢、变快、界内和未定。末三列按同时区间。69 个设置、两种图回放下，向量和原改动的同时判定逐项一致。三维对照全部在 1.10 倍界内。

数据与方法　[PD_RANK.md](../experiments/merge/PD_RANK.md) · [pd_rank_cases](../experiments/merge/results/tables/pd_rank_cases.csv) · [pd_rank_totals](../experiments/merge/results/tables/pd_rank_totals.csv) · [pd_rank_checks](../experiments/merge/results/tables/pd_rank_checks.csv)

---

<a id="topk-rank-k"></a>

## 保留公开输入的长度，只改取出元素的个数

[Paddle #40941](https://github.com/PaddlePaddle/Paddle/pull/40941) 展示了三个长度，均取前 5,000 个。每个长度都用独立打乱的 1 到 N，改变 k 时固定所有输入值。下表主列是修复后向量与矩阵之比。末列在单次回放中直接复测历史改动。

| 长度 N | 取 k | 单次与同时区间 | 重复与同时区间 | 原改动 |
| :--- | ---: | ---: | ---: | ---: |
| 104,903 | 1 | 3.733 [3.540, 3.969] | 7.641 [7.327, 7.955] | 3.729 |
| 104,903 | 8 | 2.332 [2.226, 2.434] | 3.384 [3.242, 3.526] | 2.330 |
| 104,903 | 32 | 2.107 [2.069, 2.148] | 2.888 [2.836, 2.943] | 2.109 |
| 104,903 | 256 | 0.979 [0.901, 1.060] | 1.093 [0.994, 1.191] | 0.979 |
| 104,903 | 5,000 | 0.037 [0.035, 0.039] | 0.036 [0.034, 0.038] | 0.037 |
| 133,725 | 1 | 3.645 [3.510, 3.755] | 7.604 [7.387, 7.816] | 3.658 |
| 133,725 | 8 | 2.615 [2.544, 2.695] | 3.884 [3.789, 3.973] | 2.619 |
| 133,725 | 32 | 2.233 [2.092, 2.378] | 3.140 [2.926, 3.358] | 2.236 |
| 133,725 | 256 | 1.068 [0.989, 1.146] | 1.214 [1.111, 1.318] | 1.068 |
| 133,725 | 5,000 | 0.041 [0.039, 0.043] | 0.040 [0.038, 0.041] | 0.041 |
| 136,480 | 1 | 3.400 [3.148, 3.669] | 7.043 [6.583, 7.504] | 3.391 |
| 136,480 | 8 | 2.558 [2.420, 2.694] | 3.799 [3.579, 4.024] | 2.560 |
| 136,480 | 32 | 2.348 [2.293, 2.406] | 3.312 [3.245, 3.370] | 2.347 |
| 136,480 | 256 | 0.888 [0.840, 0.936] | 0.984 [0.921, 1.048] | 0.887 |
| 136,480 | 5,000 | 0.042 [0.042, 0.042] | 0.041 [0.041, 0.041] | 0.042 |

三个长度重复同一个变化。公开的 k 下向量明显占优，改成 1、8 或 32 都转为变慢。k 为 256 时没有确认方向。长度上扩展到更多相近的词表，也无法代替对 k 的覆盖。

三轮分进程，每轮 31 块。单次在写入 256 MiB 后计一次，重复先执行一次同图。两个复测进程和两份矩阵的第 5、27 位取外界，校正含 69 个设置、两种回放、两轮确认、两端和五个对比。所有分数与有序索引精确一致。

数据与方法　[PD_RANK.md](../experiments/merge/PD_RANK.md) · [pd_rank_cases](../experiments/merge/results/tables/pd_rank_cases.csv) · [pd_rank_runs](../experiments/merge/results/tables/pd_rank_runs.csv) · [pd_rank_design.py](../experiments/merge/pd_rank_design.py)

---

<a id="topk-choices"></a>

## 反转消失后，两种顺序可能都变慢

仍取 131,072 个元素的前 4 个。把末块以外的分数块按升序或降序排列，答案不动。新一组输入中，父版耗时分别约为 376 和 141 μs。合并版在这两种顺序下分别约为父版的 0.795 和 1.60 倍。

![重复回放。每种顺序使用自己的父版时间。只恢复线程数后两边都慢。只恢复候选容量后两边都快。两项都恢复时仍保留合并版其余改动。](merge/figures/topk-choices.svg)

| 对照 | 升序比 | 降序比 | 升 / 降 | 同时区间 |
| :--- | ---: | ---: | ---: | ---: |
| 只恢复线程数 | 0.494 | 0.487 | 1.014 | [1.007, 1.021] |
| 只恢复容量 | 1.347 | 2.908 | 0.461 | [0.453, 0.472] |
| 两项均恢复 | 0.780 | 1.641 | 0.475 | [0.471, 0.479] |
| 两因素交互 | 0.852 | 0.866 | 0.984 | [0.962, 1.010] |

前三行按同一块取合并版所选实现除以对照。把容量从 5 缩到 1，升序耗时变成 1.35 倍，降序变成 2.91 倍。线程数从 256 增至 512 的收益相近。末行取容量 1 与容量 5 下线程数效应之比。

数据与方法　[TOPK_SWITCH.md](../experiments/merge/TOPK_SWITCH.md) · [topk_switch_versions](../experiments/merge/results/tables/topk_switch_versions.csv) · [topk_switch_contrasts](../experiments/merge/results/tables/topk_switch_contrasts.csv) · [topk_switch_paths](../experiments/merge/results/tables/topk_switch_paths.csv)

---

<a id="topk-replay"></a>

## 另取三组数值，五个反转复现了几个？

重复回放复现 4 个。原有 5 个之外再见 2 个，均为 k = 3。262,144 取 5 在单次回放中反转，重复回放升序的点估计 0.912 不足以确认加速。两种回放分别计算，不合并成独立改动。

| 图 | 组 | 数 | 反转 | 慢 | 线程 | 容量 | 都恢复 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 单次 | 已知 | 5 | 1 | 2 | 0 / 4 | 0 / 1 | 0 / 0 |
| 单次 | 其余 | 43 | 0 | 25 | 0 / 19 | 0 / 11 | 0 / 0 |
| 重复 | 已知 | 5 | 4 | 5 | 0 / 4 | 1 / 1 | 0 / 0 |
| 重复 | 其余 | 43 | 2 | 28 | 0 / 22 | 0 / 11 | 0 / 0 |

右侧三列是恢复指定参数后的反转数和至少一边变慢数。下表只列已知例及各自新增反转。快、慢、未按升序、降序依次给出相对父版的同时判定。两列比值为实际合并版。

| 图 | 长度 | k | 升序 | 降序 | 合并 | 线程 | 容量 | 两项 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 单次 | 8,192 | 64 | 1.357 | 1.015 | 慢未 | 快快 | 慢未 | 快快 |
| 单次 | 131,072 | 4 | 0.763 | 1.021 | 快未 | 慢慢 | 快快 | 未未 |
| 单次 | 131,072 | 5 | 0.810 | 1.197 | 快未 | 慢慢 | 快快 | 未未 |
| 单次 | 262,144 | 4 | 0.810 | 1.111 | 快未 | 慢慢 | 快快 | 未未 |
| 单次 | 262,144 | 5 | 0.858 | 1.302 | 快慢 | 慢慢 | 快快 | 未未 |
| 重复 | 8,192 | 64 | 1.212 | 0.856 | 慢快 | 快快 | 慢快 | 快快 |
| 重复 | 131,072 | 3 | 0.733 | 1.259 | 快慢 | 慢慢 | 快快 | 未未 |
| 重复 | 131,072 | 4 | 0.795 | 1.601 | 快慢 | 慢慢 | 快快 | 未未 |
| 重复 | 131,072 | 5 | 0.848 | 1.947 | 快慢 | 慢慢 | 快快 | 未未 |
| 重复 | 262,144 | 3 | 0.777 | 1.398 | 快慢 | 慢慢 | 快快 | 未未 |
| 重复 | 262,144 | 4 | 0.860 | 1.847 | 快慢 | 慢慢 | 快快 | 未未 |
| 重复 | 262,144 | 5 | 0.912 | 2.261 | 未慢 | 慢慢 | 快快 | 未未 |

只恢复容量后，仍反转的 8,192 取 64 原来就用容量 5，改动没有生效。两项都恢复时，全部 48 组都没有确认变慢，仍有未定项。#45312 没通过主开发门槛，单列为机制对照。

数据与方法　[TOPK_SWITCH.md](../experiments/merge/TOPK_SWITCH.md) · [topk_switch_paths](../experiments/merge/results/tables/topk_switch_paths.csv) · [topk_switch_totals](../experiments/merge/results/tables/topk_switch_totals.csv) · [topk_switch_checks](../experiments/merge/results/tables/topk_switch_checks.csv)

---

<a id="topk-refill"></a>

## 为什么候选容量的代价会随着 k 改变？

对两个较长输入固定 512 线程。取相同编译产物中容量 1 除以容量 5 的配对耗时，四列为一组，分别给出单次、重复的升序和降序。计时之外按合并版的候选列表逻辑在 CPU 重放。全部 216 组输入和有序答案均核对摘要。

| k | 再扫 | 131K 单升 | 降 | 重升 | 降 | 262K 单升 | 降 | 重升 | 降 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0.96 | 0.97 | 0.78 | 0.99 | 0.96 | 0.97 | 0.76 | 0.98 |
| 2 | 1 | 1.10 | 1.28 | 1.09 | 1.66 | 1.14 | 1.34 | 1.14 | 1.82 |
| 3 | 2 | 1.23 | 1.58 | 1.22 | 2.33 | 1.30 | 1.71 | 1.31 | 2.66 |
| 4 | 3 | 1.33 | 1.87 | 1.35 | 2.91 | 1.43 | 2.08 | 1.46 | 3.51 |
| 5 | 4 | 1.42 | 2.19 | 1.46 | 3.54 | 1.52 | 2.44 | 1.58 | 4.27 |
| 6 | 5 | 1.66 | 2.52 | 1.76 | 4.22 | 1.76 | 2.81 | 1.90 | 5.06 |
| 7 | 6 | 1.89 | 2.85 | 2.04 | 4.83 | 2.01 | 3.16 | 2.21 | 5.85 |
| 8 | 7 | 2.07 | 3.06 | 2.26 | 5.23 | 2.21 | 3.42 | 2.45 | 6.40 |
| 9 | 8 | 2.25 | 3.30 | 2.51 | 5.69 | 2.46 | 3.79 | 2.77 | 7.19 |

前 9 名都在最后 256 个元素里，分属不同线程。容量为 1 时，每输出一个元素，获胜线程就用新一遍扫描补位，最后一次除外。容量 5 在这组输入上无需补位。以 131,072 取 4 为例，每个线程初扫 256 个值。

| 顺序 | 容量 | 初扫每线程入表 | 再扫次数 | 再扫访问值数 |
| :--- | ---: | ---: | ---: | ---: |
| 升序 | 1 | 256 | 3 | 768 |
| 升序 | 5 | 256 | 0 | 0 |
| 降序 | 1 | 4 | 3 | 768 |
| 降序 | 5 | 6 | 0 | 0 |

降序时初扫入表次数较少，追加扫描的相对成本更显眼。但 k 为 1 时两边都不用补位，升序仍有差异。修改容量也会改变插入和编译后的控制流。这里是算法重放，不能据此推断设备访存次数。

数据与方法　[TOPK_STEPS.md](../experiments/merge/TOPK_STEPS.md) · [switch_steps.py](../experiments/merge/switch_steps.py) · [topk_switch_steps](../experiments/merge/results/tables/topk_switch_steps.csv) · [topk_switch_contrasts](../experiments/merge/results/tables/topk_switch_contrasts.csv)

---

<a id="bias-local"></a>

## 真实分类器会用到这些窄行吗？

[Paddle #72225](https://github.com/PaddlePaddle/Paddle/pull/72225) 改变了按索引取行的方式。从 27 个有公开权重的分类器逐次记录算子，16 个存在符合条件的连续单轴索引。264 个位置都取相对位置偏置，实际索引是 INT64。在两个历史实现中启用相同的已有类型实例。

| 场景 | 计时 | 替换 | 点数 | 回归 | 同时界 | 也超 2 µs | 收益 | 稳定 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 常驻 | 单次 | 合入 | 488 | 299 | 288 | 299 | 48 | 488 |
| 常驻 | 单次 | 网格干预 | 488 | 0 | 0 | 0 | 166 | 488 |
| 常驻 | 连续八次 | 合入 | 488 | 300 | 300 | 288 | 106 | 488 |
| 常驻 | 连续八次 | 网格干预 | 488 | 0 | 0 | 0 | 196 | 488 |
| 首填 | 单次 | 合入 | 40 | 17 | 11 | 17 | 0 | 40 |
| 首填 | 单次 | 网格干预 | 40 | 0 | 0 | 0 | 0 | 40 |
| 首填 | 连续八次 | 合入 | 40 | 28 | 26 | 16 | 0 | 40 |
| 首填 | 连续八次 | 网格干预 | 40 | 0 | 0 | 0 | 0 | 40 |

每点为一个调用位置和一种精度，覆盖 FP16 和 FP32。三进程各做 31 轮配对。确认回归要求后两个进程的两个旧版对照下界都超过 1.20，收益要求上界都低于 1 / 1.10。网格干预保留合入代码的主体，只改线程块分配。连续八次计每次均摊值。

**两个 TinyViT 首次填好缓存便不再调用。** 单测中首填有 17 个回归点，稳定前向中没有这些调用。其余 14 个分类器同一位置的表和索引不随图片变化。同一模型中的点彼此相关。

数据与方法　[BIAS.md](../experiments/merge/BIAS.md) · [vision_ops.csv](../experiments/merge/vision_ops.csv) · [bias_local_summary](../experiments/merge/results/tables/bias_local_summary.csv) · [bias_local_cases](../experiments/merge/results/tables/bias_local_cases.csv) · [GEOMETRY.md](../experiments/merge/GEOMETRY.md)

---

<a id="bias-sites"></a>

## 同一种表查找，在网络里重复多少次？

| 编号 | 模型 | 位置 | 形状 | 慢 16 | 慢 32 | Δ16 µs | Δ32 µs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| g02n | GCViT B | 31 | 4 | 12 | 12 | +24.6 | +25.6 |
| g02p | GCViT XXT | 12 | 4 | 6 | 6 | +30.7 | +36.9 |
| g04n | MaxxViTv2 B | 22 | 4 | 22 | 22 | +85.0 | +88.1 |
| g04p | MaxViT Pico | 22 | 4 | 22 | 22 | +88.1 | +90.1 |
| g06n | Swin B | 24 | 4 | 4 | 3 | +48.1 | +49.2 |
| g06p | Swin S3 T | 12 | 4 | 6 | 6 | +22.5 | +21.5 |
| g07n | SwinV2 B | 24 | 4 | 2 | 2 | −65.5 | −63.5 |
| g07p | SwinV2 T | 12 | 4 | 4 | 4 | −2.0 | +3.1 |
| g09n | TinyViT 21M | 10 | 3 | 1 | 0 | +16.4 | +14.3 |
| g09p | TinyViT 5M | 10 | 3 | 8 | 8 | +26.6 | +26.6 |
| g10n | ViT RelPos M | 12 | 1 | 0 | 0 | +13.3 | +23.6 |
| g10p | ViT SRelPos S | 1 | 1 | 0 | 0 | +2.0 | +2.0 |
| swin | Swin | 24 | 4 | 24 | 24 | +91.1 | +95.2 |
| swins | Swin S | 24 | 4 | 24 | 24 | +94.2 | +96.3 |
| swin2t | SwinV2 T | 12 | 4 | 12 | 12 | +49.2 | +48.1 |
| swint | Swin T | 12 | 4 | 12 | 12 | +47.1 | +45.1 |

每列“慢”给出对应精度下单次测量确认回归的位置数。Δ 将各位置的单测耗时差相加，正值表示合入版更慢。这个加法忽略了图内顺序和邻接算子。g09 两行只在缓存首填时成立。

数据与方法　[bias_local_summary](../experiments/merge/results/tables/bias_local_summary.csv) · [bias_local_cases](../experiments/merge/results/tables/bias_local_cases.csv) · [family_frame.csv](../experiments/merge/family_frame.csv)

---

<a id="bias-complete"></a>

## 把 244 个位置换掉，分类器前向会变慢吗？

在 14 个会持续查表的分类器上，比较 1 张和 16 张图片、FP16 和 FP32，共 56 个设置。用真实权重执行完整 CUDA 图，从设备上的图片到所有分类得分。分母是每个位置都换成历史父版。模型原生实现另列供参考。

| 方案 | 慢 | 快 | 界内 | 待定 | 漂移 | 最低 | 中位 | 最高 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 全换 | 11 | 1 | 39 | 4 | 1 | −1.72 | +0.31 | +3.08 |
| 仅第一处 | 0 | 0 | 54 | 1 | 1 | −0.33 | +0.04 | +0.62 |
| 其余位置 | 11 | 1 | 41 | 2 | 1 | −1.70 | +0.29 | +3.08 |
| 全换并改网格 | 0 | 6 | 45 | 4 | 1 | −3.28 | −0.13 | +0.10 |
| 模型原生 | 26 | 0 | 21 | 8 | 1 | +0.01 | +0.99 | +21.44 |

最后三列为稳定设置的整图耗时变化百分比。每进程 9 组图像，各跑 21 个配对块。后两个进程分别取第 2 和第 8 个有序值，用两个父版对照。只有四个区间都越过同一侧 1% 门槛，才判断方向。全在界内才算界内。任一重复父版中位数漂移达 1% 即单列。

| 全换 | 慢 | 快 | 界内 | 待定 | 漂移 | 首填慢 | 首填界内 | 首填漂移 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ±1% | 11 | 1 | 39 | 4 | 1 | 2 | 5 | 0 |
| ±2% | 4 | 0 | 50 | 1 | 1 | 0 | 7 | 0 |
| ±5% | 0 | 0 | 55 | 0 | 1 | 0 | 8 | 0 |

后三列是两个 TinyViT 的 8 个首次填充设置，建图前清空缓存。缓存已满的稳态前向没有目标调用。每个设置在两组各七个图上验证。3,456 个批次与图组的组合，计时前后的所有得分都与直接计算逐位一致。图像组跨模型复用，不另算独立样本。

数据与方法　[BIAS.md](../experiments/merge/BIAS.md) · [BIAS_PANELS.md](../experiments/merge/BIAS_PANELS.md) · [bias_full_checks](../experiments/merge/results/tables/bias_full_checks.csv) · [bias_full_graphs](../experiments/merge/results/tables/bias_full_graphs.csv) · [bias_full_summary](../experiments/merge/results/tables/bias_full_summary.csv) · [bias_full_outcomes](../experiments/merge/results/tables/bias_full_outcomes.csv)

---

<a id="bias-map"></a>

## 同一项 Gather 改动在每个模型上的结果

| 编号 | 分类器 | FP16 ×1 | FP16 ×16 | FP32 ×1 | FP32 ×16 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| g02n | GCViT B | +0.51 · | +0.13 · | +0.24 · | +0.01 · |
| g02p | GCViT XXT | +1.68 ↑ | +0.45 · | +0.84 · | +0.17 · |
| g04n | MaxxViTv2 B | +1.76 ↑ | +0.47 · | +0.42 · | +0.09 · |
| g04p | MaxViT Pico | +2.74 ↑ | +1.00 ? | +1.58 ↑ | +0.18 · |
| g06n | Swin B | +0.72 · | +0.12 · | +0.32 · | 0.00 · |
| g06p | Swin S3 T | +1.60 ↑ | +0.31 · | +0.70 ? | +0.12 · |
| g07n | SwinV2 B | −1.72 ↓ | −0.32 · | −0.58 · | −0.06 · |
| g07p | SwinV2 T | −0.10 · | −0.01 · | +0.02 · | −0.14 · |
| g09n | TinyViT 21M | +0.78 · | +0.09 · | +0.34 · | +0.08 · |
| g09p | TinyViT 5M | +2.26 ↑ | +0.88 ? | +1.54 ↑ | +0.55 · |
| g10n | ViT RelPos M | +0.78 · | +0.27 · | 漂移 | +0.02 · |
| g10p | ViT SRelPos S | −0.08 · | +0.03 · | +0.08 · | 0.00 · |
| swin | Swin | +2.84 ↑ | +0.68 · | +1.41 ? | +0.18 · |
| swins | Swin S | +3.08 ↑ | +0.91 · | +1.74 ↑ | +0.26 · |
| swin2t | SwinV2 T | +2.00 ↑ | +0.48 · | +1.08 ? | +0.12 · |
| swint | Swin T | +2.89 ↑ | +0.71 · | +1.62 ↑ | +0.26 · |

数字是全部替换后整图耗时变化的百分比，取两次确认进程各自中位数的平均。↑、↓ 分别表示确认慢、快。· 表示四个区间都在 ±1% 内，? 保留其余稳定点。g09 的两行仅测首次填充，缓存已满后没有查表调用。

数据与方法　[bias_full_summary](../experiments/merge/results/tables/bias_full_summary.csv) · [bias_full_runs](../experiments/merge/results/tables/bias_full_runs.csv) · [bias_full_requests](../experiments/merge/results/tables/bias_full_requests.csv)

---

<a id="bias-choice"></a>

## 单测决定哪些位置回退，能否挽回整图损失？

前一组实验已确定每个位置的分派。窄行回退只对宽度不超过 8 的行用父版。报警回退以首次单测慢逾 20% 为准，高频版只测两个最常见形状。最后一行只在首次单测至少 1.10 倍加速时换成合入版。网格干预在合入版上改变线程块分配。

**和全部用父版比较，覆盖 56 个稳态设置**

| 方案 | 慢 | 快 | 界内 | 待定 | 漂移 | 最低 | 中位 | 最高 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 全换并改网格 | 0 | 6 | 45 | 4 | 1 | −3.28 | −0.13 | +0.10 |
| 窄行回退 | 6 | 1 | 45 | 2 | 2 | −1.63 | +0.05 | +2.72 |
| 报警回退 | 0 | 1 | 53 | 0 | 2 | −1.76 | −0.01 | +0.69 |
| 高频报警回退 | 1 | 1 | 49 | 3 | 2 | −1.67 | +0.12 | +1.23 |
| 有收益才换 | 0 | 1 | 53 | 0 | 2 | −1.92 | −0.01 | +0.18 |

**和全部用合入版比较，同一批设置**

| 方案 | 慢 | 快 | 界内 | 待定 | 漂移 | 最低 | 中位 | 最高 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 全换并改网格 | 0 | 18 | 32 | 5 | 1 | −3.17 | −0.71 | −0.02 |
| 窄行回退 | 0 | 4 | 47 | 3 | 2 | −2.74 | −0.18 | +0.03 |
| 报警回退 | 0 | 11 | 38 | 5 | 2 | −3.04 | −0.26 | +0.11 |
| 高频报警回退 | 0 | 7 | 45 | 2 | 2 | −2.75 | −0.19 | +0.09 |
| 有收益才换 | 0 | 11 | 40 | 3 | 2 | −3.19 | −0.35 | +0.01 |

后三列单位为百分比，负数表示更快。第二张表的分母只有合入版，仍要求两个确认进程，使用同一组图里的重复父版作为漂移检查。比较策略时应留意有几项保持在父版的 ±1% 内。这个结果只适用于一项 PR。

数据与方法　[BIAS.md](../experiments/merge/BIAS.md) · [BIAS_PANELS.md](../experiments/merge/BIAS_PANELS.md) · [bias_full_graphs](../experiments/merge/results/tables/bias_full_graphs.csv) · [bias_full_outcomes](../experiments/merge/results/tables/bias_full_outcomes.csv) · [bias_full_summary](../experiments/merge/results/tables/bias_full_summary.csv)

---

<a id="bias-forecast"></a>

## 把孤立计时相加，能预测整图增幅吗？

用首个进程测得的孤立时间差乘调用次数，或者在每个位置测量再累加。以对应整图父版用时归一化，和随后确认进程中的实测增幅作比较。这里用到了整图基准时间，不能直接作为无整模测试的预测器。

| 调用 | 测法 | 合成 | 稳定 | 预测 | 实测 | 误差 | 绝对 | 平均绝对 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 常驻 | 单次 | 首处外推 | 55 | +0.70 | +0.31 | +0.24 | 0.25 | 0.44 |
| 常驻 | 单次 | 逐处累加 | 55 | +0.36 | +0.31 | +0.06 | 0.07 | 0.12 |
| 常驻 | 连续八次 | 首处外推 | 55 | +0.40 | +0.31 | −0.01 | 0.20 | 0.33 |
| 常驻 | 连续八次 | 逐处累加 | 55 | +0.13 | +0.31 | −0.22 | 0.22 | 0.31 |
| 首填 | 单次 | 首处外推 | 8 | +0.54 | +0.67 | +0.03 | 0.19 | 0.26 |
| 首填 | 单次 | 逐处累加 | 8 | +0.53 | +0.67 | −0.06 | 0.06 | 0.08 |
| 首填 | 连续八次 | 首处外推 | 8 | +0.57 | +0.67 | −0.05 | 0.16 | 0.17 |
| 首填 | 连续八次 | 逐处累加 | 8 | +0.50 | +0.67 | −0.13 | 0.13 | 0.17 |

预测和实测为各自的中位百分比。误差为每个设置预测减实测的中位数，绝对列为逐项取绝对值后的中位数，最后一列为绝对误差均值。三列单位均为百分点。

首填行的预测和实测都只针对缓存首次填充。两个 TinyViT 的后续前向中没有这次查表，不能把首填估计重复计入稳态每次前向。

数据与方法　[bias_local_cases](../experiments/merge/results/tables/bias_local_cases.csv) · [bias_full_forecasts](../experiments/merge/results/tables/bias_full_forecasts.csv) · [bias_full_summary](../experiments/merge/results/tables/bias_full_summary.csv) · [bias_full_graphs](../experiments/merge/results/tables/bias_full_graphs.csv)

---

<a id="gather-batches"></a>

## 查表输入完全相同，整模判定却随批量改变

Paddle #72225，在 14 个分类器、两种精度和两个批量上全换。列表为批量 1 确认慢逾 1% 的全部 11 组。批量 16 含相同首图。查表的输入、输出及调用次数都未变，10 组回到界内，MaxViT Pico 半精度未定。

![横轴为相对父版的百分比，误差线为两轮复测与两份父版的区间外界。右侧为每次整模前向的微秒增量。](merge/figures/gather-batches.svg)

**直接比较同组图像。** 在 11 组里，批量 1 的相对增幅都确认更高。但比较绝对增时，9 组的差值区间跨过零，另两组一高一低。Swin S 半精度分别增时 82.9 和 87.0 微秒，整模比例从 3.08% 降到 0.91%。

**局部测试的限制。** 对 10 对判定冲突的设置，任何只用不变信息且给出同一判断的规则，每对至少错一个。独立捕获另一组图得到相同 10 对，仍用相同图像。两组不能相加。门槛改为 2% 和 5% 后，冲突降至 4 对和 0 对。

数据与方法　[BIAS_BATCH.md](../experiments/merge/BIAS_BATCH.md) · [bias_batch_pairs](../experiments/merge/results/tables/bias_batch_pairs.csv) · [bias_batch_contrasts](../experiments/merge/results/tables/bias_batch_contrasts.csv) · [bias_full_requests](../experiments/merge/results/tables/bias_full_requests.csv)

---

<a id="gather-repair"></a>

## 避免了整模回归，有多少位置仍在使用改动？

Paddle #72225 的九个公开输入在原报告和本机均通过整组门槛，核心留出输入有 8 个回归。分类器另测同一对实现的 64 位索引模板。

| 方案 | 慢 | 快 | 界内 | 未定 | 漂移 | 胜合并 | 原快例 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 仅第一处 | 0 | 0 | 11 | 0 | 0 | — | 界内 |
| 其余位置 | 11 | 0 | 0 | 0 | 0 | — | 快 |
| 窄行回退 | 6 | 0 | 4 | 1 | 0 | 4 | 快 |
| 高频报警回退 | 1 | 0 | 7 | 3 | 0 | 7 | 快 |
| 报警回退 | 0 | 0 | 11 | 0 | 0 | 11 | 快 |
| 有收益才换 | 0 | 0 | 11 | 0 | 0 | 11 | 快 |
| 全换并改网格 | 0 | 1 | 10 | 0 | 0 | 11 | 快 |

取全换后确认变慢的 11 个设置。两套图都找到同样的 11 个。前五列和父版比较。胜合并是直接和合并版比，确认快逾 1% 的设置数。原快例指全换后唯一确认更快的设置，用各方案再与父版比。

| 方案 | 保留总数 | 慢处保留 | 有保留 | 全快 | 全慢 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 仅第一处 | 28 | 11 | 11 | 0 | 0 |
| 其余位置 | 460 | 187 | 11 | 1 | 11 |
| 窄行回退 | 304 | 108 | 9 | 1 | 6 |
| 高频报警回退 | 286 | 64 | 11 | 1 | 1 |
| 报警回退 | 188 | 12 | 2 | 1 | 0 |
| 有收益才换 | 48 | 0 | 0 | 1 | 0 |
| 全换并改网格 | 488 | 198 | 11 | 6 | 0 |

保留总数按 28 组模型与精度的 488 处统计，不重复算批量。慢处保留限上述 11 个设置共 198 处，有保留表示其中至少保留一处的设置数。末两列回到全部 56 个设置。

只换先测到 1.10 倍加速的位置，这 11 组会全部退回父版。按报警回退只留下 12 处。网格对照保留新核体，增加线程块，198 处全用修改后的版本。它是单独的代码干预，不能算作选点收益。

数据与方法　[bias_full_graphs](../experiments/merge/results/tables/bias_full_graphs.csv) · [bias_full_summary](../experiments/merge/results/tables/bias_full_summary.csv) · [bias_batch_pairs](../experiments/merge/results/tables/bias_batch_pairs.csv) · [fw_published_panels](../experiments/merge/results/tables/fw_published_panels.csv) · [GEOMETRY.md](../experiments/merge/GEOMETRY.md)

---

<a id="warper"></a>

## 替换下一词过滤器，影响能传到解码器吗？

在真实权重的五个模型里，替换 Transformers 4.55.4 的 TopKLogitsWarper 中唯一的 TopK。三项历史修改来自 Paddle。基准是各自的父版，另测原生 PyTorch。固定同一批分数，依次测算子、过滤器和截至过滤输出的完整前向。

| 改动 | 范围 | 可比 | 慢 | 快 | 界内 | 待定 | 漂移 | 中位 % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| #40941 | TopK | 120 | 62 | 8 | — | 50 | 0 | +34.09 |
| #40941 | 过滤器 | 120 | 62 | 8 | — | 50 | 0 | +32.86 |
| #40941 | 完整模型 | 120 | 56 | 7 | 28 | 28 | 1 | +1.61 |
| #45312 | TopK | 120 | 9 | 94 | — | 17 | 0 | −27.16 |
| #45312 | 过滤器 | 120 | 9 | 92 | — | 19 | 0 | −26.63 |
| #45312 | 完整模型 | 120 | 6 | 46 | 47 | 19 | 2 | −0.88 |
| #78409 | TopK | 108 | 0 | 108 | — | 0 | 0 | −65.73 |
| #78409 | 过滤器 | 108 | 0 | 108 | — | 0 | 0 | −63.57 |
| #78409 | 完整模型 | 108 | 0 | 56 | 33 | 17 | 2 | −1.36 |

120 个设置有 0 个未通过全部检查。#78409 不含 k=1。局部慢需增时超过 20%，快需加速超过 1.10 倍。完整模型用 ±1% 作为门槛，四个区间全部落在其内才算界内。中位列为各设置耗时变化百分比的中位数。

每进程 9 组文档，每组随机交错 15 个块，先在组内取配对比值中位数。两个确认进程分别取跨组第 2、8 个有序值，对历史父版和重复父版都作比较。三个 PR 共享代码历史，设置也共享文档。

数据与方法　[WARPER.md](../experiments/merge/WARPER.md) · [warper_checks](../experiments/merge/results/tables/warper_checks.csv) · [warper_totals](../experiments/merge/results/tables/warper_totals.csv) · [warper_effects](../experiments/merge/results/tables/warper_effects.csv) · [warper_documents.csv](../experiments/merge/warper_documents.csv)

---

<a id="warper-path"></a>

## 同一项 #40941，从预填转到逐词解码

| 模型 | 路径 | 点数 | 算慢 | 算 % | 滤慢 | 滤 % | 模慢 | 模 % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TinyLlama 1.1B | 预填 | 10 | 2 | +9.25 | 2 | +9.19 | 0 | +0.37 |
| TinyLlama 1.1B | 解码 | 10 | 2 | +8.92 | 2 | +8.96 | 1 | +1.15 |
| TinyLlama 1.1B | 双请求 | 10 | 0 | 0.00 | 0 | 0.00 | 0 | −0.07 |
| Qwen2.5 0.5B | 预填 | 10 | 9 | +88.24 | 9 | +86.69 | 9 | +6.75 |
| Qwen2.5 0.5B | 解码 | 10 | 9 | +87.26 | 9 | +85.60 | 10 | +12.23 |
| Qwen2.5 0.5B | 双请求 | 10 | 0 | 0.00 | 0 | 0.00 | 0 | −0.07 |
| Pythia 410M | 预填 | 10 | 5 | +29.79 | 5 | +28.56 | 6 | +1.98 |
| Pythia 410M | 解码 | 10 | 5 | +30.02 | 5 | +29.28 | 7 | +3.77 |
| SmolLM2 1.7B | 预填 | 10 | 6 | +31.89 | 6 | +31.04 | 0 | +0.56 |
| SmolLM2 1.7B | 解码 | 10 | 6 | +36.48 | 6 | +35.65 | 6 | +1.66 |
| Qwen2.5 3B | 预填 | 10 | 9 | +98.24 | 9 | +96.23 | 8 | +1.95 |
| Qwen2.5 3B | 解码 | 10 | 9 | +98.87 | 9 | +97.28 | 9 | +5.57 |

每行改变 k，取 1、2、8、16、20、32、50、64、128、256。算、滤、模分别指 TopK、过滤器、完整前向。“慢”统计确认回归的设置，百分比取各设置中位数。

预填使用 512 个词元，只在最后位置过滤。解码将前 511 个词元写入真实缓存，计一次末词前向。另在两个模型同时解码两条请求。每个设置用 27 组 LongBench 文档，分三进程。输入传输、构建解码前缀、抽样及服务排队均不在内。

数据与方法　[warper_assets.csv](../experiments/merge/warper_assets.csv) · [warper_effects](../experiments/merge/results/tables/warper_effects.csv) · [warper_checks](../experiments/merge/results/tables/warper_checks.csv) · [warper_documents.csv](../experiments/merge/warper_documents.csv)

---

<a id="warper-conditional"></a>

## 局部变慢的那些输入，整图是快是慢？

每一行只取指定局部测法得到同一方向的设置，右侧统计它们各自的完整前向结论。同一输入可以同时在算子和过滤器两行。两者不能相加。

| 改动 | 局部条件 | 点数 | 整图慢 | 快 | 界内 | 待定 | 漂移 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40941 | TopK慢 | 62 | 52 | 0 | 1 | 8 | 1 |
| 40941 | TopK快 | 8 | 0 | 7 | 0 | 1 | 0 |
| 40941 | 过滤器慢 | 62 | 52 | 0 | 1 | 8 | 1 |
| 40941 | 过滤器快 | 8 | 0 | 7 | 0 | 1 | 0 |
| 45312 | TopK慢 | 9 | 6 | 0 | 1 | 2 | 0 |
| 45312 | TopK快 | 94 | 0 | 46 | 30 | 17 | 1 |
| 45312 | 过滤器慢 | 9 | 6 | 0 | 1 | 2 | 0 |
| 45312 | 过滤器快 | 92 | 0 | 46 | 28 | 17 | 1 |
| 78409 | TopK慢 | 0 | 0 | 0 | 0 | 0 | 0 |
| 78409 | TopK快 | 108 | 0 | 56 | 33 | 17 | 2 |
| 78409 | 过滤器慢 | 0 | 0 | 0 | 0 | 0 | 0 |
| 78409 | 过滤器快 | 108 | 0 | 56 | 33 | 17 | 2 |

局部用真实 FP32 分数，图重放前写满 256 MiB。FP16 模型用连续预热的整图。分数逐项相同，调用上下文仍有差异。局部时间占比来自分开计时的比值，不保证可加。方向未决的设置保留。

数据与方法　[warper_effects](../experiments/merge/results/tables/warper_effects.csv) · [warper_totals](../experiments/merge/results/tables/warper_totals.csv) · [warper_decisions](../experiments/merge/results/tables/warper_decisions.csv)

---

<a id="warper-set"></a>

## 过滤器只取第 k 名的分数，需要完整排序吗？

Paddle #40941 的一项额外干预请求无序集合，取集合最小分数为阈值。k=1 时直接取值。算子列只计选择，过滤器和整图计入求最小值的成本。所有版本都屏蔽严格低于阈值的词元。一般要求返回有序索引的调用无法这样替换。

| 比较 | 范围 | 点数 | 慢 | 快 | 严慢 | 严快 | 中位 % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 排序对父版 | TopK | 120 | 62 | 8 | 56 | 8 | +34.09 |
| 排序对父版 | 过滤器 | 120 | 62 | 8 | 54 | 8 | +32.86 |
| 排序对父版 | 完整模型 | 120 | 56 | 7 | 53 | 7 | +1.61 |
| 集合对父版 | TopK | 120 | 48 | 13 | 46 | 9 | +19.03 |
| 集合对父版 | 过滤器 | 120 | 48 | 10 | 46 | 8 | +19.64 |
| 集合对父版 | 完整模型 | 120 | 48 | 8 | 45 | 8 | +1.24 |
| 集合对排序 | TopK | 120 | 0 | 43 | 0 | 30 | −7.10 |
| 集合对排序 | 过滤器 | 120 | 0 | 35 | 0 | 24 | −6.63 |
| 集合对排序 | 完整模型 | 120 | 0 | 11 | 0 | 9 | −0.41 |

严列要求两次复测中所有 18 组文档在相应对照下都越过门槛。集合对排序直接比较合入版的两种实现，只有一份分母。

在处理的 3,780 行分数中，732 行在门槛处分数并列，431 行保留超过 k 个词元。集合实现有 0 个文档组与原生 TopK 的索引集合不同。只统计全部通过的设置，最终过滤分数逐位相同。

数据与方法　[WARPER.md](../experiments/merge/WARPER.md) · [warper_sources.csv](../experiments/merge/warper_sources.csv) · [warper_totals](../experiments/merge/results/tables/warper_totals.csv) · [warper_ties](../experiments/merge/results/tables/warper_ties.csv) · [warper_documents](../experiments/merge/results/tables/warper_documents.csv)

---

<a id="warper-threshold"></a>

## 改变整图告警门槛，结论稳定吗？

| 改动 | 门槛 | 点数 | 慢 | 快 | 界内 | 待定 | 漂移 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40941 | ±1% | 120 | 56 | 7 | 28 | 28 | 1 |
| 40941 | ±2% | 120 | 37 | 5 | 42 | 35 | 1 |
| 40941 | ±5% | 120 | 19 | 2 | 77 | 21 | 1 |
| 45312 | ±1% | 120 | 6 | 46 | 47 | 19 | 2 |
| 45312 | ±2% | 120 | 5 | 23 | 78 | 12 | 2 |
| 45312 | ±5% | 120 | 2 | 3 | 111 | 2 | 2 |
| 78409 | ±1% | 108 | 0 | 56 | 33 | 17 | 2 |
| 78409 | ±2% | 108 | 0 | 33 | 58 | 15 | 2 |
| 78409 | ±5% | 108 | 0 | 9 | 91 | 6 | 2 |

| 改动 | 算子占比 % | 过滤占比 % | 算子误差 | 过滤误差 |
| :--- | ---: | ---: | ---: | ---: |
| 40941 | 4.436 | 4.544 | 0.561 | 0.562 |
| 45312 | 4.437 | 4.531 | 0.221 | 0.217 |
| 78409 | 3.528 | 3.664 | 0.884 | 0.870 |

第二表为各设置中位数。分别用孤立时间差除以同一设置的父版整图时间，估算整图变化。误差是与实际整图增幅相差的百分点绝对值。这里用到了确认进程的计时，只检验相加近似，不能作为事前预测精度。

数据与方法　[warper_events](../experiments/merge/results/tables/warper_events.csv) · [warper_effects](../experiments/merge/results/tables/warper_effects.csv) · [warper_totals](../experiments/merge/results/tables/warper_totals.csv) · [warper_runs](../experiments/merge/results/tables/warper_runs.csv)

---

<a id="warper-k"></a>

## 只改变 k，同一模型的前向性能就会反转

固定 Paddle #40941，在 12 条模型与请求路径上遍历 k。每条路径的 27 个文档组中，逐组核对所有 k 的输入、缓存和过滤前分数摘要。过滤后分数可以随 k 改变。在同一 k 内，比较双方输出逐位相同。

![每格为合并版相对父版的整模时间变化。严格判定要求所有 18 个复测文档组与两份父版都越过同一条 ±1% 界线。上下三角分别表示增加和减少。](merge/figures/warper-k.svg)

单请求解码中，TinyLlama 在 k=1 慢 3.04%，在 k=256 快 7.45%。Pythia 的预填和解码、SmolLM2 的解码也有相反方向。Qwen2.5 0.5B 单请求解码的十项在常规判定下均变慢，严格要求下九项变慢。

两条双请求路径的 20 项全部在界内。此时不再走合并版的单行 RadixTopK 分支。批量、整模计算和输入一同改变，不能把变化全部归于分支。这里还未包含随机采样或服务延迟。

数据与方法　[warper_effects](../experiments/merge/results/tables/warper_effects.csv) · [warper_documents](../experiments/merge/results/tables/warper_documents.csv) · [warper_nodes.py](../experiments/merge/warper_nodes.py) · [WARPER_FAMILY.md](../experiments/merge/WARPER_FAMILY.md)

---

<a id="warper-family"></a>

## 三个改动中，哪些在同一个模型和路径上反转？

按模型、路径与改动分组，看不同 k 能否同时找到变慢和变快。严格判定要求两个进程的全部 18 组与两份历史父版均支持该结论。反转以组计，其他结果以设置计。#45312 未过主开发门槛。

| PR | 路径 | 设置 | 慢 | 快 | 界内 | 未定 | 漂移 | 组 | 反转组 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40941 | 预填 | 50 | 23 | 3 | 6 | 18 | 0 | 5 | 1 |
| 40941 | 解码 | 50 | 30 | 4 | 0 | 15 | 1 | 5 | 3 |
| 40941 | 双请求 | 20 | 0 | 0 | 20 | 0 | 0 | 2 | 0 |
| 45312 | 预填 | 50 | 2 | 12 | 31 | 5 | 0 | 5 | 2 |
| 45312 | 解码 | 50 | 3 | 22 | 11 | 12 | 2 | 5 | 3 |
| 45312 | 双请求 | 20 | 1 | 10 | 3 | 6 | 0 | 2 | 1 |
| 78409 | 预填 | 45 | 0 | 17 | 23 | 5 | 0 | 5 | 0 |
| 78409 | 解码 | 45 | 0 | 27 | 7 | 9 | 2 | 5 | 0 |
| 78409 | 双请求 | 18 | 0 | 10 | 3 | 5 | 0 | 2 | 0 |

**更正比较数。** 原方案按至多四种方案各 120 个设置计算。实际有 348 个历史对比和 120 个集合对父版的对比。原上限没有计入集合与有序合并版直接比较的 120 项。后者只用一个参照，全部计入后共 588 项。

468 项各两份参照，120 项各一份，覆盖三个计时范围和两侧，共 6,336 个比值端点。若 18 组独立且有共同中位数，全部使用极值时联合误判概率上界为 6,336 / 2¹⁸。把绝对时间差一同计入，上界约为 0.04834，仍低于 0.05。

不要求不同 k 之间独立。组内时间依赖、语料分层及进程漂移会影响上述假设。这只是一项敏感性检查，不能套用于原来的第 2 和第 8 顺位。门槛和计时均未变更。

数据与方法　[WARPER.md](../experiments/merge/WARPER.md) · [WARPER_FAMILY.md](../experiments/merge/WARPER_FAMILY.md) · [warper_decisions](../experiments/merge/results/tables/warper_decisions.csv) · [warper_effects](../experiments/merge/results/tables/warper_effects.csv)

---

<a id="vtrace"></a>

## 把分类器运行时的中间张量交给历史实现

扩样中有 17 个 LayerNorm 或 Softmax 改动。对 27 个有公开权重的分类器做调用清点，18 个存在符合条件的位置。逐次截取原模型的输入，分别送给两个历史版本。下表保留批量 1 的所有位置，逐项合并两种精度与该算子的所有 PR。

| 范围 | 模式 | 点数 | 无效 | 漂移 | 回归 | 同时界 | 收益 | 放行慢 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 全部 | 单次 | 11984 | 21 | 0 | 498 | 270 | 881 | 1 |
| 全部 | 重复 | 11984 | 21 | 0 | 292 | 78 | 976 | 1 |
| 新形状 | 单次 | 11910 | 21 | 0 | 480 | 261 | 854 | 1 |
| 新形状 | 重复 | 11910 | 21 | 0 | 274 | 75 | 940 | 1 |
| 默认精度 | 单次 | 11792 | 21 | 0 | 498 | 270 | 871 | 1 |
| 默认精度 | 重复 | 11792 | 21 | 0 | 292 | 78 | 960 | 1 |

放行慢为原开发测试达标的 7 项中，在该范围确认回归的改动数。新形状去除该 PR 早先清单中相同行数、列数和数据类型的输入。默认精度去掉两个 ConViT 的 FP16 前向。它们构造位置坐标时需设默认浮点类型，验证扩回 FP32 后坐标相同。

单次真实输入回放有 498 个回归位置，全部还慢逾 2 µs。原先开发放行的 7 项只占其中 20 处，都来自 Paddle #31821。其余 478 个不能计入原先放行后的回归。

共 464 个归一化位置、227 个概率计算位置。加入第二个批量和合成输入对照，三轮共 47,184 次尝试，47,109 次进入计时。其余 75 次均为 FP16 数值检查失败，涉及 42 个不同的配置。每轮使用新图片。原模型只提供激活，**表中没有整模时间**。

数据与方法　[VTRACE.md](../experiments/merge/VTRACE.md) · [vtrace_sites.csv](../experiments/merge/vtrace_sites.csv) · [vtrace_settings](../experiments/merge/results/tables/vtrace_settings.csv) · [vtrace_checks](../experiments/merge/results/tables/vtrace_checks.csv) · [vtrace_changes](../experiments/merge/results/tables/vtrace_changes.csv)

---

<a id="vtrace-pr"></a>

## 同一 PR 在合成清单和模型输入上都回归吗？

| 项目与 PR | 算子 | 放行 | 原慢 | 缺 | 慢 | 严 | 绝对 | 快 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paddle #39167 | 归一化 | 是 | 无 | 0 | 0 | 0 | 0 | 60 |
| Paddle #78321 | 归一化 | 是 | 有 | 0 | 0 | 0 | 0 | 0 |
| OneFlow #6842 | 归一化 | 否 | 有 | 7 | 124 | 62 | 124 | 112 |
| OneFlow #9195 | 归一化 | 否 | 有 | 7 | 246 | 147 | 246 | 12 |
| OneFlow #9518 | 归一化 | 否 | 无 | 7 | 0 | 0 | 0 | 2 |
| Paddle #43118 | 归一化 | 否 | 有 | 0 | 49 | 31 | 49 | 0 |
| Paddle #50362 | 归一化 | 否 | 无 | 0 | 0 | 0 | 0 | 0 |
| Paddle #76890 | 归一化 | 否 | 无 | 0 | 0 | 0 | 0 | 0 |
| Paddle #77337 | 归一化 | 否 | 无 | 0 | 0 | 0 | 0 | 0 |
| OneFlow #4058 | 概率 | 是 | 无 | 0 | 0 | 0 | 0 | 336 |
| OneFlow #4977 | 概率 | 是 | 无 | 0 | 0 | 0 | 0 | 0 |
| Paddle #29404 | 概率 | 是 | 无 | 0 | 0 | 0 | 0 | 0 |
| Paddle #31821 | 概率 | 是 | 有 | 0 | 20 | 5 | 20 | 29 |
| Paddle #38602 | 概率 | 是 | 有 | 0 | 0 | 0 | 0 | 0 |
| OneFlow #3853 | 概率 | 否 | 无 | 0 | 0 | 0 | 0 | 330 |
| Paddle #30217 | 概率 | 否 | 无 | 0 | 59 | 25 | 59 | 0 |
| Paddle #46535 | 概率 | 否 | ? | 0 | 0 | 0 | 0 | 0 |

原慢为早先 16 个留出输入是否有回归，? 表示比较不完整。其余列用模型激活做单次回放。归一化每项 928 点，概率每项 454 点。缺为无效，严为通过同时界，绝对要求下界还慢逾 2 µs。放行与否仍取原开发判定。

两个已放行且原清单有回归的改动 #38602 和 #78321，在本批输入均未检出。反方向的例子是开发未达标的 #30217。它在原清单没有确认回归，在这些激活上有 59 处。

数据与方法　[framework_changes](../experiments/merge/results/tables/framework_changes.csv) · [vtrace_changes](../experiments/merge/results/tables/vtrace_changes.csv) · [vtrace_transport](../experiments/merge/results/tables/vtrace_transport.csv) · [vtrace_cases](../experiments/merge/results/tables/vtrace_cases.csv)

---

<a id="swin-network"></a>

## 同一套预训练权重换掉所有 Softmax，会慢多少？

八个模型，批量 1，FP16。历史父版和合并版都替换全部 Softmax，其他节点签名多重集相同。旧版时间为 ms。主结果是原始扣分 100 下的耗时变化，方括号单位为 %。同一个模型图原位改到 64，再按计时块取两个新旧比值之比。

| PR | 模型 | 旧 | 100 与区间 | 判定 | 64 | 比变 | 判定 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30217 | T | 1.44 | +0.7% [+0.4, +0.9] | 界内 | +0.4% | +0.4% | 界内 |
| 30217 | S | 2.75 | +0.7% [+0.7, +1.0] | 未定 | +0.3% | +0.4% | 界内 |
| 30217 | B | 2.93 | +0.9% [+0.8, +0.9] | 无效 | +0.4% | +0.5% | 无效 |
| 30217 | V2 T8 | 2.03 | +0.5% [+0.4, +0.6] | 界内 | +0.2% | +0.3% | 界内 |
| 30217 | S3 T | 1.32 | +0.6% [+0.5, +0.6] | 界内 | +0.3% | +0.2% | 界内 |
| 30217 | B384 | 4.65 | +1.8% [+1.2, +2.0] | 慢 | +0.9% | +1.0% | 未定 |
| 30217 | V2 T16 | 2.15 | +1.0% [+0.9, +1.2] | 未定 | +1.0% | +0.1% | 界内 |
| 30217 | V2 B256 | 5.30 | +0.7% [+0.6, +0.8] | 界内 | +0.7% | 0.0% | 界内 |
| 31821 | T | 1.45 | −0.2% [−0.4, −0.1] | 界内 | −0.1% | −0.1% | 界内 |
| 31821 | S | 2.77 | −0.3% [−0.5, −0.2] | 界内 | −0.2% | −0.2% | 界内 |
| 31821 | B | 2.95 | −0.1% [−0.2, 0.0] | 界内 | 0.0% | −0.1% | 界内 |
| 31821 | V2 T8 | 2.04 | +1.4% [+1.3, +1.5] | 慢 | +1.4% | 0.0% | 界内 |
| 31821 | S3 T | 1.33 | +0.3% [+0.2, +0.4] | 界内 | +0.3% | −0.1% | 界内 |
| 31821 | B384 | 4.76 | +2.0% [+1.9, +2.5] | 慢 | +1.5% | +0.5% | 界内 |
| 31821 | V2 T16 | 2.17 | 0.0% [−0.1, +0.1] | 界内 | 0.0% | 0.0% | 界内 |
| 31821 | V2 B256 | 5.33 | −0.1% [−0.2, 0.0] | 无效 | −0.1% | 0.0% | 无效 |

原始扣分下 16 组有 14 组通过数值检查。3 组确认变慢，9 组落在界内，2 组未定。全换后，#31821 在两个模型上越界，开发门槛未过的 #30217 只在一个模型上越界。

三轮每轮 9 张不同新图，所有模型共用图片。每图 21 个随机配对块。两轮复测在两份旧版下按图取第 2 和第 8 位。判定要通过数值和旧版漂移检查，再用 ±1% 实用界。区间未作跨模型校正。无效行仅供核对。

数据与方法　[SHIFT_FULL.md](../experiments/merge/SHIFT_FULL.md) · [shift_full_effects](../experiments/merge/results/tables/shift_full_effects.csv) · [shift_full_runs](../experiments/merge/results/tables/shift_full_runs.csv) · [shift_full_checks](../experiments/merge/results/tables/shift_full_checks.csv)

---

<a id="swin-scope"></a>

## 两组调用单独替换都在界内，全换却会越界

原始掩码下，全换确认增时超过 1% 的三个组合见下图。V2 Tiny 使用宽 8 的窗口。#31821 在 5 处移位窗口单独替换时增时 0.55%，另 7 处单独替换时增时 0.75%。把 12 处一同换掉后，整模增时 1.35%。

![FP16，批量为 1。每个点均为单独捕获并计时的整模前向。左侧数字为替换位置数。每个模型的三种替换范围共用父版。](merge/figures/swin-scope.svg)

| PR | 模型 | 全换 100 | 全换 64 | 配对比变化与区间（%） | 判定 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 31821 | V2 T8 | +1.35% | +1.38% | 0.00% [−0.05, +0.05] | 界内 |
| 31821 | B384 | +1.99% | +1.50% | +0.46% [+0.37, +0.51] | 界内 |
| 30217 | B384 | +1.85% | +0.87% | +0.97% [+0.90, +1.05] | 未定 |

Swin-B 384 的移位组单独就超过 1%。#30217 改用扣分 64 后全换未定，不能断言回归消失。两个扣分的新旧比之比变化约 0.97%，区间仍跨过 1%。#31821 在两种扣分下都确认回归。

数据与方法　[SHIFT_FULL.md](../experiments/merge/SHIFT_FULL.md) · [shift_full_effects](../experiments/merge/results/tables/shift_full_effects.csv) · [shift_full_requests](../experiments/merge/results/tables/shift_full_requests.csv) · [shift_sites.csv](../experiments/merge/shift_sites.csv)

---

<a id="swin-output"></a>

## 能不能把耗时差解释为同样输出下的额外代价？

每行 216 个模型与图像组合，扣分 100。有效要求局部数值通过，与历史父版相比整模输出有限、相对 L2 至多 0.005 且第一类别一致。精同和类同也相对父版，原类同参照未经替换的预训练模型。同值与同类是在同一范围和实现下比较 100 和 64。

| PR | 范围 | 有效 | 精同 | 类同 | 原类同 | 同值 | 同类 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30217 | 旧 | 216 | 216 | 216 | 216 | 216 | 216 |
| 30217 | 全换 | 215 | 0 | 216 | 216 | 216 | 216 |
| 30217 | 仅移位 | 213 | 0 | 216 | 216 | 216 | 216 |
| 30217 | 仅普通 | 213 | 0 | 216 | 216 | 216 | 216 |
| 31821 | 旧 | 216 | 216 | 216 | 216 | 216 | 216 |
| 31821 | 全换 | 215 | 81 | 216 | 216 | 216 | 216 |
| 31821 | 仅移位 | 215 | 108 | 216 | 216 | 216 | 216 |
| 31821 | 仅普通 | 215 | 81 | 216 | 216 | 216 | 216 |

| PR | 范围 | 扣分 | 慢 | 快 | 界内 | 未定 | 漂移 | 无效 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30217 | 全换 | 100 | 1 | 0 | 4 | 2 | 0 | 1 |
| 30217 | 全换 | 64 | 0 | 0 | 5 | 2 | 0 | 1 |
| 30217 | 仅移位 | 100 | 1 | 0 | 4 | 0 | 0 | 3 |
| 30217 | 仅移位 | 64 | 0 | 0 | 4 | 1 | 0 | 3 |
| 30217 | 仅普通 | 100 | 0 | 0 | 5 | 0 | 0 | 3 |
| 30217 | 仅普通 | 64 | 0 | 0 | 5 | 0 | 0 | 3 |
| 31821 | 全换 | 100 | 2 | 0 | 5 | 0 | 0 | 1 |
| 31821 | 全换 | 64 | 2 | 0 | 5 | 0 | 0 | 1 |
| 31821 | 仅移位 | 100 | 1 | 0 | 6 | 0 | 0 | 1 |
| 31821 | 仅移位 | 64 | 0 | 0 | 6 | 1 | 0 | 1 |
| 31821 | 仅普通 | 100 | 0 | 0 | 7 | 0 | 0 | 1 |
| 31821 | 仅普通 | 64 | 0 | 0 | 7 | 0 | 0 | 1 |

同范围跨扣分的 2,160 对输出完全相同。10 项未过相对误差界，局部检查和类别均通过。第二张表各行八个模型。精度影响仍需另测。

数据与方法　[shift_full_checks](../experiments/merge/results/tables/shift_full_checks.csv) · [shift_full_effects](../experiments/merge/results/tables/shift_full_effects.csv) · [shift_full.py](../experiments/merge/shift_full.py)

---

<a id="swin-predict"></a>

## 选位置时区分掩码，整模预估会更准吗？

在每个模型要替换的位置中，每种形状测首处、再按是否移位各测首处，或逐处测。用初测图像的局部绝对增时乘各自次数，与另两轮整模增时比较。全换时八个模型共需 32、53、144 个位置。表为平均绝对误差，单位是父版整模时间的百分点。

| PR | 图 | 扣分 | 有效 | 预测零 | 形状 | 分掩码 | 全部 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30217 | 单次 | 100 | 7 | 0.878 | 0.657 | 0.156 | 0.119 |
| 30217 | 单次 | 64 | 7 | 0.532 | 0.344 | 0.147 | 0.077 |
| 30217 | 重复 | 100 | 7 | 0.878 | 0.739 | 0.150 | 0.116 |
| 30217 | 重复 | 64 | 7 | 0.532 | 0.393 | 0.118 | 0.099 |
| 31821 | 单次 | 100 | 7 | 0.618 | 0.358 | 0.193 | 0.161 |
| 31821 | 单次 | 64 | 7 | 0.501 | 0.230 | 0.181 | 0.136 |
| 31821 | 重复 | 100 | 7 | 0.618 | 0.166 | 0.154 | 0.152 |
| 31821 | 重复 | 64 | 7 | 0.501 | 0.128 | 0.156 | 0.151 |

下表回到 Swin-B 384 像素，扣分 100。单次图回放给出估计，实测与估计均为有符号的百分点。按配对绝对增时归一化，和配对耗时比的中位数可能略有差别。

| PR | 范围 | 位置 | 实测 | 形状 | 分掩码 | 全部 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30217 | 全换 | 24 | +1.85 | +0.53 | +1.91 | +1.87 |
| 30217 | 仅移位 | 11 | +1.79 | +1.65 | +1.65 | +1.65 |
| 30217 | 仅普通 | 13 | +0.36 | +0.26 | +0.26 | +0.22 |
| 31821 | 全换 | 24 | +1.99 | +1.21 | +1.94 | +1.96 |
| 31821 | 仅移位 | 11 | +1.40 | +1.31 | +1.31 | +1.33 |
| 31821 | 仅普通 | 13 | +0.44 | +0.62 | +0.62 | +0.62 |

原始扣分、单次回放时，#30217 按掩码分组后误差从 0.657 降到 0.156，#31821 从 0.358 降到 0.193。并非每处都受益。#31821 重复回放、扣分 64 时误差从 0.128 增到 0.156。这里各方法测试次数不同。

数据与方法　[shift_full_predictions](../experiments/merge/results/tables/shift_full_predictions.csv) · [shift_full_summary](../experiments/merge/results/tables/shift_full_summary.csv) · [shift_cases](../experiments/merge/results/tables/shift_cases.csv) · [shift_full_report.py](../experiments/merge/shift_full_report.py)

---

<a id="swin-budget"></a>

## 同样的次数能否靠位置复现掩码分组的结果？

固定原始扣分，全换。32 次是每个模型的每种形状取 1 处。53 次在有两种窗口的形状上各多取 1 处。这个分配已知哪些形状有掩码。两种角色在组内各占一半且交替出现，最前两处和分掩码的选择及权重完全相同。

| 每项 | 选择 | 30217 单 | 重复 | 31821 单 | 重复 | 中 | 误 | ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 最前 | 0.657 | 0.739 | 0.358 | 0.166 | 2.00 | 0.00 | 1.52 |
| 32 | 最后 | 0.574 | 0.665 | 0.462 | 0.377 | 3.00 | 1.00 | 1.71 |
| 32 | 组内随机 | 0.488 | 0.525 | 0.302 | 0.259 | 2.50 | 0.46 | 1.62 |
| 32 | 模型内随机 | 0.365 | 0.401 | 0.283 | 0.273 | 2.59 | 0.37 | 1.49 |
| 53 | 最前 | 0.156 | 0.150 | 0.193 | 0.154 | 3.00 | 0.00 | 2.82 |
| 53 | 最后 | 0.096 | 0.171 | 0.175 | 0.127 | 3.00 | 0.00 | 2.82 |
| 53 | 两端 | 0.134 | 0.160 | 0.171 | 0.127 | 3.00 | 0.00 | 2.82 |
| 53 | 组内随机 | 0.292 | 0.305 | 0.217 | 0.192 | 2.76 | 0.20 | 2.82 |
| 53 | 模型内随机 | 0.262 | 0.284 | 0.224 | 0.214 | 2.80 | 0.08 | 2.47 |
| 53 | 分掩码 | 0.156 | 0.150 | 0.193 | 0.154 | 3.00 | 0.00 | 2.82 |

误差取旧版整模时间的百分点，各 PR 有 7 个有效模型。按形状用所选增时均值乘组大小。两端在只测 1 处时取首处。模型内随机不区分形状，按总调用数放大。两种随机都穷举无放回抽样，先取绝对误差再平均。

中、误只计单次回放的预测。汇总两个 PR，预测增时超过 1 个百分点时，对 3 组确认变慢、9 组界内分别计命中和误报。另 2 组未定，2 组无效。末列合计两项所选位置新旧各执行一次的中位耗时，未计建图、复测和取样开销。

固定 53 次时，最前和分掩码在四列的误差都比两种随机低。但最后几处在三列更好。这里已见过整模结果，两个改动相邻，结论限于这批窗口结构。

数据与方法　[SHIFT_BUDGET.md](../experiments/merge/SHIFT_BUDGET.md) · [shift_budget_examples](../experiments/merge/results/tables/shift_budget_examples.csv) · [shift_budget_totals](../experiments/merge/results/tables/shift_budget_totals.csv) · [shift_budget.py](../experiments/merge/shift_budget.py)

---

<a id="swin-real-edit"></a>

## 从单点干预回到整模，三种改法都能保持输出吗？

Paddle #31821 保留历史合并版，另编译三种对照。提前检查只把向量路径的边界判断移到计算商之前。乘倒数仅改最终归一化。两项都改同时应用这两处编辑。没有探针参数或分子替换。采用原始掩码、FP16、批量 1 和新图像。

| 行宽 | 路径 | 向量补列 | 位置 | 移位 | 模型 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 49 | 标量 | — | 66 | 29 | T、S、B、S3 T |
| 64 | 每组 4 个 | 64 | 16 | 5 | V2 T8、V2 T16、V2 B256 |
| 144 | 每组 4 个 | 112 | 24 | 11 | B384 |
| 196 | 每组 4 个 | 60 | 6 | 0 | S3 T |
| 256 | 每组 4 个 | 0 | 32 | 4 | V2 T16、V2 B256 |

| 参照 | 对照 | 局同 | 逐处过 | 整同 | 类同 | 通过 | 模型 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 父版 | 合并 | 66 | 216 | 81 | 216 | 215 | 7 |
| 父版 | 提前检查 | 66 | 216 | 81 | 216 | 215 | 7 |
| 父版 | 乘倒数 | 0 | 216 | 0 | 216 | 214 | 6 |
| 父版 | 两项都改 | 0 | 216 | 0 | 216 | 214 | 6 |
| 合并 | 提前检查 | 144 | 216 | 216 | 216 | 216 | 8 |
| 合并 | 乘倒数 | 0 | 216 | 0 | 216 | 216 | 8 |
| 合并 | 两项都改 | 0 | 216 | 0 | 216 | 216 | 8 |

局同要求位置在三个进程里都与参照逐值一致，共 144 处。另用 27 张图片在 8 个模型上做整模比较，共 216 个输出。逐处过检查每次调用的数值与分布，整同和类同分别查完整输出与首选类别。

通过还要求相对 L2 不高于 0.005。对边界检查另外要求同一种算术下逐值相同。模型列要求当前比较的 27 张图全通过。各改法单列，不能算成新增 PR。

数据与方法　[SOFT_SCOPE.md](../experiments/merge/SOFT_SCOPE.md) · [soft_scope_models](../experiments/merge/results/tables/soft_scope_models.csv) · [soft_scope_sites](../experiments/merge/results/tables/soft_scope_sites.csv) · [soft_scope_build.py](../experiments/merge/soft_scope_build.py)

---

<a id="swin-edit-model"></a>

## 改后比合并版快，是否也比最初的父版快？

全部替换。前四列以父版为参照，后三列以合并版为参照，单位为 %。检查指提前检查，倒数指乘倒数。界内是整个复测区间均在 ±1% 内。无效行只保留点估计，不作性能推论。

| 模型 | 合并 | 检查 | 倒数 | 两项 | 检查 | 倒数 | 两项 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T | −0.28界内 | −0.42界内 | −0.70界内 | −0.84界内 | −0.11界内 | −0.39界内 | −0.53界内 |
| S | −0.42界内 | −0.46界内 | −0.98未定 | −0.96未定 | −0.06界内 | −0.55界内 | −0.55界内 |
| B | −0.22界内 | −0.14界内 | −0.86未定 | −0.78界内 | +0.09界内 | −0.64界内 | −0.55界内 |
| V2 T8 | +1.43无效 | +0.73无效 | −0.18无效 | −0.20无效 | −0.69界内 | −1.58快 | −1.60快 |
| S3 T | +0.27界内 | −0.23界内 | −0.65界内 | −0.77界内 | −0.46界内 | −0.92界内 | −1.00未定 |
| B384 | +2.28慢 | +0.99未定 | −2.52快 | −2.80快 | −1.26未定 | −4.70快 | −4.97快 |
| V2 T16 | +0.07界内 | −0.09界内 | −1.23无效 | −1.27无效 | −0.14界内 | −1.27未定 | −1.32未定 |
| V2 B256 | −0.10界内 | −0.23界内 | −0.81界内 | −0.89界内 | −0.13界内 | −0.70界内 | −0.81界内 |

| 参照 | 方案 | 慢 | 快 | 界内 | 未定 | 漂移 | 无效 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 父版 | 合并 | 1 | 0 | 6 | 0 | 0 | 1 |
| 父版 | 提前检查 | 0 | 0 | 6 | 1 | 0 | 1 |
| 父版 | 乘倒数 | 0 | 1 | 3 | 2 | 0 | 2 |
| 父版 | 两项都改 | 0 | 1 | 4 | 1 | 0 | 2 |
| 合并 | 提前检查 | 0 | 0 | 7 | 1 | 0 | 0 |
| 合并 | 乘倒数 | 0 | 2 | 5 | 1 | 0 | 0 |
| 合并 | 两项都改 | 0 | 2 | 4 | 2 | 0 | 0 |

按图像取 21 个随机块的中位数，在每轮的九张图中取第 2 和第 8 位，再合并两轮复测和两份参照的外界。判定还要求参照重复的中位比在 0.99 与 1.01 之间。没有跨模型同时校正。

数据与方法　[soft_scope_models](../experiments/merge/results/tables/soft_scope_models.csv) · [soft_scope_requests](../experiments/merge/results/tables/soft_scope_requests.csv) · [soft_scope_report.py](../experiments/merge/soft_scope_report.py)

---

<a id="swin-compare"></a>

## 在 384 像素输入上，哪种改法能消除原来的回归？

全部 24 处替换。合并版比父版慢 2.28%。只提前检查，输出与合并版逐值相同，但相对父版的区间仍跨过 +1%。乘倒数后比父版快 2.52%，通过了此模型的容差检查，输出已有变化。

![上四行与历史父版比较。下三行与合并版比较。灰色点的区间跨过判定线。每一行均在同一组请求上直接配对。](merge/figures/swin-compare.svg)

| 参照 | 改法 | 有效模型 | 预测零 | 单次相加 | 重复相加 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 父版 | 合并 | 7 | 0.520 | 0.198 | 0.122 |
| 父版 | 提前检查 | 7 | 0.366 | 0.168 | 0.125 |
| 父版 | 乘倒数 | 6 | 1.088 | 0.112 | 0.120 |
| 父版 | 两项都改 | 6 | 1.174 | 0.180 | 0.174 |
| 合并 | 提前检查 | 8 | 0.367 | 0.086 | 0.064 |
| 合并 | 乘倒数 | 8 | 1.344 | 0.162 | 0.075 |
| 合并 | 两项都改 | 8 | 1.416 | 0.233 | 0.146 |

表中按每一组有效模型计算平均绝对误差，单位为参照整模时间的百分点。将初测中各处独立增时相加，预测另外两轮的整模增时。第二种回放多数行误差更小。两列均用满位置，未节省测试数。

数据与方法　[soft_scope_predictions](../experiments/merge/results/tables/soft_scope_predictions.csv) · [soft_scope_models](../experiments/merge/results/tables/soft_scope_models.csv) · [soft_scope_sites](../experiments/merge/results/tables/soft_scope_sites.csv) · [SOFT_SCOPE.md](../experiments/merge/SOFT_SCOPE.md)

