# 微基准赢了，这次 GPU 内核优化该合并吗？

**建议继续，补一轮有对照的实验并重写主线。** 把 [原稿](../submission.pdf) 的 “Correct but Slow” 缩成背景。新问题是，对已通过数值检查、又在开发环境跑赢旧实现的补丁，维护者在固定 GPU 时间内该补测哪些场景，才能尽早发现真实调用中的性能回归？

## Together 给出的线索

[Together 博客的 Finding #2](https://www.together.ai/blog/road-to-together-compiler) 记录了一次有计时数据的误选。Inductor 给 Llama 1B 的输出投影挑了 Triton，放进前向后该 GEMM 耗时 7.4 µs，cuBLAS 只用 6.4 µs。约 16% 的差距只针对该 GEMM。文章还报告，重复相同 ID 会让 embedding 的访存过于理想，而随机分数会漏掉真实 ReLU 输出中大量零值触发的 top-k 慢路径。合成输入的偏差可以朝两个方向走。

这给出了明确的决策者、错误决定和代价。它支持研究测试条件如何影响选型，无法证明用户会把 KernelBench 的正确性通过当作上线许可。[评审 A](../reviewcomments.txt#L47) 提出的简单性能门槛应作为强基线。

## 仓库里已有的证据

[本仓库的实验配置](../AKO4ALL/HINTS.md#L5) 明确优先大输入。受此启发，用 ViperBench 的 [A100](../ViperBench/results/profile.A100-SXM4-40GB.csv) 和 [GH200](../ViperBench/results/profile.GH200-480GB.csv) 历史计时模拟选型，无需运行生成工具。每个算子先在大输入上选 PyTorch、Triton、TileLang 中最快的后端。如果它比现用 PyTorch 快到指定门槛，就在小输入沿用该后端。表中的分母是通过门槛的替换数，分子是其中小输入耗时达到 PyTorch 的 1.20 倍或以上的数量。平局保留 PyTorch。

| GPU | 两个形状的赢家不同 | 门槛 1.00× | 门槛 1.10× | 门槛 1.25× |
|---|---:|---:|---:|---:|
| A100 | 5/20 | 4/9 | 3/8 | 2/7 |
| GH200 | 7/20 | 6/11 | 6/11 | 2/7 |

- **替换后可能变慢。** A100 的 `swiglu` 在 4096 × 32768 上由 PyTorch 的 1.0986 ms 降到 Triton 的 0.4031 ms。在 512 × 8192 上则从 0.0613 ms 升到 0.1244 ms。两维都变了，不能直接归因为 batch。
- **错过最快实现也可能仍有收益。** A100 的 `linear_activation` 在大输入选中 TileLang。小输入沿用它要 0.3945 ms，仍快于 PyTorch 的 0.6457 ms，但 Triton 只要 0.1822 ms。若衡量合并风险，前一个例子算回归，后一个例子只算损失了潜在收益。
- **迁移方向重要。** 反过来按小输入选、在大输入部署，1.10× 门槛下分别是 0/4 和 2/6。两个方向共享测量值，两张卡也复用了算子，不能合并为独立样本。

在仓库根目录运行 `python3 analysis/selection_replay.py` 可复核。按原稿排除 attention，再排除 TileLang 大输入计时为 ERROR 的 embedding。每卡剩 20 个有完整六项计时的算子。这里复用的是后端名称，[SwiGLU 自身还按列数 autotune](../ViperBench/swiglu/triton_impl.py#L13)。这些历史文件缺逐行正确性、实际调优配置和独立重复记录。以上门槛是探索性选择，结果仅供挑选复现实验。没有新跑 GPU、固定补丁或真实模型前向。

## 第一轮实验

先固定一个 GPU、模型、输入形状、精度、布局及候选集，包含现用实现。分别在算子和模型输出上验证等价性。每次只替换一个调用点，在独立请求上交错计时新旧完整前向，作为最终判据。另测所在模块，区分局部加速被其他计算稀释和实际变慢。

同一批候选依次用三种方法选一次赢家。第一种只测随机输入的孤立算子。第二种回放真实前向捕获的输入，保留形状、步幅和数据类型。第三种保留原有的上下游算子，按整个模块的耗时选择。最后用同一批留出请求验证三次选择。若第二种已经选对，实现真实输入回放可能就足够。若只有第三种选对，再通过干预上游复用、分配与启动方式查原因。

| 优先级 | 操作 | 能回答的问题 |
|---|---|---|
| 1 | 将 `swiglu` 接进真实 MLP，保留上游投影、下游投影与残差路径。用相同捕获张量单独回放，再在原调用点测。固定中间维度，逐个比较不同 token 数下的结果。 | 相同形状时单测和模块内排名是否反转？只改变 token 数时如何变化？ |
| 2 | 在有真实索引调用方的 `index_select` 上对照均匀随机、打乱顺序的真实 ID、原顺序真实 ID。先固定形状和调用环境，再改变缓存准备方式。修复大输入错误后再加 `embedding`。 | 频次和局部顺序分别改变了多少耗时？是否足以改变选择？ |
| 3 | 复查 `linear_activation`，统一输入、累加与中间精度、TF32、布局、权重预处理。分别报告一次性与稳态成本。在同一 DSL 里比较拆分与融合，另测 eager 和 torch.compile，最后切换 CUDA Graph。 | 原稿归给融合的收益，在排除精度、预处理和启动开销后还剩多少？ |

**两处会影响结论的实现细节**

1. [仓库中的优化计时脚本](../AKO4ALL/bench/kernelbench/bench.py#L107) 在 CUDA Event 前主动扰动 L2。[ViperBench](../ViperBench/benchmark.py#L26) 预热后用主机计时并同步。单独测试缓存时，统一计时器与汇总方法，再切换是否扰动 L2。另设真实上游算子作为对照。不要直接用两套历史计时之差估算缓存效应。复用 [输入转换](../AKO4ALL/bench/kernelbench/bench.py#L268) 时保留整数索引，为各实现分配独立输出。
2. 原稿图 1 和 §IV-C 把 4.685× 解释为单次启动的融合收益。当前 [TileLang 路径](../ViperBench/linear_activation/tilelang_impl.py#L93) 包含两次权重转置与连续化、两次 GEMM 和 PyTorch 运算。[PyTorch 基线](../ViperBench/linear_activation/pytorch_impl.py#L43) 在矩阵乘前转 FP32，TileLang 的 GEMM 写出 FP16 中间结果。先核对计时版本和实际启动轨迹，并在论文形状上补数值检查。[现有测试](../ViperBench/linear_activation/test.py#L21) 只覆盖宽度 64 和 128。现阶段删除单次启动的归因。

## 怎样形成独立贡献

[TKCC §4.2](https://arxiv.org/html/2611.14681v1#S4.SS2) 已经用分层引擎平衡测量成本与保真度。[FastKernels](https://arxiv.org/abs/2605.23215) 已同时评估单核和模型端到端收益。[FlashInfer Autotuner v2](https://flashinfer.ai/2026/09/22/autotuner-v2.html) 已量化选错配置的损失。建议把贡献放在**按代码改动选择回归测试，并在独立项目验证每分钟能多发现多少有害补丁**。

1. 在现有 22 个算子上设计规则。例如改了索引访存，先回放真实 ID。改了融合边界或分配，先测原模块。改了 tile，先测尺寸边界或另一张卡。用 [已有跨卡反转](project_assessment.md) 检验只测形状的盲点。
2. 冻结规则，再从 [SWE-KERNEL-BENCH](https://arxiv.org/abs/2612.21630) 筛选能放回原调用方的 Triton 前后版本，按项目留出验证集。它收录已合并的优化，不能据此推断全部 PR 的回归率。若保留跨语言结论，单独补外部 TileLang 改动。
3. 在同等预算下对比单点门槛、最小加最大形状、随机补测、直接抽样真实前向及按改动选测试。计入编译、调优、采集与回放成本。用未参与选型的请求独立复测。完整前向的回归阈值根据部署容忍度和重复噪声预先确定，报告配对置信区间。不要沿用上表的算子级 20% 门槛。
4. 按补丁报告漏检、误报、最严重漏检和 GPU 分钟。另报所选实现耗时除以同场景最快候选耗时再减一，表示错失收益。让所有测试策略从同一批固定候选中选择，排除生成质量差异。主实验无需重新运行生成框架。

若简单的大小形状补测已经达到同样效果，就报告其适用范围，撤下新检测方法的主张。若同形状下的误选跨项目复现，且针对性补测在相同成本下稳定减少漏检，再扩成完整的性能回归测试论文。

**原稿 §III-D 的候选来源可以用一句话交代。** 将匿名占位条目 [20] 换成[上游推荐的文献](https://github.com/TongmingLAIC/AKO4ALL#citation)，在复现材料中记录实际版本、配置和[适配脚本](../AKO4ALL/prepare_kernel.py)。

> For selected kernels, we used an existing LLM-based optimization tool [20] to generate variants in the original DSL, checking correctness at each iteration and prioritizing performance on large inputs.
