# A100 阶段结果与暂停记录

> 本页保留提交 `3a603d3` 时的历史快照。之后补完两组 FBGEMM 实验和四份实现的分工对照。最终范围见[收尾报告](merge_rq_zh.md)、[复核说明](../experiments/merge/RQ_EVIDENCE.md)与[最新队列](../experiments/merge/a100_close.csv)。下文的计数与命令按原时点解读。

**When GPU Kernel Optimizations Regress: An Empirical Study of Workload Sensitivity and Model-Level Impact**

2026-12-27 UTC。当前批次于 00:27:21 完成。后续队列已停止，GPU 已释放，没有自动恢复任务。

[中文导读](../work/merge-digest.pdf) · [带表格链接的导读](merge_digest_zh.md) · [17 项 PR 的交互页](../work/merge-review.html) · [18 页补测实验](../work/neighbors-study.pdf) · [完整报告](../work/merge-study.pdf)

## 建议保留的论文主线

**RQ1　其他工作负载上还能加速吗？** 主样本覆盖 14 个仓库的 174 项落地改动，164 项可比。125 项通过研究中模拟的开发门槛，其中 18 项在其他输入上确认慢逾 20%，也都在另一个留出输入上确认加速。1,533 个留出输入中有 38 个确认回归。按预定输入同时校正后仍涉及 17 项。原试点 32 项有 17 项按统一协议复测，15 项保留排除记录。

| 样本 | 落地 | 可比 | 放行 | 至少一项确认回归 |
| :--- | ---: | ---: | ---: | ---: |
| 主样本 | 174 | 164 | 125 | 18 |
| 上行中后续收集的部分 | 52 | 50 | 39 | 10 |
| 另列 OneFlow 与 Paddle | 40 | 37 | 22 | 8 |

研究按同一门槛回放历史实现。部分开发输入由研究者指定。没有证据说明所有上游项目都运行了同样的检查，选样也无法支持全社区的回归率估计。[口径与逐项证据](merge_digest_zh.md#changes)

**更接近开发者的测试。** 在另行核实的公开样例中，17 项改动同时达到作者数据和本机复测的门槛。每项另测 16 个留出输入，后续组 3/9、Paddle 5/8 确认回归。再从 171 个原例分别改一个整数参数，去重补测 2,284 项，两组分别有 1/9、6/8 确认回归。两轮覆盖的是不同输入，不能把检出的 PR 数相加。

每次先重放公开样例，再补两个输入。17 项改动、8 种顺序、3 轮共 408 个单独进程，公开样例均再次过线。按首报所在输入经独立复测确认计分，后续组各策略均为 0/1，Paddle 各策略平均为 0 至 2/6。8 次未通过数值检查的补测保留为无效记录，都来自同一个 TopK 输入。样本不足以证明某一种顺序普遍最优。[实验报告](merge_neighbors_zh.md) · [逐次记录](../experiments/merge/results/tables/author_jobs.csv) · [决策明细](../experiments/merge/results/tables/author_decisions.csv)

**RQ2　反转的原因是什么？** GroupNorm 长度 2,049 时改回小分块，耗时从 229.4 降至 31.7 µs。长度 4,097 时同一干预只从 435.2 降至 429.1 µs，固定编译环境并特化尺寸后降至 32.8 µs。Paged Attention 在单个查询词元时仅恢复旧 V 布局，耗时降至旧版的 0.973 倍。Embedding 等两项索引改动的 168 次分布对照中，137 次落在预设范围内，31 次未定。没有确认相对性能随重复索引改变超过 1.10 倍。[机制与数值门槛](merge_digest_zh.md#mechanism)

**RQ3　能传递到整模吗？** 采用相同工作负载下旧实现的耗时作为分母。下表为点估计，接近零的结果需结合区间解读。

| 模型与算子 | 算子单测 | 整模换一处 | 整模全换 |
| :--- | ---: | ---: | ---: |
| Qwen2.5-3B，SwiGLU 解码 | −35.71% | +0.06% | −1.90% |
| Qwen2.5-3B，注意力，查询 1 个词元 | +112.87% | +1.29% | +47.22% |
| 同上，查询 2 个词元 | −88.28% | −2.27% | −81.73% |
| ResNet-50 GN，GroupNorm | — | +2.85% | −21.28% |

GroupNorm 的方向反转只在该设置和计时方式下得到确认。注意力查询 1 个词元时，只换一处的区间仍跨过 +1%。[模型口径](merge_digest_zh.md#models) · [调用位置](../work/groupnorm-sites.pdf)

**公开样例的下游覆盖。** 在 16 个留出输入中确认回归的 8 项都接入了模型。其中 6 项至少有一个设置慢逾 1%，7 项至少有一个设置快逾 1%，5 项两者兼有。552 个设置中 522 个可比，104 个变慢、130 个变快、213 个在界内、75 个未定。另 23 个数值校验未过、7 个对照不稳。这个子样本按已知算子风险选取，不能估计没有局部报警时的整模漏报率。[PR 汇总](../experiments/merge/results/tables/published_models.csv) · [逐设置数据](../experiments/merge/results/tables/published_deployments.csv)

显示值复核发现，3 项 PR 的 128 个设置中，105 个可比行原来展示了筛查进程的点估计。已改用后续两轮的估计，分类与样本数保持不变，显示差异最大约 0.97 个百分点。[修订记录](../experiments/merge/PUBLISHED_ESTIMATES.md)

## 收尾批次

**同一计时器下，执行方式仍会改变方向。** 对 bitsandbytes 的两项历史 NF4 改动完成 6 个模型与 PR 组合、3 轮共 18 个进程。每轮 12 篇不同文档，每篇 5 个配对块。24 个设置共 51,840 次前向，统计单位按文档聚合。普通调用与整图回放都测同步墙钟，并在同次调用记录 CUDA 事件。

- **#1949** 的 16 个设置中，8 个普通调用确认变快、图回放确认变慢。四个模型在批量 16 的解码和长度 128 的预填中都出现反转，恰好复现之前的 8 项。两种计时都确认这 8 项。TinyLlama 批量 16 的同步墙钟分别为 −33.28% 和 +19.46%。其余 7 项两种调用均变快，1 项因重复父版对照不稳而排除。
- **数值限制。** #1949 通过预设误差界，包含整模相对 L2 误差不超过 0.02。首选词有 10/3,168 次不同，涉及 6 个设置。若每次都要预测同词，原来 8 个反转中仍可确认 4 个。计时进程的 mismatch 为零表示同一版本与自身参照相符，不能推断新旧版逐值相同。
- **#1746** 的 8 个设置中，按同步墙钟有 6 项图回放确认变快、普通调用落在 ±1% 内，1 项两者均在界内，另 1 项对照不稳。
- **机制边界。** 前置约 55 ms 设备工作后，图回放 24/24 个设置能确认每次都在起始事件执行前提交完成，普通调用为 0/24。这项干预未能让两种方式都完整提前提交。不能据此将反转完全归因于主机提交开销。

[论文用图](../work/nf4-execution.pdf) · [计时协议](../experiments/merge/FORWARD_CLOCK.md) · [24 个设置](../experiments/merge/results/tables/clock_matched.csv) · [288 项对比](../experiments/merge/results/tables/clock_effects.csv) · [计时与校验](merge_study_zh.md#clock-margins)

## 暂停边界

[队列清单](../experiments/merge/a100_pause.csv)按原驱动程序的命令计数。15 个组中有 61 条命令未执行。一条命令可包含多轮测量。另保留两个已结束的 MoE 进程及一条 MLP 预检命令的结果。均未作为完整实验报告。

| 暂停项 | 已保留内容 | 未进入结论的部分 |
| :--- | :--- | :--- |
| 整模补集 | 9 项 PR 的输入与模型方案 | 56 个常规设置和 16 个 RMSNorm 设置均未测。624 是计划数 |
| 调用位置选样 | [CPU 生成的参数清单](../experiments/merge/CALLER.md) | 685 组参数没有 GPU 计时，无策略结论 |
| 算子控制实验 | TopK 失败复查、分派控制、三点边界、LightLLM 计时、FBGEMM 的方案 | 追加测量全部暂停 |
| NF4 子模块 | 6 个 MLP 预检日志 | 没有 MLP 正式测量 |
| MoE 与其他模型 | 2/12 个路由模型进程，原始日志完整 | 其余 10 个及 trace、request、W8、context、orders 均暂停 |

A100-SXM4-40GB，SM 1,215 MHz。显存锁频命令不受支持，实际频率按日志核对。驱动 580.105.08，PyTorch 2.8.0+cu126，Triton 3.4.0，NVCC 12.8.93。仅前向推理，未使用硬件性能计数器，未做编译器跨版本比较。GH200 与 RTX 6000 Ada 尚无测量值。

## 离线复核

已按 162 个有数据的分析阶段核对 1,141 张表。原有 1,134 张表从原始日志重建后逐字节一致，收尾批次增加 4 张计时表和 3 张审计表。另通过 751 项离线测试和 21 个独立检查脚本。2,211 份正式日志中的 475,154 条硬件记录未见其他 GPU 进程，采样的 SM 与显存频率均为 1,215 MHz。日志总数包含两个未完成分组的路由进程，计时分类只取已完成的组。

数据分组核验使用已有的 194 份日志。请求与 W8 的缺失使完整分组核验仍待执行。未来实验方案中的表名表示计划输出，尤其是 624 个模型设置的联合分析。当前可复核的数据以 552 个已测设置为准。

[已完成的分析阶段](../experiments/merge/a100_stages.txt) · [硬件记录](../experiments/merge/results/tables/hardware.csv) · [日志索引](../experiments/merge/results/tables/inventory.csv) · [分析依赖](../experiments/merge/audit-requirements.txt)

以下命令只读取已完成的数据，不启动 GPU 实验。在仓库或解压目录的根目录运行。

```bash
python -m experiments.merge.verify --stage $(cat experiments/merge/a100_stages.txt) --jobs 4
python3 -I -S experiments/merge/check_author_orders.py
python3 -I -S experiments/merge/check_published.py
python3 -I -S experiments/merge/check_published_points.py
python3 -I -S experiments/merge/check_clock.py
```
