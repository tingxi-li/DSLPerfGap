<a id="rows-common"></a>

# When GPU Kernel Optimizations Regress

An Empirical Study of Workload Sensitivity and Model-Level Impact

## 长度直方图相同，空行放在哪里还重要吗？

在 FBGEMM 的 [#6835](https://github.com/pytorch/FBGEMM/pull/6835) 和 [#6998](https://github.com/pytorch/FBGEMM/pull/6998) 用相同的行首偏移数组，分别测试索引检查和整数归约。保持非空行、行内顺序和每 1,024 行的长度直方图，只移动空行。合并版自身的时间因位置改变而显著变化的，索引检查有 23/63 对，归约有 0/63 对。

![上图每列代表 32 行，色块标记非空行。下图每个长度都测等长、分散、成组。纵轴用对数刻度，分母是该输入自己的父版。图示主网格，正文计数另含较小批量、32 位索引和其他偏斜度。](merge/figures/segment-layout.svg)

两个算子比较的是各自的改动。索引检查需开启 V2 和额外选项，作者已讨论偏斜风险。两项同属一个项目，均不加入主样本的回归比例。

数据与方法　[BAGS.md](../experiments/merge/BAGS.md) · [SEGMENTS.md](../experiments/merge/SEGMENTS.md) · [SPARSE_TRANSFER.md](../experiments/merge/SPARSE_TRANSFER.md) · [sparse_transfer_inputs](../experiments/merge/results/tables/sparse_transfer_inputs.csv) · [sparse_transfer_switches](../experiments/merge/results/tables/sparse_transfer_switches.csv) · [sparse_transfer_summary](../experiments/merge/results/tables/sparse_transfer_summary.csv)

---

<a id="rows-authors"></a>

## 从开发者公开形状开始复测

三项 PR 均可由默认分支的提交和源码核验。GitHub 显示关闭且没有平台合并记录，实际改动由上游另行落地。前两项改动共享一套索引检查。[#6835](https://github.com/pytorch/FBGEMM/pull/6835) 在普通警告模式引入每行一个线程，[#7021](https://github.com/pytorch/FBGEMM/pull/7021) 将它扩到允许末尾剩余索引的模式。

| 改动 | 行数 | 平均长度 | 作者 H100 | 本机同版 | 本机父版 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [#6835](https://github.com/pytorch/FBGEMM/pull/6835) | 131,072 | 1 | 12.03 | 3.85 | 3.82 |
| [#6835](https://github.com/pytorch/FBGEMM/pull/6835) | 131,072 | 20 | 2.72 | 1.39 | 1.39 |
| [#6835](https://github.com/pytorch/FBGEMM/pull/6835) | 131,072 | 100 | 1.00 | 1.00 | 1.00 |
| [#6835](https://github.com/pytorch/FBGEMM/pull/6835) | 15,492,998 | 1 | 21.09 | 13.04 | 13.05 |
| [#7021](https://github.com/pytorch/FBGEMM/pull/7021) | 131,072 | 1 | 12.85 | 3.92 | 3.92 |
| [#7021](https://github.com/pytorch/FBGEMM/pull/7021) | 131,072 | 20 | 4.14 | 1.40 | 1.39 |
| [#7021](https://github.com/pytorch/FBGEMM/pull/7021) | 131,072 | 100 | 1.00 | 1.00 | 1.00 |
| [#7021](https://github.com/pytorch/FBGEMM/pull/7021) | 15,492,998 | 1 | 21.95 | 13.04 | 13.04 |

表中是**加速倍数**。前两列结果均以落地版关闭选项为基线，末列改用直接父提交。这里只列单表的四个形状。两张原表的 21 项在本机同版比较中，12 项确认加速，0 项确认变慢，7 项落在界内，其余 2 项未定或对照不稳。

A100 重建了公开的表数、行数、平均长度和表规模。用等长行及合法随机索引，计时包含清零警告状态。原文分别用跟踪记录和测试脚本，未公开所有原始数组。本机结果不复原 H100 的绝对时间。

原有 V2 把一个 warp 给一行。新分支让同一个 warp 的 32 个线程分头处理 32 行。作者已经考虑长度不均。后续 [#7042](https://github.com/pytorch/FBGEMM/pull/7042) 增加偏斜测试，78 份首位置集中的输入与该工具逐项一致。它只用于明确输入来源。

数据与方法　[bags_sources.csv](../experiments/merge/bags_sources.csv) · [bags_examples.csv](../experiments/merge/bags_examples.csv) · [bags_upstream.csv](../experiments/merge/bags_upstream.csv) · [bags_public](../experiments/merge/results/tables/bags_public.csv) · [bags_build.py](../experiments/merge/bags_build.py)

---

<a id="rows-position"></a>

## 只移动空行，优化方向会反转吗？

[#6835](https://github.com/pytorch/FBGEMM/pull/6835) 的主网格有 131,072 行，64 位索引。除了等长列，每 1,024 行固定 32 个非空行，长度为均值的 32 倍。g 表示连续几个非空行一组。随机列从每块独立抽 32 行。末列把 g=1 的非空行从每 32 行中的首行移到末行。

| 均值 | 分派 | 等长 | g=1 | g=4 | g=16 | g=32 | 随机 | 移位 |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 线程 | 0.26↓ | 0.75↓ | 0.75↓ | 0.64↓ | 0.69↓ | 0.72↓ | 0.73↓ |
| 2 | 线程 | 0.28↓ | 1.10? | 1.11? | 0.95≈ | 1.03≈ | 1.04≈ | 1.08≈ |
| 4 | 线程 | 0.30↓ | 1.71↑ | 1.78↑ | 1.53↑ | 1.66↑ | 1.60↑ | 1.70↑ |
| 8 | 线程 | 0.43↓ | 2.67↑ | 2.78↑ | 2.41↑ | 2.64↑ | 2.44↑ | 2.64↑ |
| 16 | 线程 | 0.79↓ | 3.87↑ | 4.11↑ | 3.57↑ | 3.88↑ | 3.57↑ | 3.83↑ |
| 20 | 线程 | 0.72↓ | 4.25↑ | 4.61↑ | 4.07↑ | 4.52↑ | 3.92↑ | 4.23↑ |
| 32 | 线程 | 1.13? | 5.37↑ | 5.68↑ | 4.76↑ | 5.21↑ | 4.58↑ | 5.34↑ |
| 48 | 线程 | 1.42↑ | 6.40↑ | 6.37↑ | 5.45↑ | 6.01↑ | 5.29↑ | 6.37↑ |
| 64 | 线程 | 1.39↑ | 6.83↑ | 6.77↑ | 5.53↑ | 6.16↑ | 5.63↑ | 6.79↑ |
| 72 | 线程 | 1.22↑ | 6.99↑ | 6.93↑ | 5.88↑ | 6.52↑ | 5.70↑ | 6.97↑ |
| 73 | 整束 | 1.00≈ | 1.00≈ | 1.00≈ | 1.00≈ | 1.00≈ | 1.00≈ | 1.00≈ |

数字为合并版时间除以该输入父版时间。↑ 确认增时逾 20%，↓ 确认加速逾 1.10 倍，≈ 界内，? 未定，* 旧版对照不稳。 分派只看主机可见的平均长度、行数和对齐条件，同一行的选择保持不变。跨过均值 72 后回到整束处理一行。

扩到 63 对不同均值、行数、索引宽度和偏斜度的放置比较。从分散到成组，0 对由确认快变慢，0 对由确认慢变快。两端都独立通过判据才计入。

行间任务不均和地址序列都可能随位置改变。实验固定同一平铺数组和内存地址，没有用性能计数器区分两者。

数据与方法　[bags_grid.csv](../experiments/merge/bags_grid.csv) · [bags_pairs.csv](../experiments/merge/bags_pairs.csv) · [bags_cells](../experiments/merge/results/tables/bags_cells.csv) · [bags_pairs](../experiments/merge/results/tables/bags_pairs.csv)

---

<a id="rows-unused"></a>

## 一个不参与计算的尾元素能改变多少时间？

[#7021](https://github.com/pytorch/FBGEMM/pull/7021) 允许最后一个偏移之后留有索引。为两种视图分配同一数组，所有有效索引和偏移不动。一个视图恰好到最后一行，另一个多露出一个故意越界的哨兵。两者均不报警，哨兵保持不变。**主机用数组全长选择分支。**

| 准备 | 分支 | 对数 | 变慢 | 变快 | 两固定界内 | 同时满足 | 校正后 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 写后 | 改变 | 39 | 14 | 11 | 39 | 25 | 20 |
| 写后 | 保持 | 39 | 0 | 0 | 39 | 0 | 0 |
| 重复 | 改变 | 39 | 18 | 9 | 39 | 27 | 26 |
| 重复 | 保持 | 39 | 0 | 0 | 39 | 0 | 0 |

时间比的分子是长视图。两固定界内要求固定整束和固定线程的比值区间都在 (1/1.10, 1.10) 内。“同时满足”还需正常分派时确认变快或变慢。最后一列使用更严的同时界限。下面取 64 位、处在低门槛的四种行长。

| 行长 | 行数 | 正常分派 | 父版 | 固定整束 | 固定线程 | 交互 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 16384 | 0.85↓ | 0.97≈ | 0.97≈ | 0.97≈ | 0.88? |
| 16 | 32768 | 1.04≈ | 1.00≈ | 0.98≈ | 0.98≈ | 1.03≈ |
| 32 | 65536 | 1.06≈ | 1.00≈ | 1.01≈ | 1.00≈ | 1.06? |
| 64 | 65536 | 1.24↑ | 1.00≈ | 1.00≈ | 1.00≈ | 1.23↑ |

↑ 确认增时逾 20%，↓ 确认加速逾 1.10 倍，≈ 界内，? 未定，* 旧版对照不稳。 交互为合并版长短比除以父版长短比，在同一个随机块中计算。

当行长是 64 字节的倍数，令 C 等于 2,048 乘以行长除以所需 32 元素轮次的整数商。短视图在 2C 行触发线程分支，多露一个元素使整除检查失败，门槛降为 C。测试两个门槛各自的前、中、后三点。作者已注明尾元素可能改变路径。

数据与方法　[BAGS.md](../experiments/merge/BAGS.md) · [bags_pairs](../experiments/merge/results/tables/bags_pairs.csv) · [bags_contrasts](../experiments/merge/results/tables/bags_contrasts.csv) · [bags_effects](../experiments/merge/results/tables/bags_effects.csv) · [results/bags_sections.csv](../experiments/merge/results/bags_sections.csv)

---

<a id="rows-sum"></a>

## 独立归约实现如何处理少数长段？

FBGEMM [#6998](https://github.com/pytorch/FBGEMM/pull/6998) 报告某次数据整理跟踪中，每步归约核耗时从 1.06 降至 0.14 ms。调用次数和完整输入未公开。首两行复测 PR 的整数正确性用例，均为批量 3、7 段、其中两段空。下六行是自选等长输入。时间为写后单次图回放，单位 µs。

| 数值 | 段数 | 元素 | Y | 父版 | 合并版 | 新/旧 | 固定 1/旧 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| i32 | 7 | 1276395 | 45 | 2361.60 | 51.20 | 0.02↓ | 0.72↓ |
| i64 | 7 | 1276395 | 45 | 2979.33 | 54.27 | 0.02↓ | 0.59↓ |
| i32 | 1 | 16384 | 4 | 52.22 | 17.41 | 0.33↓ | 0.73↓ |
| i32 | 1 | 262144 | 64 | 699.90 | 18.43 | 0.03↓ | 0.71↓ |
| i32 | 7 | 114688 | 4 | 53.50 | 17.41 | 0.33↓ | 0.73↓ |
| i32 | 7 | 1835008 | 64 | 698.11 | 21.50 | 0.03↓ | 0.72↓ |
| i32 | 32 | 524288 | 4 | 54.27 | 19.46 | 0.36↓ | 0.75↓ |
| i32 | 32 | 8388608 | 64 | 731.39 | 56.32 | 0.08↓ | 0.75↓ |

旧代码每 256 个值归约一次。新代码先让线程累加，每个块做一次归约。Y 表示每段分配的块数。Y 大于 1 时输出先清零，各块原子累加。末列只让合并版每段使用一个块。↑ 确认增时逾 20%，↓ 确认加速逾 1.10 倍，≈ 界内，? 未定，* 旧版对照不稳。

| 集合 | 计时 | 慢 | 快 | 界内 | 未定 | 不稳 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原用例 | 写后 | 0 | 2 | 0 | 0 | 0 |
| 原用例 | 重复 | 0 | 2 | 0 | 0 | 0 |
| 原用例 | 主机 | 0 | 2 | 0 | 0 | 0 |
| 等长长段 | 写后 | 0 | 18 | 0 | 0 | 0 |
| 等长长段 | 重复 | 0 | 18 | 0 | 0 | 0 |
| 等长长段 | 主机 | 0 | 18 | 0 | 0 | 0 |

普通调用的主机时间包括分配、提交和结束同步。这里只测一次调用，没有重放上游整个数据整理步骤。18 项等长长段均纳入下表。

数据与方法　[SEGMENTS.md](../experiments/merge/SEGMENTS.md) · [segments_sources.csv](../experiments/merge/segments_sources.csv) · [segments_cells](../experiments/merge/results/tables/segments_cells.csv) · [segments_counts](../experiments/merge/results/tables/segments_counts.csv)

---

<a id="rows-threshold"></a>

## 同一个分派门槛，正反两种干预

对 [#6998](https://github.com/pytorch/FBGEMM/pull/6998) 设段数为 S。当总数由 4,097S−1 增为 4,097S 时，只给末段多一个值，平均长度的整数部分由 4,096 升至 4,097。反向实验保持 4,097S 个数不变，再加一个空段。已有输出逐一相同，新增输出为零。

| 干预 | 准备 | 分派 | 对数 | 慢 | 快 | 两固定均界内且变速 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| 多一个数 | 写后 | 改 | 30 | 0 | 21 | 21 |
| 多一个数 | 写后 | 同 | 8 | 0 | 0 | 0 |
| 多一个数 | 重复 | 改 | 30 | 2 | 8 | 10 |
| 多一个数 | 重复 | 同 | 8 | 0 | 0 | 0 |
| 多一个数 | 主机 | 改 | 12 | 6 | 4 | — |
| 多一个数 | 主机 | 同 | 4 | 0 | 0 | — |
| 多一空段 | 写后 | 改 | 30 | 10 | 0 | 10 |
| 多一空段 | 写后 | 同 | 8 | 0 | 0 | 0 |
| 多一空段 | 重复 | 改 | 30 | 8 | 2 | 10 |
| 多一空段 | 重复 | 同 | 8 | 0 | 0 | 0 |
| 多一空段 | 主机 | 改 | 12 | 2 | 6 | — |
| 多一空段 | 主机 | 同 | 4 | 0 | 0 | — |
| 前一格 | 写后 | 同 | 38 | 0 | 0 | 0 |
| 后一格 | 写后 | 同 | 38 | 0 | 0 | 0 |
| 空段对照 | 写后 | 同 | 38 | 0 | 0 | 0 |

S 不超过 2,048 时整数分支分别由每段 1 块切到 2 块，或由 2 块切回 1 块。另以更大段数或浮点保持原分派。前后两格同样增加一个数，空段对照从 4,097S−1 出发。

慢和快只比较合并版在操作前后两种输入。末列还要求同样的变动在强制每段 1 块和 2 块时都落在界内。主机计时没有强制分派。该控制不能分离清零、原子写入和并行度的贡献。

数据与方法　[SEGMENTS.md](../experiments/merge/SEGMENTS.md) · [segments_pairs](../experiments/merge/results/tables/segments_pairs.csv) · [segments_contrasts](../experiments/merge/results/tables/segments_contrasts.csv) · [segments_summary](../experiments/merge/results/tables/segments_summary.csv) · [results/segments_sections.csv](../experiments/merge/results/segments_sections.csv)

---

<a id="rows-graphs"></a>

## 换成真实邻接表，方向是否相同？

采用 Stanford SNAP 的 [Amazon 共购](https://snap.stanford.edu/data/amazon0302.html)、[高能物理引文](https://snap.stanford.edu/data/cit-HepTh.html)和 [Notre Dame 网页链接](https://snap.stanford.edu/data/web-NotreDame.html)。每个节点一行，保留空行、重复边和行内顺序。用同一图分别构造入邻居、出邻居。表内均用 64 位索引及写后计时。

| 图 | 方向 | 行数 | 最长 | 空行 | 查新旧 | 查排序 | 和新旧 | 和排序 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Amazon | 出 | 262111 | 5 | 4541 | 0.29↓ | 0.90? | 0.87↓ | 1.00≈ |
| Amazon | 入 | 262111 | 420 | 0 | 1.24↑ | 1.85↑ | 0.87↓ | 0.99≈ |
| HepTh | 出 | 27770 | 562 | 2711 | 3.97↑ | 1.73↑ | 0.92≈ | 1.01≈ |
| HepTh | 入 | 27770 | 2414 | 4590 | 6.63↑ | 2.09↑ | 0.93≈ | 1.07≈ |
| Notre Dame | 出 | 325729 | 3445 | 187788 | 6.91↑ | 1.53↑ | 1.16? | 1.00≈ |
| Notre Dame | 入 | 325729 | 10721 | 0 | 7.97↑ | 1.45↑ | 0.86↓ | 1.02≈ |

查对应索引检查，和对应整数归约。新旧比在编号顺序下比较落地版和父版。排序比只看落地版，按长度排序后除以编号顺序的时间。↑ 确认增时逾 20%，↓ 确认加速逾 1.10 倍，≈ 界内，? 未定，* 旧版对照不稳。 这里重排了整行，索引值的内存顺序也会变。

### 检查后紧接一次求和池化

| 输入 | 计时范围 | 配置 | 慢 | 快 | 界内 | 未定 | 不稳 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 邻接表 | 索引检查 | 18 | 14 | 3 | 0 | 1 | 0 |
| 邻接表 | 检查加 8 维 | 18 | 10 | 3 | 0 | 1 | 4 |
| 邻接表 | 检查加 64 维 | 18 | 11 | 3 | 0 | 2 | 2 |
| 合成 | 索引检查 | 28 | 12 | 7 | 7 | 2 | 0 |
| 合成 | 检查加 8 维 | 28 | 5 | 7 | 5 | 7 | 4 |
| 合成 | 检查加 64 维 | 28 | 3 | 5 | 5 | 13 | 2 |

同样的检查后接 FP32 EmbeddingBag，输出逐元素核验。模块的慢和快以 ±1% 为界，计时前恢复输入但不扫缓冲区。这是公开索引表和合成权重，未测整图网络、排序成本或服务延迟。

数据与方法　[bags_graphs.csv](../experiments/merge/bags_graphs.csv) · [bags_cells](../experiments/merge/results/tables/bags_cells.csv) · [bags_pairs](../experiments/merge/results/tables/bags_pairs.csv) · [segments_cells](../experiments/merge/results/tables/segments_cells.csv) · [segments_pairs](../experiments/merge/results/tables/segments_pairs.csv) · [sparse_transfer_inputs](../experiments/merge/results/tables/sparse_transfer_inputs.csv)

---

<a id="rows-transfer"></a>

## 从一个实现迁移结论，需要对齐哪些数据？

将两次改动的行偏移逐一核对，每轮 165 份数组均要求字节哈希相同。配对 63 个等长到偏斜、63 个偏斜只换位置和 12 个邻接表变序。一个算子检查索引，另一个累加有符号整数。两边的输入值、执行方式和数据地址不要求相同。

| 输入对 | 对比 | 对数 | 检查慢 | 归约慢 | 同慢 | 同快 | 相反 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 等长改为偏斜 | 新输入的改动 | 63 | 20 | 27 | 12 | 0 | 6 |
| 等长改为偏斜 | 合并版输入比 | 63 | 43 | 0 | 0 | 0 | 41 |
| 等长改为偏斜 | 新旧输入交互 | 63 | 28 | 57 | 27 | 0 | 3 |
| 偏斜只换位置 | 新输入的改动 | 63 | 24 | 27 | 14 | 0 | 5 |
| 偏斜只换位置 | 合并版输入比 | 63 | 0 | 0 | 0 | 0 | 0 |
| 偏斜只换位置 | 新旧输入交互 | 63 | 9 | 0 | 0 | 0 | 0 |
| 重排邻接表 | 新输入的改动 | 12 | 9 | 0 | 0 | 2 | 3 |
| 重排邻接表 | 合并版输入比 | 12 | 5 | 0 | 0 | 0 | 0 |
| 重排邻接表 | 新旧输入交互 | 12 | 3 | 0 | 0 | 0 | 0 |

前两列慢例分别按索引检查和整数归约统计。同慢、同快取两者交集。相反要求两边均确认且方向相反。三种对比分别计算新输入上合并版与父版的比值、合并版新输入与原输入的比值、两种实现的输入比值之比。

### 更严格的同时界限

| 输入对 | 对比 | 对数 | 检查慢 | 归约慢 | 同慢 | 同快 | 相反 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 等长改为偏斜 | 合并版输入比 | 63 | 40 | 0 | 0 | 0 | 37 |
| 偏斜只换位置 | 合并版输入比 | 63 | 0 | 0 | 0 | 0 | 0 |
| 重排邻接表 | 合并版输入比 | 12 | 5 | 0 | 0 | 0 | 0 |

上下两表均为每次计时前写 256 MiB。第二表在每组研究内部做同时校正，保留未定及对照不稳的分母。重复输入、多个排列和计时方案都不会增加独立 PR 的数量。

数据与方法　[SPARSE_TRANSFER.md](../experiments/merge/SPARSE_TRANSFER.md) · [sparse_transfer_pairs](../experiments/merge/results/tables/sparse_transfer_pairs.csv) · [sparse_transfer_summary](../experiments/merge/results/tables/sparse_transfer_summary.csv) · [sparse_transfer_switches](../experiments/merge/results/tables/sparse_transfer_switches.csv)

---

<a id="rows-verify"></a>

## 复核路径、数值和测量范围

**一轮无计时预检，另起三个进程实测。** 每个组和计时条件独立生成 31 个完整随机排列。每次调用先恢复共用的显存地址和内容。写后在事件前写入 256 MiB，重复则先调用同一张图。计时不含输入生成、编译、捕获和正确性校验。A100 上固定编译环境，不依赖硬件计数器。

| 研究 | 输入 | 分组 | 输出校验 | 计时样本 | 测量段总秒数 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 索引检查 | 438 | 126 | 20464 | 441564 | 250.9 |
| 归约 | 459 | 85 | 23160 | 475137 | 164.1 |

段总秒数为主机围住成组测量的耗时，含排队和准备。表内每个计时样本是一对事件或一次主机计时。校验包括各实现与多轮复核，不能当成独立样本。

**防止空操作。** 索引实验额外故意写入三个有效范围内的非法索引，要求逐一清零、警告计数恰好为三，未使用的尾部保持不动。下游求和池化用可精确表示的 FP32 权重，与独立整数前缀和比较。归约用例限制部分和范围，逐项检查输出和输入保护区。

**保留不确定性。** 先在随机块内取比值和差值。两次确认各取第 11 与 21 顺位，合并两份父版对照的最宽范围。另用第 3 与 29 顺位做同时检验。点估计取确认进程和适用对照的中位数均值。前一轮只作初筛。多重比较界限假定同一进程内各块的符号独立。

**实现范围。** 直接编译历史函数，保持固定绑定和工具链。同一落地版只改变主机分派时，索引检查 60 个、归约 11 个 SM80 设备代码段逐字节相同。额外的跳过空段对照会改变归约设备代码，另行标注。读者可在证据包中用标准库从原始记录复核。

数据与方法　[BAGS.md](../experiments/merge/BAGS.md) · [SEGMENTS.md](../experiments/merge/SEGMENTS.md) · [bags_records](../experiments/merge/results/tables/bags_records.csv) · [segments_records](../experiments/merge/results/tables/segments_records.csv) · [check_bags.py](../experiments/merge/check_bags.py) · [check_segments.py](../experiments/merge/check_segments.py)

