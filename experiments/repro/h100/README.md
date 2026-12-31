# H100 PCIe 复测

本机复测从 `c01e91f6` 出发。运行目录为仓库下的 `work/h100-825`，归档在 [NVIDIA_H100_PCIe](../../results/NVIDIA_H100_PCIe/RETEST.md)。工具只读取时钟。GPU 0 的图形核心和 SM 读数须为 825 MHz，显存读数须为 1593 MHz，功率上限须为 350 W。工具不要求设置显存锁，也不会在退出时重置任何时钟。

## 查看进度

[完整运行记录](../../results/NVIDIA_H100_PCIe/run/README.md)随本次复测结果一同归档。可以在新检出的代码库里查看全部命令计划、队列事件、模型子进程尝试及执行日志，无需原机的 `work/h100-825` 目录。

在仓库根目录打开新终端。以下检查不创建 CUDA 上下文。

```bash
source experiments/repro/h100/env.sh
python "$H100_TOOLS/progress.py"
tail -n 6 "$STUDY_RUN/state/events.jsonl"
cat "$STUDY_RUN/audit/coverage.csv"
```

`progress.json` 的 `measurement_scope` 单列 12 份有预检证据的硬件不兼容项和 112 份按要求跳过的记录。`coverage.csv` 保留原始目标数，`in_scope` 列和 `remaining.txt` 仅统计本轮范围。`matched_a100_s` 和 `matched_h100_s` 汇总同一批已匹配日志的记录时长，`outstanding_a100_s` 是其余可复测目标在 A100 上的记录时长。三项均不计入日志外的初始化时间。

`progress.py --full --snapshot` 会重新检查所有原始记录的摘要、代码、设备和时间顺序，并将完整文件复制到归档。写入中的 gzip 不计入完成数。遇到归档内容冲突时应保留原件、定位原因，另开运行目录。复核清单可在对应的归档目录用 `sha256sum --quiet -c SHA256SUMS` 检查，主研究的构建记录另用 `BUILD_SHA256SUMS`。

### 脱离测量目录检查整份归档

收尾快照包含[全目录 SHA-256 清单](../../results/NVIDIA_H100_PCIe/SHA256SUMS)。在仓库根目录可先检查归档，再用 Python 标准库从两卡原表重新提取 [CoaT 的 20 个主布局结果](../../results/NVIDIA_H100_PCIe/coat_primary.csv)。这两步都不需要测量副本。

```bash
(cd experiments/results/NVIDIA_H100_PCIe && sha256sum --quiet --check SHA256SUMS)
python3 -I -S experiments/repro/h100/coat_summary.py | cmp - experiments/results/NVIDIA_H100_PCIe/coat_primary.csv
```

在仓库根目录执行。第一条命令只需要 Python 3.11 及以上的标准库，逐份核对主研究、pilot 和迁移研究的 SHA-256 清单，检查漏列文件、重复记录和相互矛盾的摘要。它会显示这份快照的时间与覆盖范围。测量中途允许存在待测项，加上 `--complete` 则要求所有可复测目标都已归档。

```bash
python3 experiments/repro/h100/verify_archive.py
work/h100-825/env/bin/python experiments/repro/h100/verify_archive.py --rebuild --jobs 3
work/h100-825/env/bin/python experiments/repro/h100/verify_archive.py --rebuild --complete --jobs 3
```

第二条命令使用实验的 Python 环境和本地 Git，在临时目录恢复源码与补丁。它显式按 SM90 还原构建参数，从日志重新核对主研究的进程清单、硬件采样、计时覆盖和输入预测，重算 pilot 和迁移研究，再按 `TABLES-*.sha256` 指定的已完成阶段重建主研究的 `results/tables`。也可用同一版本依赖的新环境运行。

随后从仓库内 A100 原始记录和这份 H100 快照重建 `merge/device`、`merge/audit/inputs` 和两张模型数值核对表，按清单核对文件集合及每一份文件的字节，再运行已有报告对应的独立读取器。pilot 的外部敏感性分析会先校验[已发表的参考数值](../../pilot/results/published_h100.csv)，仅在临时目录中使用它。过程不下载模型、不启动 GPU 计时、不向归档或原始运行目录写入结果。旧版 benchmark 不在本次检查范围内。

第三条命令用于核验本轮收尾。`--complete` 核对主研究的 962 条不同命令、12 条驻留实验阻塞记录、68 条零尝试的跳过项和 87 条 pilot 命令。还要验证 family 到 CoaT 的启动顺序、156 个主研究分析阶段、21 个独立读取器、36 组设备对照和 18 组逐轮输入核对。读取器拆成多个独立调用时按入口名计数。`check_limits` 的算子与检测器检查都要通过，驻留干预仍按预检结果排除。

`--complete` 要求本轮 2,100 份目标全部有有效格式的原始日志。它会检查两份 NF4 初始化失败文件的固定摘要、子进程状态、后两轮初次退出原因、授权补测的顺序和范围，以及补测前后既有结果的一致性。可从[队列记录](../../results/NVIDIA_H100_PCIe/merge/audit/through_coat.jsonl)和[子进程尝试记录](../../results/NVIDIA_H100_PCIe/merge/audit/extras_attempts.jsonl)核实。

### 从原始记录重算

完成一组测量并刷新快照后，可在同一 CPU 环境中执行以下命令。预检对照需要第 10 条命令结束。历史对照还需要第 15 条命令结束。核心分析需要前 26 条命令结束。请根据已完成的组选择相应命令。

```bash
python "$H100_TOOLS/archive.py" probes
python "$H100_TOOLS/archive.py" history
python "$H100_TOOLS/tables.py" --stage rebuild mapping_rebuild
python "$H100_TOOLS/tables.py" --stage core replica cross
python "$H100_TOOLS/archive.py" cross
python "$H100_TOOLS/tables.py" --stage frontier review_coordinates simultaneous later_lineage warp
python "$H100_TOOLS/archive.py" frontier
python "$H100_TOOLS/tables.py" --stage framework lineage
python "$H100_TOOLS/archive.py" framework
python "$H100_TOOLS/tables.py" --stage sparse_transfer mapping
python "$H100_TOOLS/readers.py" check_bags check_segments check_mapping
python "$H100_TOOLS/tables.py" --stage unit functional
python "$H100_TOOLS/device_pairs.py" kernels review framework bags segments
python "$H100_TOOLS/tables.py" --stage parallel int4 radix scaled
python "$H100_TOOLS/archive.py" radix
python "$H100_TOOLS/tables.py" --stage suite submit
python "$H100_TOOLS/tables.py" --stage properties
python "$H100_TOOLS/tables.py" --stage geometry fw_dispatch
python "$H100_TOOLS/inputs.py" ort aten lanes lm framework properties geometry fw_dispatch
python "$H100_TOOLS/tables.py" --stage bounds
python "$H100_TOOLS/readers.py" check_limits --operators
python "$H100_TOOLS/inputs.py" bounds
python "$H100_TOOLS/archive.py" residency
python "$H100_TOOLS/tables.py" --stage topk_switch pd_rank
python "$H100_TOOLS/tables.py" --stage soft rollback
python "$H100_TOOLS/inputs.py" soft rollback
python "$H100_TOOLS/tables.py" --stage width
python "$H100_TOOLS/readers.py" recheck check_retention check_width
python "$H100_TOOLS/device_pairs.py" transport
python "$H100_TOOLS/tables.py" --stage snap packing gat
python "$H100_TOOLS/tables.py" --stage flash_tiles
python "$H100_TOOLS/device_pairs.py" flash_tiles
python "$H100_TOOLS/tables.py" --stage append
python "$H100_TOOLS/tables.py" --stage routing
python "$H100_TOOLS/tables.py" --stage chain predecessor preceding_inputs
python "$H100_TOOLS/tables.py" --stage dispatch_trace binding tile divisibility wan granule
python "$H100_TOOLS/tables.py" --stage review_fix split_grid decode_history
python "$H100_TOOLS/tables.py" --stage later_grid
python "$H100_TOOLS/readers.py" check_grid
python "$H100_TOOLS/tables.py" --stage criteria order_review
```

模型组各子研究完成后，再按以下组合重建依赖它们的报告。

```bash
python "$H100_TOOLS/tables.py" --stage iteration dtype joint
python "$H100_TOOLS/tables.py" --stage awq kv mechanisms
python "$H100_TOOLS/tables.py" --stage local index_effect recurrence
python "$H100_TOOLS/tables.py" --stage site_time fidelity deployment pivot
python "$H100_TOOLS/tables.py" --stage transfer
python "$H100_TOOLS/model_checks.py"
python "$H100_TOOLS/device_pairs.py" models
python "$H100_TOOLS/readers.py" check_core
```

对 `traffic`，先执行 `python "$H100_TOOLS/inputs.py" traffic` 将 12 份日志逐请求对齐并复核数值标记。等 `backend` 完成后再重算 `traffic` 与 `mix_decode`，此时读取器才有同一设备的模型元数据用于交叉验证。不能用历史 A100 文件补足这项依赖。

仅在 `gn_prefix --model unet` 的三条命令中，`run.py` 在子进程启动前设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 并在进程记录中注明。首次尝试在捕获第 58 张图时显存不足。[预检对照](../../results/NVIDIA_H100_PCIe/merge/attempts/gn_prefix_smoke_expand_1798596022721306936/comparison.csv)比对了同一顺序上的目标节点和其他节点。使用独立的预检输入、原有单组设计、相同模型实现和私有内存池。可用 `python "$H100_TOOLS/archive.py" unet_preflight` 从本次运行的隔离目录复核。预检和失败尝试不参与正式统计。

```bash
python "$H100_TOOLS/tables.py" --stage gn_prefix
python "$H100_TOOLS/readers.py" check_trajectory
python "$H100_TOOLS/archive.py" gn_prefix
python "$H100_TOOLS/tables.py" --stage factor_controls
python "$H100_TOOLS/tables.py" --stage stock position checkpoint catalog
python "$H100_TOOLS/tables.py" --stage anchors timeline device_review devices
python "$H100_TOOLS/tables.py" --stage augment
python "$H100_TOOLS/readers.py" check_augment
python "$H100_TOOLS/device_pairs.py" published
python "$H100_TOOLS/inputs.py" burst
python "$H100_TOOLS/tables.py" --stage burst
python "$H100_TOOLS/readers.py" check_framework
python "$H100_TOOLS/inputs.py" proposals
python "$H100_TOOLS/tables.py" --stage proposals
python "$H100_TOOLS/readers.py" check_limits --detector
python "$H100_TOOLS/tables.py" --stage tail_order
python "$H100_TOOLS/device_pairs.py" tail_order
python "$H100_TOOLS/tables.py" --stage vtrace
python "$H100_TOOLS/device_pairs.py" vtrace
python "$H100_TOOLS/tables.py" --stage shift
python "$H100_TOOLS/device_pairs.py" shift
python "$H100_TOOLS/readers.py" check_consumers --only vision tails choices ranks penalties
python "$H100_TOOLS/tables.py" --stage shift_full
python "$H100_TOOLS/device_pairs.py" shift_full
python "$H100_TOOLS/readers.py" check_consumers --only shift_full
python "$H100_TOOLS/tables.py" --stage soft_scope soft_round soft_pad
python "$H100_TOOLS/device_pairs.py" soft_scope soft_round soft_pad
python "$H100_TOOLS/readers.py" check_consumers --only numerators padding remedies
python "$H100_TOOLS/tables.py" --stage warper
python "$H100_TOOLS/device_pairs.py" warper
python "$H100_TOOLS/readers.py" check_consumers --only lm
python "$H100_TOOLS/tables.py" --stage bias_local
python "$H100_TOOLS/device_pairs.py" bias_local
python "$H100_TOOLS/readers.py" check_consumers --only local
python "$H100_TOOLS/tables.py" --stage bias_full
python "$H100_TOOLS/device_pairs.py" bias_full
python "$H100_TOOLS/readers.py" check_consumers --only full
python "$H100_TOOLS/tables.py" --stage zoo
python "$H100_TOOLS/device_pairs.py" zoo
python "$H100_TOOLS/readers.py" check_tile
python "$H100_TOOLS/tables.py" --stage spread
python "$H100_TOOLS/device_pairs.py" spread
python "$H100_TOOLS/inputs.py" guard
python "$H100_TOOLS/tables.py" --stage guard
python "$H100_TOOLS/inputs.py" mix
python "$H100_TOOLS/tables.py" --stage mix_support
python "$H100_TOOLS/inputs.py" mix_decode
python "$H100_TOOLS/tables.py" --stage mix_decode traffic
python "$H100_TOOLS/device_pairs.py" backend traffic
python "$H100_TOOLS/tables.py" --stage control_history
python "$H100_TOOLS/device_pairs.py" tuning
python "$H100_TOOLS/tables.py" --stage head_exact
python "$H100_TOOLS/device_pairs.py" decode_split decode_heads
python "$H100_TOOLS/tables.py" --stage score_path
python "$H100_TOOLS/device_pairs.py" score_path
python "$H100_TOOLS/tables.py" --stage score_fp
python "$H100_TOOLS/device_pairs.py" score_fp
python "$H100_TOOLS/tables.py" --stage flat
python "$H100_TOOLS/device_pairs.py" flat
python "$H100_TOOLS/tables.py" --stage deployment_budget device_model interventions
python "$H100_TOOLS/device_pairs.py" later_models sequences
python "$H100_TOOLS/tables.py" --stage sdpa_link
python "$H100_TOOLS/device_pairs.py" sdpa_internal
```

K2f 的[新设备预测](../../merge/ADDRESS_TRANSFER.md)沿用仓库已有的 `address_transfer --new-recording` 入口。先完成 `flat` 表格重建，等 `family` 的 21 个模型都完成第 0 轮，在第 2 轮开始前执行以下操作。已冻结的归档只运行不带 `--freeze` 的核验命令。首轮预测使用 6 个来源模型的局部计时和 21 个目标模型的调用形状及旧版耗时，不使用目标模型的新旧耗时差。K2f 是事先确定的分析规则在新硬件上的复测。

```bash
python "$H100_TOOLS/progress.py" --snapshot
python "$H100_TOOLS/address_forecast.py" --freeze
python "$H100_TOOLS/address_forecast.py"
```

冻结步骤只向计算程序提供两张来源表和 27 份第 0 轮日志。输入及预测摘要、UTC 时间记录在 `merge/forecasts/address.json`。核验时对照第三轮各进程在日志文件名中的开始时间。原 A100 的 588 行预测另存于原研究目录，复测脚本核对两卡的模型与形状字段。完成三轮后，`tables.py` 与 `verify_archive.py --rebuild` 还会把重建得到的 588 行预测和本机事先保存的预测逐字节比较。

完成各组正式测量并刷新归档后，按以下顺序离线重算截至 CoaT 的结果。最后一条 `integrity` 需要本轮正式记录全部归档。

```bash
python "$H100_TOOLS/tables.py" --stage address_transfer
python "$H100_TOOLS/device_pairs.py" family
python "$H100_TOOLS/tables.py" --stage prefill checkpoint_forward
python "$H100_TOOLS/device_pairs.py" checkpoint_forward
python "$H100_TOOLS/tables.py" --stage prompt_geometry
python "$H100_TOOLS/tables.py" --stage long_transfer
python "$H100_TOOLS/tables.py" --stage reductions split
python "$H100_TOOLS/tables.py" --stage bnb
python "$H100_TOOLS/tables.py" --stage balanced
python "$H100_TOOLS/device_pairs.py" neighbors
python "$H100_TOOLS/readers.py" check_neighbors check_balanced
python "$H100_TOOLS/tables.py" --stage author rq_evidence
python "$H100_TOOLS/readers.py" check_author_orders check_rq
python "$H100_TOOLS/archive.py" closing_logs
python "$H100_TOOLS/inputs.py" coat
python "$H100_TOOLS/tables.py" --stage coat_layout public_chain
python "$H100_TOOLS/device_pairs.py" coat
python "$H100_TOOLS/readers.py" check_published check_published_points check_coat_layout
python "$H100_TOOLS/tables.py" --stage integrity
```

执行 `closing_logs` 前需等队列退出并刷新末次快照。它保留外层队列、作者顺序实验、CoaT 预检和正式测量的执行日志。CoaT 的逐轮对照将两卡的权重、图像编号、预处理、源张量形状与步长、种子、计时顺序逐项匹配。`kind=matched` 的 `match_input` 对应整模型输入，`match_native` 对应原生模型输出。`kind=key` 只比较每轮第一个批次在各 Softmax 调用点的实际激活值，两个布局共用一条记录。

#### NF4 权重准备失败和限定补测

bitsandbytes #1949 的 SmolLM2 在两次第 0 轮准备中都没有通过 `model.layers.0.self_attn.v_proj` 的 16 项码表相等断言。两份压缩文件只有 `env` 和 `configuration`，第 1、2 轮检查第 0 轮的 `done` 标记时退出。可在原运行目录用 `archive.py packing_failure`、`archive.py packing_dependencies` 和 `archive.py packing_recovery` 复核[失败记录与补测日志](../../results/NVIDIA_H100_PCIe/merge/attempts/bnb_packing)。

两个历史库的 64 元素 NF4 打包内核均在默认 CUDA 流启动，采集框架使用单独的流。H100 副本为这一个模型和 PR 增加了计时前在默认流准备权重并同步的分支。其他模型和两库的计时代码不变。此前已完成的 5 份 NF4 记录按 `provenance/pre_h100/bnb_scope.py` 的原始摘要核验。

获准后于 2026-12-31 02:39:45 至 02:48:06 UTC，在 neighbors 结束与 author 启动之间执行 `experiments.merge.extras --only 1949-smol17`。原控制器在组间快照锁上等待，补测沿用单卡排他锁和原有的三个种子。计时前 168 个投影均通过精确相等检查，三轮各有 9 个完整设置。其余 30 份已完成记录的摘要在补测前后完全一致。保留队列内原始失败事件和补测事件，`commands.csv` 记录最后状态和总尝试次数。

`bnb_report` 在完整数据上检查全部 18 份日志、54 组图计时和 24 组同步计时。补测前的[阶段性结果](../../results/NVIDIA_H100_PCIe/merge/attempts/bnb_subset)连同原来的 29 项清单归档。在两份特定失败记录的 SHA-256 精确匹配且其余 5 个 PR 与模型组合的 15 个文件名齐全时，可复核这份较早的 45 组图计时和 20 组同步计时。完整报告使用全部本机结果，并核对这 65 项既有结果未变。

视觉算子与模型实验的 `*_hashes.csv` 文件按输入位置去除跨 PR 和对照方案的重复记录。去重前先要求同一设备的重复项具有相同摘要。`match_*` 列为 1 表示两卡非空摘要一致，0 表示不同，留空表示缺失或空内容。`vtrace_coverage.csv` 的 `same_loss_label` 按同一算子位置核对两卡的回归判定。比较共同入选集合时同时筛选两列 `*_gate=1`。

`device/traffic_exposure.csv` 对原长度直方图重新加权，逐项核对两卡各自的有效权重、长度数和判定。`both_*` 是相同模型与长度在两卡同时满足该条件的权重，`gain_to_loss` 是从 A100 加速变为 H100 减速的权重，`joint_*` 使用全族校正。`device/traffic_impact.csv` 另列整模型抽样结果。带 `minus` 的行是同面板两种加权方式的差，以百分点计。先看 `classification`，无效行只保留估计值供核查。

`control_history` 会重建 `tuning` 和两组混合负载。原 A100 上有一次后端实验中断，H100 未遇到相同中断，因此该步骤在本机核对后结束，不产生历史中断的四张表。

检测器和驻留干预是两项独立研究。`--detector` 从原版 `check_limits.py` 单独调用 `detector()`，仅核验候选区域选择与检测器计时。核验结果不会计入驻留干预。`inputs.py proposals` 校验索引表中的两卡原始文件摘要，分别用各卡的实际编译信息核对图节点，再逐图比较特征层布局和计时顺序。

公开样例分析按各卡首轮和已发表样例的原门槛选取 PR。本机入选 18 项，原设备入选 17 项。只在入选集合发生变化时，额外按原冻结的 `neighbors_design.FRAME` 生成 `augment_fixed_panels.csv` 和 `augment_fixed_inputs.csv`，其中计时和回归判断均取自本机。`local_paired` 记录固定名单中的 PR 在本机是否通过筛选。固定网格的后续分析沿用原来的 17 项。单卡模板从原始记录读取设备名，H100 观测列使用 `h100_pcie_` 前缀。双卡表同时保留 `a100_` 与 `h100_pcie_`。

原 `check_published_points.py` 检验曾经发布的 A100 初版点估计与修订值。H100 没有此前发布的初版。移植后的独立读取器从本机四张来源表重算原公式的 552 个结果，再用其中三个 PR 的 128 个设置、384 个进程估计核查筛选轮和两轮确认的区别。用 A100 回测时重建的 552 个结果与原初版逐行相符，保留初版摘要及原有的 105 项修订检查。

`model_checks.py` 独立核验 195 对原始文件的摘要、设备、种子和逐条数值标志。对 `air`，同时要求配对与参考检查通过。对 `air_model`，还要求模型输出的 `same_logits` 为真。其他子研究使用记录的 `passed`。此处的失败按检查条目计数，是否纳入最终统计仍由各面板原有的汇总代码决定。

部分汇总还要等待同一张卡上的其他测量。模型组生成 `lookup`、`kv_history` 与 `group` 后，再运行 `tables.py --stage iteration dtype joint`。对照使用本次 H100 的原始记录。

`width` 会连同依赖的 `transport`、`index` 和 `retention` 一起重建。配对复测沿用 A100 的 6 个网格，按原判据从本机两轮确认的区间下界核对信号集合，允许网格中没有本机信号。对照表 `merge/device/transport.csv` 另列原 A100 的 11 个位置和本机筛选状态。

`archive.py probes` 对照两卡的 828 个保留输入，按研究组、PR 链接和输入编号匹配。表中 `valid_change` 为 H100 的有效标志减去 A100 的有效标志，取值为 −1、0 或 1。预检失败的输入也在此表中。

`archive.py history` 按原程序的预检规则核对三轮计时的文件和输入集合。未进入计时的输入保留在 `history/inputs.csv`，各轮的随机种子、顺序、检查数及新旧实现对参考结果的偏差见 `history/runs.csv`。每对的首个实现以 `o` 或 `n` 记录。无效计时不计算速度比。

主研究的 frontier 两卡对照需完成 ggml、ort、aten、lanes、lm 与 warp 组，包含 174 个独立 PR 和 2,367 个计划输入。`both_admitted` 和 `both_in_denominator` 分别标识两卡共同入选的 PR 和保留输入。

framework 是单独的 40 个 PR。完成框架组和复编译后，`archive.py framework` 核验开发输入入选条件、16 个保留输入及两轮确认区间。按 `phase` 区分直接调用与 CUDA Graph，分别统计 `both_in_denominator=1` 的逐输入判定。

稀疏实验和工作分配对照需要完成 bags、segments 和 mapping。独立读取器在临时目录里执行，运行前核对原始数据和已重建的表格。每个读取器使用 `python -I -S`，日志记录程序摘要和核验结果。生成结果表与执行独立复核可以分开进行。unit 和 functional 需要完成 testgrid。

`device_pairs.py` 使用原来的输入指纹生成器，按指定组对齐两卡的结果。它在临时目录中分别建立两张表，检查 A100 端与已有模板一致，验证每个指纹唯一、两端指纹集合和固定字段完全匹配，再在副本中追加 `h100_pcie_` 列。GH200 和 RTX 6000 Ada 的预留列保持为空。A100 仓库有九份冻结模板，另有 bags、segments 和 coat 的已完成结果及 `device_extra.py` 中的生成器。其余暂停的输入集不进入复测。后续每组需要先重算相应的 H100 结果表。

同时指定 `kernels review` 时还需已生成的 `archive.py frontier` 结果。工具核对两卡的筛选标记、确认结果和已提供的耗时比，将 A100 已入选 PR 的保留输入导出至 `merge/device/fixed_a100.csv`。选取 `comparable=1` 比较两卡的 `raw_label`，无需再按 H100 自身的入选标记筛选。每批输出有独立的 `SHA256SUMS-*` 校验文件。

`archive.py radix` 需要先完成 radix 和 scaled 并生成相应结果表。它逐项对照两卡的输入参数和已有摘要，按设备分别统计原始两版及合并前后两版的图节点是否相同。空白摘要表示该组未采集对应字段。

PyTorch TopK 的 `bounds` 可独立重算。`residency` 在正式测量前逐面板检查驱动静态驻留上限，沿用默认共享内存限制。在本机四个面板均不满足原设计。仅在四组预检均因指定的端点条件拒绝时运行 `archive.py residency`。它校验驱动属性、寄存器数、原始代码摘要、时钟和 12 条未执行命令，另将 A100 对应三轮的切换点纳入核对。其他错误不会归为设备不兼容。队列带 `--keep-going` 时会保留这些状态并继续其余工作，最终会以非零状态提示检查未完成项。

`inputs.py` 对选定的每组先校验两卡各份日志的 SHA-256，再核对输入位置、参数、轮次和种子。传入 ort、aten、lanes、lm 四组时，同时使用已归档的 `audit/workloads.csv` 生成 731 个 J–M 组位置的[逐轮匹配标志](../../results/NVIDIA_H100_PCIe/merge/audit/inputs/review_cells.csv)。J 组只记录前缀，K 组按 x、权重和偏置比较，L 组按各算子定义的源数据比较，M 组按不可变输入比较。几何对照中，`x_fp32` 和 `reference_fp32` 是转为单精度后计算的摘要，`indices` 使用等价的展平索引。仅在两卡都记录了相应摘要时输出 0 或 1。

`tables.py` 先检查快照原始记录的设备、文件集合及 SHA-256，再调用研究原有的分析程序，按依赖顺序在两个空目录中分别重算。两次结果的文件集合和内容都相同时才写入 `merge/results/tables`，并生成 `merge/TABLES-*.sha256`。已有的同名表格必须逐字节相同。

本机 pilot 运行时可执行 `python "$H100_TOOLS/pilot_audit.py" --preview`，只读核对已完整的原始文件。归档完成后去掉 `--preview`，核对两张卡的 649 个文件、运行清单及 H100 存档摘要，并生成 `pilot/audit/coverage.csv`。每条计时记录对应一批，`common_batches` 对记录中的配置逐字段匹配并保留重复次数。`same_batch_sequence` 比较批次顺序，一致且有计时的文件再用 `same_arm_order` 比较每轮实现顺序。这些字段无法证明浮点输入逐元素相同。

本机 pilot 完成归档后才能运行 `tables.py --stage pilot_overlap`。它会在两个临时目录中各自检查并使用 H100 的 57 份 pilot 记录。每份记录都要有归档摘要、H100 设备名、完整结束标记和符合本轮设置的时钟记录。原始 A100 引用留在测量副本中，不会进入这一步的计算。

本机曾在 TileLang 0.1.6.post1 的直接卷积上阻塞。使用 `python "$H100_TOOLS/archive.py" runtime_attempt` 可从本轮 `quarantine` 中核对[未完成的首次尝试](../../results/NVIDIA_H100_PCIe/pilot/attempts/runtime-old0)。正式运行在同一张 H100 上只对旧运行时的 `conv2d` 写入 `unsupported`，按原先一次捕获、两轮各 21 个计时块和两次热身消耗随机序列。两个版本其余算子的种子和实现顺序可从原始记录逐批复查。复测自 18:49 UTC 起由同一 tmux 服务器名下的 `resume` 会话接续。

pilot 的 `external_coverage.csv` 中，`eligible` 和 `baseline` 取自本机，原有的四个 `h100_` 列均来自 IBM 发布的历史数据。外部组的 18 次直接对照必须全部有效，才能给该 PR 标注准入和回归。后续的固定形状、补充输入与时限实验保留全部 A100 预选任务。本机未取得完整判定的 PR 保留原始测量和开销，依赖该判定的列留空。时限汇总的 `prs` 为可判定 PR 数，出现缺失时另列计划数 `scheduled` 和缺失数 `unscored`。主研究的 `complete_pilot` 沿用原始入组框架中的历史状态。

## 范围和顺序

* 主研究按 [A100 收尾清单](../../merge/RQ_EVIDENCE.md) 确定原始范围。驱动补入两个 mapping 命令，排除 57 条暂停命令。首段 26 条，后段 1,016 条。每条命令可启动多次测量或仅执行检查。原库 2,232 份日志中 6 份已被替换的原生对照、撤回的 #1174 的两份记录无需重测。原始文件名对照目标为 2,224 份。
* 按本轮要求，以后段计划第 948 条 `0938-coat-coat_suite` 为终点，包含前一条 CoaT 预检。[`stop-after-coat.json`](../../results/NVIDIA_H100_PCIe/merge/audit/stop-after-coat.json) 记录后段全部命令标识的顺序摘要和 68 条跳过项。它们涉及 forward_clock、MLP 预检、light、greedy、routed_models 和 NMS 系列，合计 112 份原始文件。MLP 仅有预检。另扣除 12 份驻留干预，目标为 2,100 份。
* 首段保留原实验顺序。后段优先运行独立的 I–M 算子组及控制实验，保留组内的随机种子、输入和三轮运行顺序。新进程的实际开始与结束时间、命令及失败信息写入 `state/events.jsonl`。所有测量串行运行。准备和复编译进程看不到 CUDA 设备。
* RQ2 专项独立运行。PR 重合标签来自 `transfer/reference/change_index.csv`。计时只取副本新生成的原始日志。另有两套独立目录复现早期工作，`early` 用于 pilot，`legacy` 用于 ViperBench、调优和旧版实验。三者均不计入主研究文件覆盖率。
* 按本轮授权范围，旧版硬件计数器采集与汇总均跳过。队列不调用 `ncu_counters.sh` 或 `consolidate_ncu.py`。常规频率、功耗及温度读数保留。
* 本轮从 2026-12-29 06:08 UTC 起按用户决定跳过剩余旧版基准和补测。`state/skip-legacy` 记录范围，`state/include-legacy` 已撤下。已归档的数据可用 `python "$H100_TOOLS/legacy_report.py"` 离线检查。默认 22 个测试入口只检查 TileLang。此前已为 Triton 准备同名用例的代码，该补测已取消。
* 旧版和 pilot 的父进程在子进程开始、结束和运行中每约 5 秒通过 NVML 读取时钟、功率与温度。数据保存在各自的 `clocks` 目录，文件名与命令日志对应。读取不设置频率。
* 本轮保留 `state/include-pilot`，在 models 后执行独立的 pilot。单独选择组时不插入早期研究。用 `python "$H100_TOOLS/supplement.py" pilot` 打印清单。

## 复制和准备

`port.py create` 只接受尚未存在的子目录。原文件和目标文件的 SHA-256 见同目录下的 JSON 清单。在新工作区使用以下步骤，避免在已有测量目录重复安装、编译或覆盖记录。

```bash
export STUDY_RUN="$PWD/work/h100-new"
tools="$PWD/experiments/repro/h100"
python3 "$tools/port.py" create "$STUDY_RUN"
python3.12 -m venv "$STUDY_RUN/env"
source "$STUDY_RUN/env/bin/activate"
export MERGE_DATA="$STUDY_RUN/data" MERGE_CACHE="$STUDY_RUN/cache"
export PILOT_DATA="$STUDY_RUN/assets" CUDA_VISIBLE_DEVICES=''
cd "$STUDY_RUN/source"
bash experiments/merge/install.sh
source "$tools/env.sh"
python -m experiments.merge.prepare check
python -m experiments.merge.prepare sources
python -m experiments.merge.prepare models
python -m experiments.merge.prepare verify-sources
python -m experiments.merge.prepare build
python -m experiments.merge.mapping_build
python "$H100_TOOLS/lineage.py" prepare
python "$H100_TOOLS/lineage.py" framework
python "$H100_TOOLS/lineage.py" bindings
python "$H100_TOOLS/lineage.py" ggml
python "$H100_TOOLS/predictions.py"
python "$H100_TOOLS/port.py" verify "$STUDY_RUN"
```

本次使用同一套固定版本，将 prepare 的构建分成独立的 CPU 批次。原生 53 个扩展的记录见 `results/builds.csv`，其余批次含失败尝试见 `audit/build_stages.csv`。模型资源中跳过了仅用于暂停实验的 unflagged_assets。额外按正序和逆序执行 checkpoint_layout，核对模型文件和参数坐标。独立编译复查使用新的 `rebuild/source` 和空缓存，保留原测量二进制。

`lineage.py prepare` 使用独立的 Git 数据库补齐已固定的 PR 提交和源码对象。后三步沿用测量时的编译选项，分别核对框架绑定、ONNX Runtime 和 ATen 绑定、GGML 算子。核对结果落在 H100 副本的 `experiments/merge/results`，与原 A100 编译记录分开。所有命令均须隐藏 CUDA 设备。

## 核对及执行

先在仓库根目录打印原始计划。只有指定 `--run` 才会执行。本次运行的 `state/stop-after-coat.json` 对 `--run` 生效，包括显式指定组的调用。CoaT 正式命令完成后，驱动拒绝继续启动实验。请勿在原 A100 目录运行其时钟脚本。此处只通过新副本的 `locked.sh` 获取排他锁和检查硬件。脚本识别本机 GPU UUID，换卡须重新标定和检查移植清单。

```bash
bash experiments/repro/h100/queue.sh --phase initial
bash experiments/repro/h100/queue.sh --phase following
bash experiments/repro/h100/queue.sh --phase initial --run --keep-going --snapshot
bash experiments/repro/h100/queue.sh --phase following --run --keep-going --snapshot
```

本机首段直接使用等价的 `run.py --group released probe history gates cross ci`，后段由 `tmux -L dsl-h100-825` 中的 `following` 会话等待同一把锁。日志保存在 `logs/run-primary.log`、`logs/queue-*.log` 和 `logs/measure/`。某些原始程序本身会记录失败输入并正常退出，因此必须同时看原始记录和状态日志。对无效、性能不稳定或未达到预期的有效测量保留原始结果。只在确认了环境或执行错误后将完整尝试转存到 `quarantine`，再恢复对应任务。已完成的记录不会重新计时。

恢复已有目录时，若有 `audit/residency_preflight.csv`，队列先回读驱动返回值、当前源文件与原始错误日志，再核验存档的 9 项摘要。验证通过后沿用已有的 12 条 `blocked` 记录，不重复发起相同的预检。若证据不一致，队列会停止。

本轮在 family 组进行期间确定终点。2026-12-30 22:00:21 UTC 最后一条 family 命令 `0872` 正常结束，完成快照并确认 GPU 空闲后结束旧调度进程。22:00:30 UTC 从原计划下一条 `0906` 继续。接续的 33 条命令逐条匹配原始计划，组参数为 `--group prefill checkpoint_forward prompt_geometry long extras neighbors author coat`。该命令列表与停止清单共同限定本轮终点。

2026-12-31 05:38:21 UTC，CoaT 正式进程正常结束，随后只进行了 CPU 归档和复核。核对[队列原始输出](../../results/NVIDIA_H100_PCIe/merge/audit/queue/queue.log)时需注意两点。

* 原调度进程保留了 `0933-extras-extras` 首次运行的错误信息。它在末次快照后打印了这条历史失败。单独补测的三份结果可在[子进程记录](../../results/NVIDIA_H100_PCIe/merge/audit/workers.csv)和[启动顺序](../../results/NVIDIA_H100_PCIe/merge/audit/through_coat.jsonl)中核对。
* 旧版 `queue.sh` 退出时先运行了 `date`，再读取 `$?`，导致退出行只记录了 `date` 的状态。用退出码 1 和 17 均可复现误记为 0。已改为在生成时间戳前保存退出码，并用 0、1、17 和 `set -e` 下的命令失败分别核验。归档中的原始输出未改写。最终检查依据每个任务的结束事件、独立进程日志及原始记录。

查看 `audit/workers.csv` 可分辨 `models` 和 `extras` 内部的进度。两组的计划顺序取自 A100 进程日志中各任务首次出现的位置，本机首次启动位置根据已写完的进程日志计算。运行中尚未记录退出的进程没有该值。原始文件的完整性和命令退出状态分别在 `inventory.csv` 和 `commands.csv` 核验。

## 移植约定

* I–M 组原始网格的 22 个起点固定。干预汇总按 `frame`、PR 和输入编号与 H100 确认回归取交集，并逐项校验 URL、计时方式和参数。若集合发生变化，`grid_origins` 记录被原网格覆盖的本机回归数，`grid_pairs` 记录其中两端方向均复现的数量。缺少原网格时 `one_change` 留空。分组覆盖率使用本机入选和回归数。原案例注释仅保留在相应 PR 上。用移植后的程序从 A100 日志重算干预与 RQ 证据，19 张表逐字节一致。
* 混合负载 U 和 U2 保留 [6 个预测端点](../../merge/mix_forecasts.csv)和 [2 个解码端点](../../merge/mix_decode_forecasts.csv)，不重选输入或重新拟合。每轮核验预测文件的协议及日志摘要。H100 的 `mix_local_endpoints.csv` 与 `mix_decode_local_endpoints.csv` 分别从本机的 `model_baselines`、`backend_runs` 读取对应观测。预测值和本机端点分列。对原设备使用原 SM80 启动检查程序，移植后的离线分析可逐字节恢复全部 10 张 A100 混合负载表。

* H100 使用 SM90 编译，早期 TileLang 两套版本使用 SM90a 运行镜像。A100 设计的 108 SM 边界输入保持不变。另存 `h100_*.csv` 表达 114 SM 下的调度预测。LMDeploy 的 CUDA 图核验按实际设备验证。CUB 分别核对两端真实的 SM90 分发。动态共享内存驻留实验先逐组运行原始预检，不满足 4 到 3 块的协议时保留失败证据。
* [mapping 原协议](../../merge/MAPPING.md)要求有实际工作的线程块覆盖至少 90% 的设备 SM。H100 按 114 个 SM 计算，分析脚本与独立读取器均要求至少 103 个，A100 的 108 个 SM 对应至少 98 个。此项在 mapping 运行前确定。原始输入、线程块分配及时间判据保持不变。
* `source/experiments/merge/provenance/pre_h100` 只为解析原协议的文件摘要保留历史版本。prepare 引入的历史 pilot 引用、published_h100.csv 和迁移实验重合标签都不能作为新计时。早期 pilot 的本次时钟条件也与原来的未锁频试验不同。
* 后续交叉网格保持 A100 最初选定的 10 个 PR、22 对端点与 82 个设置。`reference/a100_grid` 单独保留 `workload_index.csv` 和 `review_coordinates_inputs.csv`，供核验这些端点的来历。该网格的复测只回答这些固定设置在 H100 上的表现。是否在 H100 上通过首次筛选由本机各组计时另外判定。
* 同一参考目录的 `topk_native.csv` 用于核验 A100 默认计时器首轮选出的五个形状。H100 的 submit 保留这五项和三个对照，`submit_selection.csv` 将各卡当轮耗时比与告警分别列出。先对齐 42 个形状及重复次数，再检查 96 份本机提交记录。H100 上框架预算分析分别从开发准入和公开样例重算入选集合。两项移植已在原 A100 数据上复核，原八张分析表逐字节一致。
* 早期 pilot 的 `reference/a100_orders/baseline_checks.csv` 仅投影历史输入标识、准入和基准选择列，用于复原 144 个固定测试顺序、16 个静态编译对照以及补充输入面板。各个固定基准的确认状态取自本机三轮测试，H100 的实际准入单独计算。编译版本对照按日志里的设备选择 SM80 或 SM90a，并逐个核对计时镜像的 SHA-256。
* LMDeploy #3465 使用两版源码实际选择的 `_kernel_meta_sm9x`。在后续 64 和 128 维控制中，旧实现用 8 个 warp，因此 `flash_tiles` 中 `old` 和 `aa` 用 8 个 warp，`warp` 对照用 4 个。保留全部六种配置和七个实验臂。跨卡对照时按分块、warp 数与流水级数配对。后端核验保留图中的网格和线程数检查，用共享内存区分同为 256 线程的两端，逐层核对混合配置。每块上限按 [NVIDIA Hopper 调优指南](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) 的 227 KiB 核验。
* 主分析仍核对 174 个独立 PR、2,367 个计划输入及 2,170 个保留输入的位置。各设备的有效、入选、回归和实际纳入的输入数由本机结果决定。移植后的核验将这些数量与独立生成的筛选表和逐 PR 清单对照，保留原有的阈值、重复次数、分位数及多重比较校正。用 A100 的 451 个原始文件复核后，[10 张相关表逐字节一致](../../results/NVIDIA_H100_PCIe/merge/audit/a100-index-check.log)。
* 旧基准的 roofline 比例采用 H100 PCIe 厂商额定峰值，显存带宽为 2.00 TB/s，稠密 FP16 Tensor Core 为 756 TFLOP/s。额定值不代表 825 MHz 下的实际可达上限。参见 [NVIDIA H100 PCIe 产品说明](https://www.nvidia.com/content/dam/en-zz/Solutions/gtcs22/data-center/h100/PB-11133-001_v01.pdf#page=8) 和 [NVIDIA Hopper 白皮书第 20 页](https://cdn.accentuate.io/9652612989240/8161139785813/nvidia-h100-tensor-core-hopper-whitepaper-v1733245829426.pdf#page=20)。
