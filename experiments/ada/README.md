# 在 RTX 6000 Ada 上复现实验

基线为 A100 收尾版本 `c01e91f6fa420fbd8d82456286d7cc938f871fc7`。本目录对应仓库首页的 GPU 优化回退研究和 RQ2 补充实验。原论文 *Correct but Slow* 的早期实验独立保留。

- [中文结果与局限](REPORT.md) · [离线交互图](../../work/ada-675.html) · [可打印报告](../../work/ada-675.pdf)
- [迁移方案](PLAN.md) · [固定张量复测](FIXED_INPUTS.md) · [跨卡复测设计](BOARD_REPEATS.md) · [驻留块数实验](ADA_RESIDENCY.md)
- [Paddle #45312 在不同 SM 数下的内核选择](TOPK_SWITCH.md)
- [A100 测量范围](../merge/RQ_EVIDENCE.md) · [跨设备设计](../merge/DEVICES.md) · [RQ2 原协议](../transfer/README.md)

测量和分析共用同一组相对路径。仓库里的 `experiments/merge/results`、`experiments/merge/attempts` 和 `experiments/transfer/results` 始终作为只读 A100 对照。新记录放在 [results/](results/)。所有命令从仓库根目录开始，使用 Bash。Python 断言是数据检查的一部分，请保留。

在本机独立检出上面的基线后，[A100 主研究](../../work/merge-a100.zip.sha256)和 [RQ2](../../work/rq2-transfer.zip.sha256) 两份原始压缩包均能重建并通过发布时的 SHA-256。要复核旧包的散列值，请在该提交下生成。压缩包包括当时的分析代码。当前分支另外修正了两处复核工具。

- [分析源码查找](../merge/audit.py)在多份内容完全相同的历史文件中优先选取原清单使用的 `residency1` 路径。原先按目录遍历顺序选择，在本机 XFS 上会指向另一份相同内容的副本。
- [跨卡键核查](../merge/check_device_keys.py)允许只检查收尾时已有的九张表。后续模型表的 `extra_ratio` 按原定义为有符号增量百分比。只有该字段允许负值或零，其他耗时比仍要求有限且为正。

## 在 CPU 上复核

只看结果可以保存 [交互图](../../work/ada-675.html) 后直接打开。数据和脚本均内嵌。主表中 `ratio1` 和 `ratio2` 比较各设备自己的新版与旧版，低于 1 代表新版更快。开发集筛选使用倒数方向的加速比。

本机默认的 `python` 是 3.13。以下命令使用 3.12.3。如果 `python3.12` 尚未加入当前终端的搜索路径，可先从本机已安装的 uv 解释器中选择它。

~~~bash
export PATH="$(dirname "$(uv python find --offline 3.12.3)"):$PATH"
python3.12 --version
~~~

~~~bash
python3.12 -S -m unittest experiments.ada.test_ada experiments.merge.test_device_keys
python3.12 -S -m experiments.ada.verify --checksums
python3.12 -S -m experiments.ada.verify
python3.12 -S analysis/ada/check_explorer.py
python3.12 -S analysis/ada/report.py --check
~~~

`--checksums` 只复核发布文件的 SHA-256。默认模式额外审计设备、时钟、预检、输入、随机顺序和排除项，重算主研究、固定张量与四卡复测，核对 RQ2 已发布判定及配对表，并检查下游表的指纹、原始字段和有效性。它不导入 PyTorch，也不需要 GPU、权重或网络。

完整复核还会在临时目录重新生成任务分配，重放两个研究的 CPU 分析，执行 [25 个独立核查程序](../merge/a100_readers.txt)，重新生成所有跨卡表，并逐字节对照 CSV。需要 Git 的 `apply` 子命令、Python 3.12.3 和 [两个 CPU 依赖](../merge/audit-requirements.txt)。临时目录应在仓库外，预留数 GB 空间。

~~~bash
python3.12 -m venv "$HOME/ada-audit-env"
source "$HOME/ada-audit-env/bin/activate"
python -m pip install -r experiments/merge/audit-requirements.txt
python -m experiments.ada.panels --self-test
python -m experiments.ada.verify --full --jobs 4
~~~

`--full` 会在子进程中隐藏 GPU，隔离模型和编译缓存，限制 BLAS 的线程与 CPU 指令集以复现浮点输出。压缩分卷的成员独立校验。只查看任意一张下游表时，可先从 [索引](results/reports/index.csv) 查找，或使用以下命令解包到一个尚不存在的目录。

~~~bash
python -m experiments.ada.reports --unpack "$HOME/ada-report-tables"
python -m experiments.merge.check_device_keys --a100
python -m experiments.merge.check_device_keys --board rtx6000_ada \
    --compare experiments/ada/results/tables/device_models.csv
~~~

### 在另一台机器上复核

本机的 `work/ada-675.zip` 同时收录 Ada 实验与所需的 A100 原始记录。和 A100 收尾版一样，Git 保存单独的文件和压缩包校验值。要从当前版本重建压缩包，在仓库根目录使用 Python 3.12.3，保留原有的 PDF 文件。重新渲染 PDF 会改变元数据。

~~~bash
python3.12 -S -m experiments.ada.bundle
sha256sum -c work/ada-675.zip.sha256
~~~

在另一台机器解压到新目录，进入含 `FILES.sha256` 的目录执行 `sha256sum --quiet -c FILES.sha256`。上面的标准库审计和完整 CPU 复核都可在解压后离线执行。需要预装相应 CPU 依赖。包内不含权重、编译缓存或外部源码仓库。复跑 GPU 实验需要 Git 工作区。

## 找到原始记录

| 问题 | 入口 |
|---|---|
| 哪些 PR 入组或被排除 | [逐 PR 判定](results/tables/primary_changes.csv)、[不可用输入](results/tables/primary_exclusions.csv)、[不同分母](results/tables/primary_summary.csv) |
| 哪些输入改变方向 | [配对留出输入](results/tables/primary_inputs.csv)、[转移计数](results/tables/primary_transitions.csv)、[图中真实 TopK 路径](results/tables/topk_routes.csv) |
| Paddle TopK 改变线程块后，原来的顺序效应还在吗 | [按实际选择与固定特化分别比较](results/tables/paddle_topk.csv)、[原始图节点与随机块](results/merge/topk_switch/)、[独立的 48 项预检](results/diagnostics/topk_switch/) |
| 只改一个参数时，哪对输入仍然反转 | [主研究配对](results/tables/held_pairs.csv)、[按参数类别和筛选条件汇总](results/tables/held_pair_summary.csv)、[单独复测的补充网格](results/tables/single_axis.csv) |
| 如何从 CSV 回到原始计时 | [全部 2,367 个输入](results/tables/ada_workloads.csv) 的 `log0` 至 `log2` 对应 [merge/](results/merge/) 下压缩的 JSONL。用原始 PR、输入编号和计时阶段定位事件 |
| 从公开样例只改一个整数 | [2,422 条修改路径](results/tables/neighbor_edits.csv)、[2,284 个终点及整组复测条件](results/tables/neighbor_summary.csv) |
| 从公开样例追踪到模型 | [27 组筛选与 17 组固定面板](results/tables/public_panels.csv)、[8 个改动的 552 个模型配置](results/tables/public_models.csv) |
| llama.cpp 的测试用例如何按分支分类 | [原始菜单与实际捕获路径](results/tables/suite_routes.csv)、[测试清单结果](results/reports/suite_panels.csv) |
| llama.cpp 的默认计时与稳定重放有什么区别 | [42 个输入的默认计时](results/tables/stock_topk.csv)、[原定八个输入与两种容量](results/tables/submit_topk.csv)、[逐次调用与指纹](results/reports/submit_calls.csv) |
| torchvision 的 NMS 改动对检测器有什么影响 | [图像编号、输入哈希与顺序](results/tables/nms_images.csv)、[105 个整模配置](results/tables/nms_detectors.csv)、[独立核查程序](nms.py) |
| torchvision #8766 在分配边界附近是否改变方向 | [108 项对照](results/tables/nms_boundary.csv)、[按原实验计算的 141 对转移](results/reports/nms_heap_transitions.csv) |
| torchvision #8925 的对照从哪里选择输入 | [上游记录与切换调用数](results/tables/nms_inputs.csv)、[单独改变候选框上限](results/tables/nms_caps.csv)、[逐调用的数值检查](results/tables/nms_switches.csv) |
| 单次、连续调用和前序实现对计时有何影响 | [输入与随机顺序](results/tables/grouped_alignment.csv)、[逐输入两轮区间](results/tables/regime_inputs.csv)、[13 组计时方式](results/tables/regime_summary.csv)、[连续调用汇总](results/reports/chain_summary.csv)、[前序实现对照](results/reports/predecessor_decisions.csv) |
| 相同种子是否产生相同输入 | [原始顺序与哈希](results/tables/primary_alignment.csv)、[固定张量哈希](results/tables/fixture_alignment.csv)、[替换 K/M 后的重算](results/tables/fixed_inputs/primary_summary.csv) |
| LayerNorm 遇到地址限制时，旧设备的代价预测能否沿用 | [42 个配置与两种计时方式](results/tables/address_transfer.csv)、[共同有效配置的误差](results/tables/address_accuracy.csv)、[本机全量评估](results/reports/address_summary.csv) |
| 同型号不同卡是否一致 | [单卡汇总](results/tables/replica_summary.csv)、[逐 PR](results/tables/replica_changes.csv)、[逐输入](results/tables/replica_inputs.csv)、[各卡实际文件](results/tables/replica_schedule.csv)、[逐轮输入和随机顺序](results/tables/replica_alignment.csv) |
| 哪些输入只有一部分卡确认回退 | [四卡判定的一致性计数](results/tables/replica_agreement.csv)、[每轮下界对应的计时块和监控会话](results/tables/replica_boundaries.csv) |
| 同一个随机种子为何还有计时顺序差异 | [llama.cpp #18362 逐轮检查](results/tables/replica_scan.csv) 记录初次检查失败、捕获后检查失败及进入计时三种路径。按实际提前返回的位置重建随机数序列。按[原协议](../merge/GGML.md)，这个 PR 始终只作诊断 |
| 模型及控制实验是否覆盖 | [键的覆盖](results/tables/board_coverage.csv)、[标签转移](results/tables/board_transitions.csv)、[CPU 报告](results/reports/index.csv) |
| 模型里怎么从局部变到整体 | [局部、单处和全部替换的配对区间](results/tables/model_changes.csv)、[按计时范围看转移](results/tables/model_transitions.csv) |
| Liger GroupNorm 的位置是否相同 | [412 个位置与两种局部排序](results/reports/rollout_local.csv)、[相同替换集合的计时](results/tables/groupnorm_placements.csv)、[逐位置前缀](results/tables/groupnorm_prefixes.csv)、[图重放与直接调用的对照](results/tables/groupnorm_effects.csv) |
| Gather 如何由局部计时决定整模型方案 | [16 个模型的固定选择](results/bias_choices.json)、[局部与整网的先后次序](results/tables/bias_freeze.csv)、[2,112 个局部对照](results/tables/gather_local.csv)、[528 组选择](results/tables/gather_choices.csv)、[896 个整模对照](results/tables/gather_models.csv) |
| 混合请求比例的转折点能预测吗 | [每组八次调用](results/tables/mixture_programs.csv)、[原预测的两侧是否转向](results/tables/mixture_predictions.csv)、[全部调用顺序与路由对照](results/tables/device_sequences.csv) |
| 权重打包时新旧版本使用相同的 NF4 码表吗 | [分模型和轮次核对](results/tables/nf4_setup.csv)、[原始协议](../merge/BNB.md) |
| RQ2 如何判定 | [每卡四项检验](results/tables/transfer_summary.csv)、[逐实现](results/tables/transfer_labels.csv)、[逐输入](results/tables/transfer_inputs.csv)、[四卡独立原始记录](results/transfer/) |
| 缩窄每行线程数和分拆任务的作用 | [四个历史实现与干预端点](results/tables/mapping_endpoints.csv)、[固定对照的两种准备方式和三套区间](results/tables/mapping_changes.csv) |
| FBGEMM 的输入排列与主机分支 | [逐轮行首偏移摘要](results/tables/sparse_inputs.csv)、[同行数的布局对照](results/tables/sparse_pairs.csv)、[配对判定转移](results/tables/sparse_transitions.csv)、[多露出一个未读取的索引](results/tables/unused_suffix.csv) |
| GPU、时钟与版本 | [主机与工具链](results/host.json)、[设备摘要](results/tables/hardware.csv)、[逐文件](results/tables/records.csv)、[逐监控会话](results/tables/traces.csv)、[NVML 原始采样](results/monitors.zip) |
| 原生库能否从空缓存重建 | [编译缓存的两次清单](results/native_products.csv)、[逐文件对照](results/tables/native_rebuild.csv) |
| 送审版本与落地版本的代码如何核验 | [固定源码与重建程序](lineage.py)、[第二套环境的记录](results/review-build/)、[逐表对照](results/tables/review_build.csv) |
| 哪些任务实际执行 | [计划与归档对照](results/tables/schedule.csv)、[前期替换记录](results/tables/superseded.csv)、[被中止或排除的尝试](results/tables/interrupted.csv) |
| A100 的每张结果表迁移到了哪里 | [按文件名核对两台设备](results/tables/report_coverage.csv)、[Ada 下游表与 SHA-256](results/reports/index.csv) |
| 预警能否沿用另一张卡的首轮计时 | [按 PR 检查](results/tables/screening_prs.csv)、[逐阈值的漏报与其他报警](results/tables/screening_summary.csv)、[分析程序](screening.py) |
| 如何追溯重试与重跑 | [调度日志](results/dispatch/)、[任务与监控区间对照](results/tables/dispatch_summary.csv) |
| 其他计算进程出现时排除了哪些结果 | [占用区间](results/tables/host_windows.csv)、[全部排除与最终替换](results/tables/host_replays.csv)、[同机重叠](results/tables/host_overlap.csv)、[原始隔离记录](results/history/host-overlap/) |
| 复测期间的任务间隙如何观察 | [全机观察区间与扫描数](results/tables/host_watch.csv)、[事件记录与观察程序原件](results/history/host-watch/) |

每卡的调度记录保留原始输出路径和启动前的基础命令。预检后可能只传入通过的输入编号。同次调度可以产生多份日志，同一输出路径也可能对应被替换的尝试。校验按物理卡、路径和纳秒时间区间核对生效的监控会话。外层调度可能因等待其他任务延长，性能比只用内层计时样本。RQ2、容量探针和 Paddle #45312 的独立预检使用单独的入口，见逐文件清单。

自行分析时从 [records.csv](results/tables/records.csv) 的 `path` 列选择正式文件，再按 `monitor` 关联 [traces.csv](results/tables/traces.csv)。预检、诊断和失败记录均须按原研究规则处理。[history/](results/history/) 只保存被排除的证据，含部分完整日志。递归匹配整个 `results/` 下的压缩文件会混入这些记录。

#### 四卡回退判定的复核

每卡独立验证全部 174 个 PR。四卡对 163 个 PR 的资格、另 11 个 PR 的排除判定完全相同。结合开发集筛选和回退，169 个 PR 的状态一致。FlagGems #4304、llama.cpp #33137 和 ONNX Runtime #2628 只改变了是否通过筛选。vLLM #13321 和 FlagGems #4579 仅在 GPU 3 上确认回退。首次分配的 14 个回退 PR 在四卡上均复现。

固定 A100 筛选并要求四卡全有资格。1,507 条中 36 条的三分类判定随卡变化，其中 4 条涉及回退。[逐块证据](results/tables/replica_boundaries.csv) 对这四条输入的每张卡和每轮验证单列一行。`block` 是原始 `samples` 中从 0 起算的下标，定位排序后第 11 小的新版 / 旧版耗时比。并列时按原始下标取值。`above` 是 31 个配对块中比值严格超过 1.20 的个数，必须两轮都至少有 21 个才确认回退。`decimal_above` 把文件里的十进制微秒数直接按 5 × 新版 > 6 × 旧版复算，32 轮计数全部一致。

例如 #4579 的输入 8 在 GPU 3 上两轮分别有 23 和 25 个块超过门槛。两轮下界均来自 30.719999 / 25.599999，约为 1.200000008。显示时保留足够位数可解释判定，不能由这些尾数推断设备的实际计时精度。32 个会话的 4,895 个外层采样均未检测到其他计算进程。没有按某张卡的判定选择或排除结果。

A100 的 1,179 张表中，1,160 张在 Ada 上用同名表重算，9 张是配对模板。另 4 张只描述 [A100 上的中断历史](../merge/CONTROL_HISTORY.md)，6 张针对 [Ada 无法实现的驻留条件](ADA_RESIDENCY.md)。后两类都没有沿用 A100 的数据。Ada 单独增加 6 张驻留对照、21 张固定输入复测及 3 张局部计时和不可用项记录。由此 [reports](results/reports/index.csv) 收录 1,190 张表，配对模板另放在 [tables](results/tables/)。同名只表示分析对应，分母、可用性和判定按本设备的记录确定。

`device_*.csv` 沿用原键，只有 `rtx6000_ada_*` 一组字段写入新值。A100 收尾时已有的九张表共 11,430 个键。另有三组完成了 A100 测量，但收尾阶段没有单独发布配对表。我们用原始 `device_extra.py` 从 A100 表重建这些模板，放在 [additional/a100/](results/tables/additional/a100/)。对应的 Ada 表另存于 [additional/](results/tables/additional/)。各表单位有输入、阶段、对照或模型，不能合并成 PR 数。缺失、撤回、无效、未通过开发集筛选与有效但判定未定分别保留。

llama.cpp 的 [795 个测试输入](../merge/SUITE.md) 仍按 108 个 SM 的标签分层。第一次迁移时，设计检查也用了 Ada 的 142 个 SM，六次启动均在计时前退出。修复后，构造清单时用 108 个 SM，检查实际图节点时用物理卡的 SM 数。两卡三轮的输入顺序、种子和计时顺序全部一致。623 个输入的原始数据摘要三轮均一致，172 个三轮均不同。四条切换路径的 TopK 输入都属于前者。详见 [分支与输入摘要](results/tables/suite_routes.csv)。没有把这一组独立复测混入主研究。

Liger #1112 的位置干预固定 A100 的替换集合。两台设备的 8 组配置、412 个调用位置和节点签名完全对齐。若按本机局部计时重选，首轮加速至少 1.10 倍的调用位置会从 331 个增加到 359 个。新选中的 28 个位置仅用于诊断。相同位置的累加预测采用各设备自己的首轮增量和自身旧版整网基线，避免把 A100 的微秒数加到 Ada 上。

[llama.cpp 的提交窗口诊断](../merge/SUBMIT.md) 也保留原选择。原程序从同设备的默认计时首轮核对五个触发输入。迁移后用原 A100 表核对这五项，另行列出 Ada 在全部 42 个输入上的判定。两台设备实际测量的是相同五个输入与三个对照，两个容量下的输入指纹和提交顺序均按原键检查。

## 在这台机器从头重跑

### 1. 创建隔离的源码和环境

本机为四张 48 GB 的 RTX 6000 Ada，计算能力 8.9，142 个 SM。四卡已由用户锁在 675 MHz。以下入口不会设置或重置 GPU 时钟。只在新建的 SM89 源码副本中使用测量命令。原 A100 启动器包含改频操作，不能直接用于这次复现。

使用一个仓库外的新目录。安装和下载需要访问固定版本的 CUDA 发行包、Python 包、上游 Git 仓库和模型文件。本机使用 g++ 11.5。建议留出约 100 GB 空间，另给 Python 下载缓存和临时目录留出余量。编译和测量均无需 root 权限。

~~~bash
set -euo pipefail
export PROJECT="$PWD"
export ADA_ROOT="$HOME/ada-new-replication"
export CUDA_HOME="$ADA_ROOT/cuda-12.8"
mkdir -p "$ADA_ROOT/tmp"
export TMPDIR="$ADA_ROOT/tmp"
python3.12 -m venv "$ADA_ROOT/env"
source "$ADA_ROOT/env/bin/activate"
for folder in source source-core source-matched
do
    python -m experiments.ada.stage "$ADA_ROOT/$folder"
done
bash experiments/ada/prepare.sh toolkit
bash experiments/ada/prepare.sh install
bash experiments/ada/prepare.sh sources
bash experiments/ada/prepare.sh assets
bash experiments/ada/prepare.sh check
bash experiments/ada/prepare.sh build
bash experiments/ada/prepare.sh rebuild
~~~

已有 CUDA 12.8.1、nvcc 12.8.93 和 cuobjdump 12.8.90 时，可将 `CUDA_HOME` 设为其绝对路径并略过 `toolkit`。可选的本地安装按 [发行包清单](cuda-12.8.1.sha256) 核验压缩包。`stage` 在新副本中检查并应用 [SM89 补丁](sm89.patch)，保留原协议记录所指的旧文件，检查反向补丁可用。`source-core` 与 `source-matched` 是两套从空缓存重建的独立副本。`rebuild` 比较主构建、扩展构建与匹配对照的机器码。

[环境脚本](env.sh) 记录编译目标、动态库和软件叠加目录。[构建程序](builds.py) 默认仅打印计划。原生库的预编译缓存由四卡共用。运行时按物理 UUID 分开驱动、Triton 和 Inductor 缓存。TileLang 代码生成环境与运行主环境分开。详细版本见 [主机快照](results/host.json)。

完整构建还使用 `ldd -r` 检查 14 个独立程序。llama.cpp 的 6 个测试程序和 CUB 的 8 个用例生成器在独立进程中运行，[调度器](dispatch.py) 只给需要这些程序的五个任务组指定虚拟环境中固定版本的 CUDA 动态库目录。本批次 TopK 的前三次启动因缺少 `libcudart.so.12` 都在第一条计时前返回 127。三份空输出、失败记录、控制台和监控单独归档。复核时检查重跑使用相同卡、源码摘要、二进制、种子和实参。

发布版还从空环境另做了一次完整构建。可选的 [全缓存检查](products.py) 将每个原生文件的可执行 SM89 段按 cubin、段号、长度和内容摘要顺序比较，单列符号、主机代码和整文件的一致性。它不涵盖运行时生成的代码。本次两套缓存都还含已撤下的输入生成库 `ada-inputs/fixture.so`。此后的复现不再编译它，预计少一个文件和四个代码段。要复现此项，可在另一个私有目录独立做完前面的 `build`，将 `SECOND_ROOT` 指向它。归档前执行一次即可。

~~~bash
(
    cd "$ADA_ROOT/source"
    source experiments/ada/env.sh
    python -m experiments.ada.products "$MERGE_CACHE" "$SECOND_ROOT/data/cache" "$ADA_ROOT"
)
~~~

[全缓存清单](results/native_products.csv) 覆盖 588 个文件的 54,810 个 SM89 可执行段，两次构建的段内容与顺序一致。各文件都计入，其中 33,945 段来自 6 个独立的 llama.cpp 程序，这些程序复用了大量相同代码。符号摘要在 85 个文件的 6,861 段上不同，306 个文件的主机 `.text` 一致，整文件相同的有 5 个。第一份清单覆盖其中的 582 个文件。vLLM #13321 的提取程序初始化时写入头文件，会触发重新链接。[缓存快照比较](results/tables/native_history.csv) 将整文件差异与代码差异分开。运行 A 组同一编号时，调度器先取得该编号的文件锁再启动监控，审计程序检查跨卡时间段互不重叠。

[`sources` 和 `rebuild`](prepare.sh) 还会把送审与落地版本所需的固定 Git 对象放入单独的本地仓库，并复核 29 组来源对照。这里的 CPU 侧源码和编译检查保留了已撤回的 #18930，GPU 性能统计不含这项。若第二个目录也已完成 `rebuild`，可把七份清单一起归档。两套环境逐行比较了 1,798 个可执行段，全部相同。ggml 有 144 行符号摘要变化。对照里包括主构建已有的段，不可与全缓存直接相加。

~~~bash
mkdir "$ADA_ROOT/lineage-clean"
cp "$SECOND_ROOT"/source/experiments/merge/results/{fw_lineage_{objects,sections},later_lineage_{objects,sections,padding,ggml,cuda}}.csv "$ADA_ROOT/lineage-clean/"
~~~

### 2. 执行四卡任务

完整批次需要长时间保持进程运行。远程操作时可先在 `tmux` 中打开 Bash，激活上面的虚拟环境并设置相同的绝对路径。执行前确认四卡图形和 SM 时钟已锁在 675 MHz。以下命令不会改动时钟。

~~~bash
(
    cd "$ADA_ROOT/source"
    source experiments/ada/env.sh
    python -m experiments.ada.transfer smoke
    python -m experiments.transfer.binaries --second "$ADA_ROOT/transfer-clean"
    python -m experiments.ada.transfer time
    python -m experiments.ada.transfer score
    python -m experiments.ada.replay
    python -m experiments.ada.replay --run
    python -m experiments.ada.replicas --run
)
~~~

- RQ2 先运行全部预检。二进制核验会读取预检中的实际加载记录。GPU 1 为事先指定的主复本，其余三卡分别复测。各卡独立保留 11 个历史案例、预检和三轮计时。已发布批次按卡、按阶段打开监控，新入口也允许逐任务恢复，监控会话数量可能不同。
- `replay` 未加 `--run` 时写出并检查七份任务清单。加上 `--phase primary`、`--phase models` 或 `--phase controls` 可按阶段恢复。`--gpu 0 2` 只运行已分给这两张卡的任务。默认使用全部四张卡。完整的 PR 或模型面板始终分配给同一张卡，不会因某张卡先空闲而改派。
- 路由编号复核 `ci/ids` 在 GPU 2 上读取 GPU 3 写出的三份 `ci_router` 数据。统一入口会在所选队列结束后处理这项依赖。分卡恢复时先完成 GPU 3 的这三份测量。若缺少前置数据，可在数据齐备后单独执行 `python -m experiments.ada.dispatch secondary --gpu 2 --only ci/ids --run`。
- 八组 `nms_offset` 按对应检测模型的三轮记录选取请求。其中 `cap` 使用 `nms_cap/faster`，另七组使用同名的 `nms_models`。统一入口等各卡模型队列完成后再执行这些对照。分卡时先确认三轮源文件齐备，可用 `python -m experiments.ada.dispatch secondary --series nms_offset --run` 恢复。本次 GPU 1 的 `lite` 初次启动时，GPU 3 尚未生成输入。启动程序在打开本轮计时日志前退出，12 次监控采样均无计算进程。保留[原始失败记录](results/history/interrupted/1798450883009133416-1530557/)。复核会重建输入序列，逐项比较图像、配置、张量摘要和进入切换区间的实际调用位置。
- Paddle #72225 要先在全部四卡完成 16 个模型的 48 份 `bias_local`，再用每个模型的首轮局部计时决定整模型选择。统一入口在前置数据齐备后并行运行 `bias_full`。单独恢复时，在测量副本里按顺序执行 `python -m experiments.ada.dispatch secondary --series bias_local --run` 和 `python -m experiments.ada.dispatch secondary --series bias_full --run`。每份整模型日志均核对首轮局部文件的 SHA-256、分配及时间先后。
- `replicas` 是主比较之后增加的卡间敏感性分析。每个 PR 保留首次分配的那一份，只在另外三卡补测。不得把四卡的计时混入一个置信区间。
- 每个进程树绑定一张物理卡和对应 CPU 核。监控按约 200 ms 间隔采样，要求图形与 SM 时钟均为 675 MHz。存在计算进程且利用率达到 95% 时要求观测到 9,501 MHz 显存频率，未主动锁定显存。出现外部计算进程、危险温度或限速标志会阻止启动或终止本轮。
- 进程内的 `hw`、`hw_begin` 和 `snapshots` 中各实现的读数也分别检查。利用率达到 95% 时同样要求 9,501 MHz。逐文件与逐卡表中，`hw_busy` 是这些读数中的高负载点数，`registered_hw` 是全部进程内读数。外层监控另用 `busy_samples` 和 `samples` 统计。两种采样可能在时间上重叠，请分开解读。
- 调度器在提交前读取 NVML。遇到其他计算进程时，在计时区间外等待，连续两次确认空闲后再进入独占检查。若其他进程在计时中进入，整轮作废。等待时间不进入 CUDA 计时或监控时长。
- 新入口会跳过监控和结束记录都完整的结果。对已识别的瞬时监控中断，会保存失败尝试后在原卡有限次重试。数值检查失败和硬件资源不足保留在正式记录中，不能靠重跑挑选有效样本。若其他错误导致退出，检查 `$ADA_ROOT/log/queues` 及 `$ADA_ROOT/runs/gpu*/`。对未完成的文件连同 `by-device` 下对应硬链接和监控证据单独保留，修复后重新执行相应阶段。

#### 同机占用与隔离

2026 年 12 月 28 日有两次外部计算活动。按 UTC 计，保守排除区间约为 01:30:59 至 01:37:20 及 02:28:53 至 02:52:04。第一段涉及四卡，第二段仅在 GPU 0 检测到其他计算进程。正在执行的 7 个受影响任务立即终止。另有 58 次启动在提交前被阻止。GPU 3 还单独阻止过一次启动，此时前一轮刚被终止的本组进程仍在 NVML 中。三种记录均保存在 [失败尝试](results/history/interrupted/)。

我们在发现争用后增加了全机时间重叠检查，以降低其他卡共享主机资源的干扰。按每张受影响卡上最后一次干净采样到下一次监控确认空闲的区间取并集。由此另外隔离 21 个曾通过本卡监控的完整任务，包含处于首次恢复边界的三项。依据只有时间、卡号和进程状态。旧结果不进入任何估计。每份替换须使用原卡、同一命令、源码摘要及种子，且时间晚于原任务。复核会检查所有生效会话与上述区间无交集。有限频率的采样不能排除采样间隙内很短的活动。

7 次本卡中止和 21 次同机重叠对应 26 个不同路径。`gn_prefix/unet-1` 和 `author_orders/103314-2-uniform` 的第一轮替换仍处于排除边界，再次被隔离。按最终监控会话去重，26 份复测共 48,956 个采样点，检测到外部计算进程 0 次。满足高负载检查条件的 42,507 个采样点上显存频率均为 9,501 MHz。可用[交互图](../../work/ada-675.html)的“隔离与重跑”页按区间、显卡和原因查找证据。导出表中 `start_ns`、`end_ns` 指被排除的尝试，`replacement_*` 指正式复测。

03:00:57 UTC 起增加了一项独立的全机观察，覆盖本次恢复后的队列和任务之间的空档。观察程序每约 0.3 秒检查四卡计算进程的会话、父进程和工作目录，状态变化时立即记录，每五分钟写一次累计扫描数。保存的程序原件包含本次四个调度器的进程号。复核要求日志有正常结束记录，时间与计数递增，且全程无外部进程事件。此项检查只适用于日志中的观察区间。逐任务的原始 NVML 采样覆盖全部正式测量。

[独立核查程序](isolation.py) 读取被拒的监控原件并重建区间。新批次若遇类似情形，等对应卡的调度器空闲后，在复制出的源码目录执行 `python -m experiments.ada.isolation --gpu 0`（替换成实际卡号）查看受影响路径。对控制实验、测试清单和跨卡复测可加 `--quarantine` 把完整记录及其设备硬链接移入独立目录，再按原计划恢复。复测按原物理卡和预检顺序处理，并核对启动命令中的实际用例列表。对预期之外的任务，程序停止并报告路径。原清单、退出状态和监控保留在案。

#### 其余中断

逐条核对原始计时事件时，在 GPU 2 的 `kv_history/q3-0` 和 GPU 3 的 `fw_dispatch/38602-0` 中各发现一次高负载下的 9,500 MHz 读数。外部监控在这两次运行中均未发现异常。两份完整记录分别保存在 [GPU 2 的隔离目录](results/history/interrupted/1798397300084331690-882265/) 与 [GPU 3 的隔离目录](results/history/interrupted/1798439123357958082-1366807/)。对应原始行号和读数见各自的 `incident.json`。复核要求整轮在原卡重新执行，命令、种子和源码摘要完全一致。此类排除记录在表中标为 `memory_clock_in_process`，与外层监控中止的 `memory_clock` 分列。

本次分卡运行时，GPU 0 和 GPU 2 共三次分类器启动在读取其他卡的首轮局部记录前失败，没有生成计时记录。另外四次 g04n、g02p 与 g07p 使用了已就绪的本模型数据，但当时全组的局部测量尚未齐备。按全组先确定方案的规则，将这四份完整的早期结果[单独保存](results/history/bias-before-freeze/)。正式比较只使用全部 48 份局部记录完成、方案固定之后的全新整模型计时。

本批次有一次外层会话意外结束，四份监控均失去尾部及退出记录。CoaT 整套计时、Qwen 与 P70 的两次 score_path 任务和一次 zoo 重放的旧结果全部排除。四个任务在原卡重新执行。归档保留当时已生成的七份文件、控制台和已落盘的 8,697 个采样点，见 [中断记录](results/history/interrupted/)。校验程序只把这四份不完整的压缩流读作中断证据，要求每个对应输出在另一次完整监控下产生。

GPU 0 还曾短暂报告 NVML 软件功率限制标志 0x4。采样时图形和 SM 频率仍为 675 MHz。监控因该标志两次终止 vtrace/g06n 第 2 轮。第一次终止后，紧接着的三个启动前检查也遇到相同标志。原始证据与恢复后的文件一一对应，见 [中断与替换](results/tables/interrupted.csv)。复测使用原卡、原种子和相同的拒收条件。表中同一监控会话可能对应多个文件，统计事件时按 `tag` 去重。

本机第一次为 warper 构造输入时，模型文件尚未齐备。TinyLlama 和 Qwen2.5 的六次尝试在读取本地分词缓存时退出，均未创建计时文件。补齐模型后用原版 `experiments.merge.warper_assets` 重建五个模型的 360 段输入。两个独立目录的缓存逐字节相同。准备阶段和正式调度前都会按 [文档编号与哈希](../merge/warper_documents.csv) 检查全部相关前缀。归档只保留可复核的标识和摘要。

本机 Git 2.52.0 在 SGLang #47410 的三个提交上用 `Z` 输出 UTC 时间。旧清单写作 `+00:00`，三轮源码核验均在创建计时事件前退出。修复只把读取的 ISO 时间规范成原偏移量格式。准备阶段核对 [7 个评审版本](../merge/review_fix_sources.csv) 和 [9 个历史版本](../merge/decode_history_sources.csv)。被拒的文件均只有一行环境信息。单独复核要求替换前后仅时间读取程序的摘要变化，提交、父提交、时间和全部源码指纹仍须逐项符合原清单。

LMDeploy #3465 在 [Q 的连续调用](../merge/CHAIN.md) 中也遇到主实验 M 的共享内存上限。启动器最初在第 10 个用例退出。前 9 个用例的计时与未完成的文件一起隔离，原卡从头执行。Q 和 [T 的前序实现对照](../merge/PREDECESSOR.md) 都在预热时记录无法启动的实现、申请值和上限。只允许与同轮主实验同一输入吻合的共享内存失败。原来将要抽取的随机顺序照常消耗，跳过的输入没有计时值。逐块检查后续可用计时与 A100 的执行顺序。

Q 中较早完成的 ATen 三轮和 lanes 首轮使用原启动器。迁移补丁仅在 LMDeploy 预热失败时进入新分支。所有原始代码摘要都按当时版本核对。[T2 的 llama.cpp 测量](../merge/PRECEDING_INPUTS.md) 先于这项修复，使用了 T 的两个辅助函数。复核也检查改动前后 `prepare` 和 `bench` 的函数源码逐字相同。

### 3. 独立发布与校验

[地址预测 K2f](../merge/ADDRESS_TRANSFER.md) 按原脚本的 `--new-recording` 入口，从 Ada 本机的 K2b 局部代价和 K2c 首轮旧版耗时重算。单独检查 A100 的 588 行[冻结预测](../merge/address_predictions_frozen.csv)与其原分析逐字节一致。配对表中 `frozen_on_ada` 指把这些百分比直接用于 Ada。两台设备都可比的子集单列，原始全量结果保留。前序调用对照的 [T 与 T2 汇总](results/reports/order_review_gates.csv) 包含 49 个合格 PR，底表仍保留其余 1 个 PR 的 9 种顺序及不可用标记。

[NMS 独立核查](../merge/CHECK_NMS.md)原来还断言 #8766 在四种分配设置中都由慢转快，#1704 在 RetinaNet 的 24 张验证图像中恰有 22 张局部相对收益下降。Ada 的结果分别是零次反转和 23 张。迁移副本从原始样本重算全部 108 个估计，逐项核对 141 对转移和 #1704 的图像差值。相同核查程序对 A100 数据可重现原计数。原 A100 核查程序未改。

在仓库根目录，使用上面的 CPU 审计环境。将新归档写在测量目录之外，并保留 `$ADA_ROOT/source` 以核对 Git 版本和硬链接。`--partial` 只供中途检查。若完成第二套环境的全缓存检查，归档时加入 `--scaled-rebuild`。计时记录已经包含原 CUB 清单的摘要，两套构建回执[分别保存](results/independent-scaled/)，只在分析进程中配对。[四个程序](results/reports/scaled_rebuild.csv) 的 638 个 SM89 可执行段逐项吻合。没有第二套环境时，在表覆盖清单中标为 `no_second_build`。

~~~bash
cd "$PROJECT"
source "$HOME/ada-audit-env/bin/activate"
OUT="$HOME/ada-new-results"
extra=()
if [[ -n "${SECOND_ROOT:-}" && -f "$ADA_ROOT/native_products.csv" ]]; then
    extra=(--scaled-rebuild "$SECOND_ROOT/source/experiments/merge/results")
fi
python -m experiments.ada.archive "$ADA_ROOT" --out "$OUT" "${extra[@]}"
python -m experiments.ada.reports --root "$OUT" --publish --jobs 4
python -m experiments.ada.verify --root "$OUT" --publish
python -m experiments.ada.verify --root "$OUT" --full --jobs 4
python analysis/ada/explore.py --results "$OUT" --out "$OUT.html"
python analysis/ada/check_explorer.py --results "$OUT" --file "$OUT.html"
~~~

新实验的点估计、入组数、硬件 UUID、构建文件与时间戳可以变化。校验重算这一次归档的判定。原计划、设备身份、输入编号、种子、计时与数值规则仍须满足相应协议。

## 重新渲染本次报告

正文保存在 [REPORT.md](REPORT.md)。散点图只截取两轴耗时比均在 1/16 到 8 之间的点。转移表覆盖整个比较范围。交互图可切换筛选、验证轮次、预警线与设备，导出选中输入。以下命令只重建发布版的展示文件。PDF 和浏览器测试使用单独环境，需要 Noto Sans CJK SC 字体与 Chromium 的系统依赖。

~~~bash
python3.12 -S analysis/ada/explore.py
python3.12 -S analysis/ada/report.py --figures
python3.12 -m venv "$HOME/ada-print-env"
source "$HOME/ada-print-env/bin/activate"
python -m pip install markdown-it-py==4.4.0 playwright==1.66.1
python -m playwright install --only-shell chromium
python analysis/ada/check_explorer.py --browser
python analysis/ada/report.py
~~~

