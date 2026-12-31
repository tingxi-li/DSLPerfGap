# H100 PCIe 锁频预实验

**本机 350 W 条件下选用 825 MHz 核心锁频，校验显存为 1593 MHz。** 825 MHz 是本次通过连续长测的最高档。9 轮共 11,285 个负载样本全部命中，未观测到功耗限频或其他计算进程。相邻的 840 MHz 通过了 12 秒检查，却在继续加压后降频。见[最终锁频回执](clock_check.txt)和[逐轮汇总](clock_sweep.csv)。

2026-12-29 UTC，基于 `c01e91f6`，仅用于本机复测前的时钟标定。没有运行正式 PR 对比或写入 A100 归档。

本机为 NVIDIA H100 PCIe（SM90，114 个 SM），GPU 0，MIG 关闭，持久模式已开启。实验开始时功耗上限已为 **350 W**，板卡默认值是 310 W。全程保持原有上限。驱动报告最高图形频率 1755 MHz，支持的频点间隔 15 MHz。显存只有 1593 MHz 一档，驱动明确报告不支持 `-lmc`。下文的显存频率均为读回值。

## 本机复用

从仓库根目录运行。已有匹配环境时可跳过安装。以下最小环境可运行时钟测试及打印计划。

```bash
python3.12 -m venv /tmp/h100-clock-env
. /tmp/h100-clock-env/bin/activate
python -m pip install --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cu126 \
    -c experiments/merge/environment.txt torch numpy nvidia-ml-py PyYAML
```

先确认 GPU 0 空闲、型号与功耗上限匹配。更换板卡、功耗上限、散热条件或软件栈后应重新标定。以下命令供单独复核锁频时使用。与[本机复测](../../repro/h100/README.md)共用 `gpu0.lock`，只读取核心和显存时钟。

```bash
nvidia-smi -i 0 --query-gpu=name,power.limit,clocks.gr,clocks.sm,clocks.mem --format=csv
nvidia-smi -i 0 --query-compute-apps=pid --format=csv
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
export MERGE_CACHE="${STUDY_RUN:-$PWD/work/h100-825}/cache"
mkdir -p "$MERGE_CACHE"
. experiments/repro/h100_pcie.env
flock -n "$MERGE_CACHE/gpu0.lock" python -m experiments.merge.stress
```

本机已用 `sudo nvidia-smi -i 0 -lgc 825,825` 锁定核心，保持显存时钟由驱动控制。环境变量 `MEM_MHZ` 仅供核对读数。请勿用仓库原始的 `experiments/merge/locked.sh` 复核本机时钟，该脚本会尝试设置显存频率，退出时还会解除既有锁频。H100 测量副本的同名脚本只检查硬件状态。

长测写入新目录，保留每批读数。

```bash
(
    set -e
    out="$(mktemp -d "$MERGE_CACHE/clock.XXXXXXXX")"
    echo "$out"
    for spec in bf16:180 fp16:300 mlp:60 sdpa:60 graph:60; do
        load="${spec%:*}"
        flock -n "$MERGE_CACHE/gpu0.lock" python -m experiments.repro.clock_soak \
            --load "$load" --seconds "${spec#*:}" --out "$out/$load.csv"
    done
)
```

## 选择依据

| 825 MHz 连续压力测试 | 时长 | 样本数 | 偏离目标 | 软件限功耗 | 最高读数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 首次长测 | 180 s | 1922 | 0 | 0 | 348.6 W |
| BF16 确认 | 180 s | 1924 | 0 | 0 | 320.2 W |
| FP16 再确认 | 300 s | 3204 | 0 | 0 | 348.3 W |

825 MHz 的 FP16 功耗读数接近上限。正式复测时保留逐段频率与其他进程检查。若环境变化，应重复长测。

- 先用系统 PyTorch 2.7.0 / CUDA 12.8 排查锁频权限和负载，再用 [A100 归档依赖](../../merge/environment.txt) 中压力测试用到的版本做决策。两组的温度和软件均有差异，不据此推断版本效应。
- 在同一台主机上依次测试 1755、1215、900、885、870、855、840、825、810、795 MHz。每档用 [原始脚本](../../merge/stress.py) 运行 12 秒 FP16 方阵乘法，矩阵边长 8192。855 MHz 及以上各轮都观察到功耗限制。840 MHz 通过短测，但在 180 秒测试中，16.02 秒时首次观察到功耗限制，17.95 秒时首次观察到降频，最低为 810 MHz。
- [长测工具](../../repro/clock_soak.py) 使用固定种子和 [正式计时的精度设置](../../pilot/common.py)，关闭 FP16 与 BF16 的低精度归约。每完成 32 次调用后同步并采样，保留起始样本。要求 SM、显存及可用的图形频率精确命中，实时事件位除 idle 外均为零，无其他计算进程，GPU 利用率中位数至少 95%。这是本次标定的验收条件。有限次采样无法排除间隙内的短暂变化。
- 驱动在 0% 利用率、约 57 W 的空闲对照中也同时累加软件功耗与温度事件计数。验收采用每次实测频率及实时事件位。表中的功耗峰值是采样到的最大 NVML 功耗读数。

## 与 A100 同频的对照

原 [A100 硬件记录](../../merge/results/tables/hardware.csv) 为 1215/1215 MHz。以下各项在 H100 上分别请求 1215 MHz 与 825 MHz 核心频率，显存均读回 1593 MHz。合成回放仅沿用张量尺寸及运算类型，未加载模型权重或历史 PR 实现。

| 负载 | 每轮时长 | 请求 1215 MHz 时实际 SM | 低于 1215 的样本 | 改锁 825 后低于目标的样本 |
| --- | ---: | ---: | ---: | ---: |
| FP16 方阵乘法，固定依赖短测 | 12 s | 840–870 MHz | 12 / 12 | 0 / 12 |
| [门控 MLP](../../merge/LM.md)，2048 个 token，隐藏维 2048，中间维 11008 | 60 s | 975–1215 MHz | 2069 / 2076 | 0 / 1679 |
| [8K 因果注意力](../../merge/long_design.py)，16 个查询头、2 个 KV 头、头维 128 | 60 s | 1215 MHz | 0 / 1170 | 0 / 790 |
| 256 MiB 写入、[SiLU 乘法和 softmax](../../merge/results/tables/workload_index.csv)，C/4733、B/2985 的第 0 号输入尺寸 | 60 s | 1215 MHz | 0 / 1932 | 0 / 1730 |

后三项均使用 CUDA Graph，每 32 次回放采样一次，因此同一时长的采样数会随负载和频率而变化。相同的 1215 MHz 请求会让不同负载实际运行在不同频率，不能作为整套复测的统一锁频。

## 固定周期等待

三个计时实验用 `torch.cuda._sleep` 提前占住队列。两档锁频下各预热 3 次，再用同一 CUDA 流上的一对事件包围等待调用，交错重复每个条件 11 次。[实测中位数和全部读数](clock_delays.csv) 表明，若另行制定 H100 协议且目标是保持相同的等待时长，可按 `毫秒 × 1000 × SM MHz` 换算。仍需复核计时起点是否处于 pending 状态。A100 的常量与判定未修改。

| 实验 | 原周期数 | 1215 MHz 原值 | 825 MHz 原值 | 825 MHz 折算周期数 | 折算后 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [LightLLM](../../merge/light_clock_design.py) | 3,645,000 | 3.007 ms | 4.427 ms | 2,475,000 | 3.009 ms |
| [MLP 队列](../../merge/mlp_queue_design.py) | 9,720,000 | 8.007 ms | 11.791 ms | 6,600,000 | 8.009 ms |
| [完整前向](../../merge/clock_design.py) | 66,825,000 | 55.007 ms | 81.008 ms | 45,375,000 | 55.009 ms |

## 数据与环境

[逐轮汇总](clock_sweep.csv) 中的 `off_target` 和 `sw_power_cap` 都是采样次数，二者可以重叠。[逐样本 CSV](clock_samples.csv.gz) 按 `run` 关联，`seconds` 为本轮已运行时间，频率单位 MHz，温度单位 °C。`reasons` 为实时 NVML 事件位，4 表示软件功耗限制。原脚本只记录 SM 和显存，因此 `stress` 的 `gr` 留空。`system-*` 是系统环境初测，`pinned-*` 是固定依赖短测，`equal-*` 是 1215 MHz 对照。

[辅助监控](clock_smi.csv.gz) 单独保留了部分短测期间的 `nvidia-smi` 读数和一次空闲对照。它包含上锁前、进程初始化和解锁阶段，未混入上述负载统计。固定依赖短测和热机重跑请求 50 ms 采样间隔，系统初测请求 100 ms，实际时间见 UTC 时间戳。

主机为 Ubuntu 24.04 x86-64、Intel Xeon Platinum 8480+、Python 3.12.3、驱动 580.105.08、NVCC 12.8.93。固定环境使用 PyTorch 2.8.0+cu126、cuBLAS 12.6.4.1、Triton 3.4.0、NumPy 1.26.4 和 nvidia-ml-py 13.620.70。标定使用 PyTorch 自带实现，无自编译的原生扩展。原始 [merge 入口](../../merge/measure.py) 和 [transfer 入口](../../transfer/suite.py) 仍校验 A100。正式复测前须单独处理 [SM80 构建和设备假设](../../merge/DEVICES.md)。

从 2232 份 A100 日志重建的硬件、进程和协议清单与归档逐字节一致。另用本机默认 NumPy 路径复核 transfer 时，3 张表的对数相关字段差异均小于 9 × 10⁻¹⁶，独立判定检查通过。使用 `NPY_DISABLE_CPU_FEATURES=AVX512F python -m experiments.transfer.verify` 后，21 张表均逐字节一致。该选项仅用于 CPU 复核。
