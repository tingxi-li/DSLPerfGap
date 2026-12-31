# H100 复测的运行记录

正式结果和适用范围见[复测报告](../RETEST.md)。本目录保留执行顺序和各次尝试，用于追溯中断、补测和停止点。中间版本不计入最终测量数。

* [完整队列事件](events.jsonl)共 2,158 条。1,065 次进程启动中，1,055 次正常结束、9 次以错误结束、1 次按要求提前停止。最后一条是 2026-12-31 05:38:21 UTC 的 `0938-coat-coat_suite` 结束事件。之后的 68 条命令没有启动。每项任务的最终状态见[命令清单](../merge/audit/commands.csv)。
* [模型子进程的所有尝试](attempts.jsonl)共 232 条，涵盖 195 个主模型任务、33 个补充任务和 4 次额外尝试。SmolLM2 的准备失败、依赖退出及授权补测均保留。见[每个任务的最终状态](../merge/audit/workers.csv)。
* [首段](plan-initial.txt)、[后段](plan-following.txt)、[pilot](plan-pilot.txt)和[旧版基准](plan-legacy.txt)为当时的完整计划。它们含未执行的命令和本机路径，实际范围以[停止清单](../merge/audit/stop-after-coat.json)及执行事件为准。
* [运行记录包](records.tar.gz)包含 2,706 个文件。[逐文件摘要](records.sha256)中的路径相对解包目录。用事件中的 `log` 文件名可在 `logs/measure`、`logs/pilot` 和 `logs/legacy` 找到全部 1,065 次启动的输出。外层队列退出行的限制见[复测说明](../../../repro/h100/README.md#核对及执行)。

包中还保留构建、复查、核对参数偏移和失败尝试的记录。`derived`、`quarantine` 与 `audit` 中含早期副本，分析请使用[正式归档](../merge/results)。包内 `measurement-files.sha256` 保留添加本目录前 4,660 个文件的原始校验清单，路径相对上级 H100 目录。

原始测量、分析表、代码补丁和复测方法均在仓库内。外部模型权重、依赖环境、编译缓存和下载工具留在本机。恢复环境的方法见[复制和准备](../../../repro/h100/README.md#复制和准备)。

在仓库根目录可独立核对运行记录包。

```bash
set -e
root="$PWD/experiments/results/NVIDIA_H100_PCIe"
(cd "$root" && sha256sum --quiet --check SHA256SUMS)
dest="$(mktemp -d)"
tar -xzf "$root/run/records.tar.gz" -C "$dest"
(cd "$dest" && sha256sum --quiet --check "$root/run/records.sha256")
(cd "$root" && sha256sum --quiet --check "$dest/measurement-files.sha256")
```
