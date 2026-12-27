# 从一个回归输入查到整模

[主要结果](README.md)　[逐个测试](../../work/merge-explorer.html)　[逐个模型](../../work/model-impact.html)　[复核说明](../../experiments/merge/RESULT_INDEX.md)

## 哪些输入在两次复测里都回归了？

125 个已放行 PR 的 1,533 个留出输入中，43 个首轮报警，分属 19 个 PR。链接数字是原始输入编号，**点编号看这个输入三轮的成对耗时和参数**。其中 38 个在两轮确认进程中的新旧耗时比区间下界都超过 1.20，分属 18 个 PR。38 个确认输入在首轮均报过警。这里用的是已测完整清单。

开发加速比按旧版耗时除以新版耗时表示。报警列方向相反，列出第 0 轮增时比例最高的输入的新旧耗时比。未复现指该输入缺少两轮同时超过门槛的证据。最后一列链接到独立的后续诊断，所用输入和判据可能与初筛不同。

| 组 | PR 与操作 | 开发加速 | 报警最大比 | 确认 / 留出 | 确认的输入 | 未复现 | 诊断 |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| A | [TensorRT‑LLM #6818](<https://github.com/NVIDIA/TensorRT-LLM/pull/6818>) · MoE 路由 | 1.76× | 1.323 | 3 / 11 | [0](../../work/merge-explorer.html#case~NVIDIA/TensorRT-LLM/pull/6818~0)　[1](../../work/merge-explorer.html#case~NVIDIA/TensorRT-LLM/pull/6818~1)　[6](../../work/merge-explorer.html#case~NVIDIA/TensorRT-LLM/pull/6818~6) | [7](../../work/merge-explorer.html#case~NVIDIA/TensorRT-LLM/pull/6818~7) | [主机包装与 Git 复测](../merge_study_zh.md#host) |
| A | [FlashInfer #2752](<https://github.com/flashinfer-ai/flashinfer/pull/2752>) · Top‑P | 1.15× | 1.314 | 1 / 11 | [9](../../work/merge-explorer.html#case~flashinfer-ai/flashinfer/pull/2752~9) | — | [每行块数](../merge_study_zh.md#air-blocks) |
| A | [Liger #1112](<https://github.com/linkedin/Liger-Kernel/pull/1112>) · GroupNorm | 1.22× | 3.947 | 1 / 8 | [8](../../work/merge-explorer.html#case~linkedin/Liger-Kernel/pull/1112~8) | — | [分块与尺寸信息](../merge_study_zh.md#gn-tile) |
| A | [vLLM #13321](<https://github.com/vllm-project/vllm/pull/13321>) · INT4 MoE | 2.16× | 1.308 | 1 / 10 | [0](../../work/merge-explorer.html#case~vllm-project/vllm/pull/13321~0) | [2](../../work/merge-explorer.html#case~vllm-project/vllm/pull/13321~2) | [投影与清零](../merge_study_zh.md#moe-clear) |
| A | [vLLM #16828](<https://github.com/vllm-project/vllm/pull/16828>) · 分页注意力 | 3.31× | 2.127 | 4 / 10 | [5](../../work/merge-explorer.html#case~vllm-project/vllm/pull/16828~5)　[6](../../work/merge-explorer.html#case~vllm-project/vllm/pull/16828~6)　[7](../../work/merge-explorer.html#case~vllm-project/vllm/pull/16828~7)　[8](../../work/merge-explorer.html#case~vllm-project/vllm/pull/16828~8) | — | [V 布局与读取路径](../merge_study_zh.md#kv-interaction) |
| A | [vLLM #20331](<https://github.com/vllm-project/vllm/pull/20331>) · INT8 量化 | 1.24× | 1.314 | 1 / 15 | [8](../../work/merge-explorer.html#case~vllm-project/vllm/pull/20331~8) | — | [读取宽度](../merge_study_zh.md#vread) |
| B | [FlagGems #952](<https://github.com/flagos-ai/FlagGems/pull/952>) · Argmax | 1.19× | 2.500 | 2 / 12 | [8](../../work/merge-explorer.html#case~flagos-ai/FlagGems/pull/952~8)　[9](../../work/merge-explorer.html#case~flagos-ai/FlagGems/pull/952~9) | — | [归约轴和调用者](../merge_study_zh.md#wan) |
| B | [FlagGems #12859](<https://github.com/flagos-ai/FlagGems/pull/12859>) · Any | 2.73× | 14.784 | 3 / 12 | [8](../../work/merge-explorer.html#case~flagos-ai/FlagGems/pull/12859~8)　[9](../../work/merge-explorer.html#case~flagos-ai/FlagGems/pull/12859~9)　[11](../../work/merge-explorer.html#case~flagos-ai/FlagGems/pull/12859~11) | — | [归约提前结束](../merge_study_zh.md#any-control) |
| I | [llama.cpp #28713](<https://github.com/ggml-org/llama.cpp/pull/28713>) · Top‑K | 1.39× | 1.711 | 3 / 16 | [8](../../work/merge-explorer.html#case~ggml-org/llama.cpp/pull/28713~8)　[14](../../work/merge-explorer.html#case~ggml-org/llama.cpp/pull/28713~14)　[15](../../work/merge-explorer.html#case~ggml-org/llama.cpp/pull/28713~15) | — | [图捕获与排序](../merge_study_zh.md#topk-multi) |
| J | [ORT #4012](<https://github.com/microsoft/onnxruntime/pull/4012>) · OneHot | 2.14× | 1.286 | 1 / 16 | [1](../../work/merge-explorer.html#case~microsoft/onnxruntime/pull/4012~1) | [2](../../work/merge-explorer.html#case~microsoft/onnxruntime/pull/4012~2)　[3](../../work/merge-explorer.html#case~microsoft/onnxruntime/pull/4012~3) | [先清零再稀疏写入](../merge_study_zh.md#onehot-clear) |
| J | [ORT #4989](<https://github.com/microsoft/onnxruntime/pull/4989>) · GatherElements | 3.83× | 1.556 | 1 / 16 | [2](../../work/merge-explorer.html#case~microsoft/onnxruntime/pull/4989~2) | — | [每线程元素数](../merge_study_zh.md#gather-work) |
| J | [ORT #11053](<https://github.com/microsoft/onnxruntime/pull/11053>) · Tile | 1.18× | 67.091 | 4 / 16 | [10](../../work/merge-explorer.html#case~microsoft/onnxruntime/pull/11053~10)　[11](../../work/merge-explorer.html#case~microsoft/onnxruntime/pull/11053~11)　[12](../../work/merge-explorer.html#case~microsoft/onnxruntime/pull/11053~12)　[16](../../work/merge-explorer.html#case~microsoft/onnxruntime/pull/11053~16) | — | [线程分工与上游修复](../merge_study_zh.md#tile-switch) |
| K | [PyTorch #46170](<https://github.com/pytorch/pytorch/pull/46170>) · GroupNorm | 2.52× | 1.533 | 2 / 16 | [7](../../work/merge-explorer.html#case~pytorch/pytorch/pull/46170~7)　[13](../../work/merge-explorer.html#case~pytorch/pytorch/pull/46170~13) | — | [归约线程数](../merge_study_zh.md#joint-reverse) |
| K | [PyTorch #122970](<https://github.com/pytorch/pytorch/pull/122970>) · Softmax | 1.45× | 1.897 | 3 / 16 | [7](../../work/merge-explorer.html#case~pytorch/pytorch/pull/122970~7)　[8](../../work/merge-explorer.html#case~pytorch/pytorch/pull/122970~8)　[10](../../work/merge-explorer.html#case~pytorch/pytorch/pull/122970~10) | — | [线程块与共享内存](../merge_study_zh.md#soft-evidence) |
| K | [PyTorch #144679](<https://github.com/pytorch/pytorch/pull/144679>) · Softmax | 2.84× | 1.317 | 2 / 16 | [11](../../work/merge-explorer.html#case~pytorch/pytorch/pull/144679~11)　[12](../../work/merge-explorer.html#case~pytorch/pytorch/pull/144679~12) | — | [调度与寄存器路径](../merge_study_zh.md#soft-crossed) |
| L | [PyTorch #43354](<https://github.com/pytorch/pytorch/pull/43354>) · Repeat | 16.85× | 5.357 | 3 / 16 | [5](../../work/merge-explorer.html#case~pytorch/pytorch/pull/43354~5)　[7](../../work/merge-explorer.html#case~pytorch/pytorch/pull/43354~7)　[13](../../work/merge-explorer.html#case~pytorch/pytorch/pull/43354~13) | — | [重复次数与分工](../merge_study_zh.md#packing-block) |
| L | [PyTorch #151917](<https://github.com/pytorch/pytorch/pull/151917>) · Gather | 1.50× | 1.375 | 2 / 16 | [1](../../work/merge-explorer.html#case~pytorch/pytorch/pull/151917~1)　[5](../../work/merge-explorer.html#case~pytorch/pytorch/pull/151917~5) | — | [输入条件与布局](../merge_study_zh.md#lanes-matched) |
| M | [LMDeploy #3465](<https://github.com/InternLM/lmdeploy/pull/3465>) · 预填充 | 1.42× | 1.238 | 0 / 16 | — | [3](../../work/merge-explorer.html#case~InternLM/lmdeploy/pull/3465~3) | [预填充路径](../merge_study_zh.md#lm-prefill) |
| M | [LMDeploy #4529](<https://github.com/InternLM/lmdeploy/pull/4529>) · 专家索引 | 4.08× | 1.231 | 1 / 16 | [1](../../work/merge-explorer.html#case~InternLM/lmdeploy/pull/4529~1) | — | [显存开销与短输入](../merge_study_zh.md#dispatch-data) |

A 组的六项以公开提取实现为起点。换回 [Git 源码](../merge_study_zh.md#transport)后，五项在相同输入上仍有回归。TensorRT‑LLM #6818 的三项损失未能这样复现。I 组用直接计时，其余后批 J–M 用图回放。ORT 表示 ONNX Runtime。

**一次报警没有复现的例子。** LMDeploy #3465 的输入 3 在第 0 轮比旧版慢 23.81%。两轮复测的耗时比分别为 1.136 和 1.190，两轮下界为 0.929 和 0.929。该 PR 没有其他报警。

## 同一个 PR 在哪些模型设置上变慢？

下表把 RQ1 全部 174 个 PR 与 RQ3 两批主要模型实验按链接连接，保留所有 20 项有整模实验的 PR。**只按改动身份关联。** 算子留出输入与模型实际调用不同。算子回归线为 +20%，整模为 ±1%。同一 PR 也可能通过不同来源进入两次测量。

点击 PR 名进入对应模型组，查看实际输入、单处与全换结果及排除原因。模型页还保留单列的诊断和另一种注意力实现，本表只用两批主分析的 541 个设置。每个数字是一种设置，重复使用同一模型、权重或输入不增加独立 PR 数。

| 批次 | 进入模型的 PR | 算子决定 | 模型实现 | 全换变快 | 界内 | 变慢 | 未定 | 排除 | 总计 |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 首批 | [FlashInfer #2752](../../work/model-impact.html#grid~distinct~2752~all~~~~all~eligible) | 放行后回归 | Git ＊ | 1 | 8 | 7 | 5 | 3 | 24 |
| 首批 | [Liger #1112](../../work/model-impact.html#grid~distinct~1112~all~~~~all~eligible) | 放行后回归 | 提取 | 7 | 0 | 1 | 0 | 0 | 8 |
| 首批 | [vLLM #16828](../../work/model-impact.html#grid~distinct~16828~all~~~~all~eligible) | 放行后回归 | Git ＊ | 11 | 0 | 12 | 0 | 1 | 24 |
| 首批 | [vLLM #20331](../../work/model-impact.html#grid~distinct~20331~all~~~~all~eligible) | 放行后回归 | 提取 | 0 | 2 | 4 | 1 | 0 | 7 |
| 首批 | [vllm #26234](../../work/model-impact.html#grid~distinct~26234~all~~~~all~eligible) | 放行未确认 | 提取 | 0 | 30 | 0 | 0 | 0 | 30 |
| 首批 | [vllm #27931](../../work/model-impact.html#grid~distinct~27931~all~~~~all~eligible) | 未放行 | 提取 | 9 | 20 | 0 | 1 | 0 | 30 |
| 首批 | [vllm #29512](../../work/model-impact.html#grid~distinct~29512~all~~~~all~eligible) | 放行未确认 | 提取 | 7 | 18 | 0 | 3 | 2 | 30 |
| 首批 | [FlagGems #1046](../../work/model-impact.html#grid~distinct~1046~all~~~~all~eligible) | 放行未确认 | Git | 0 | 6 | 0 | 0 | 0 | 6 |
| 首批 | [FlagGems #4579](../../work/model-impact.html#grid~distinct~4579~all~~~~all~eligible) | 放行未确认 | Git | 0 | 6 | 0 | 0 | 0 | 6 |
| 首批 | [flashinfer #5614](../../work/model-impact.html#grid~distinct~5614~all~~~~all~eligible) | 放行未确认 | Git | 1 | 27 | 0 | 0 | 2 | 30 |
| 首批 | [flashinfer #8935](../../work/model-impact.html#grid~distinct~8935~all~~~~all~eligible) | 未放行 | Git | 0 | 4 | 0 | 0 | 0 | 4 |
| 首批 | [vllm #63590](../../work/model-impact.html#grid~distinct~63590~all~~~~all~eligible) | 放行未确认 | Git | 20 | 0 | 0 | 0 | 8 | 28 |
| 后批 | [ORT #11053](../../work/model-impact.html#grid~later~11053~all~~~~all~eligible) | 放行后回归 | Git | 0 | 28 | 4 | 0 | 0 | 32 |
| 后批 | [PyTorch #46170](../../work/model-impact.html#grid~later~46170~all~~~~all~eligible) | 放行后回归 | Git | 1 | 14 | 0 | 5 | 0 | 20 |
| 后批 | [pytorch #107287](../../work/model-impact.html#grid~later~107287~all~~~~all~eligible) | 未放行 | Git | 0 | 28 | 16 | 1 | 3 | 48 |
| 后批 | [PyTorch #122970](../../work/model-impact.html#grid~later~122970~all~~~~all~eligible) | 放行后回归 | Git | 2 | 24 | 25 | 2 | 23 | 76 |
| 后批 | [PyTorch #144679](../../work/model-impact.html#grid~later~144679~all~~~~all~eligible) | 放行后回归 | Git | 27 | 22 | 7 | 3 | 17 | 76 |
| 后批 | [PyTorch #43354](../../work/model-impact.html#grid~later~43354~all~~~~all~eligible) | 放行后回归 | Git | 0 | 4 | 0 | 0 | 0 | 4 |
| 后批 | [LMDeploy #3465](../../work/model-impact.html#grid~later~3465~all~~~~all~eligible) | 放行未确认 | Git | 16 | 8 | 0 | 5 | 7 | 36 |
| 后批 | [lmdeploy #3510](../../work/model-impact.html#grid~later~3510~all~~~~all~eligible) | 放行未确认 | Git | 4 | 1 | 5 | 3 | 9 | 22 |

＊ 表示从 RQ1 的提取实现换成历史 Git 版。排除包括路径未执行、数值未通过或旧版对照不稳定。未定表示方向证据不足。模型页默认先列可比设置。切换筛选可以查看排除的输入。

**同一 PR 的两种方向。** 这 20 个 PR 中有 17 个在 RQ1 放行，9 个在算子留出输入上确认回归。其中 7 个至少有一个整模设置变慢，5 个同时还有整模设置变快。另 9 个有算子回归的 PR 没进这两批模型主分析。以上计数不能外推到未测 PR 或部署负载。

- [PyTorch #43354](../merge_study_zh.md#gat-transfer) 的 3 个算子回归，在基于 Cora 图的适配前向中没有对应的大幅拖慢。四种设置的整模差异都落在 ±1% 内。
- [LMDeploy #3510](../merge_study_zh.md#lm-decode) 的 16 个补测输入没有报警，但单词元解码的 5 个整模设置确认变慢。另有 4 个确认加速。该 PR 还要区分后端、历史长度及实际调用频次。

[PR 表](../../experiments/merge/results/tables/change_index.csv)　[输入表](../../experiments/merge/results/tables/workload_index.csv)　[整模表](../../experiments/merge/results/tables/deployment_warning_settings.csv)　[确认流程](../merge_study_zh.md#measurement)　[模型范围](../merge_study_zh.md#warning-scope)
