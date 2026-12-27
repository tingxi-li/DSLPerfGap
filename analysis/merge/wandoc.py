"""Transfer a reduction pair into a threshold routing call with real activations."""
from statistics import median
from book import link, rows, one, fmt, tab, yes, pct

WAN="https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b/transformer"
API="https://github.com/sgl-project/sglang/blob/e5af336a468a79a041fceb286edbeea79764640d/python/sglang/multimodal_gen/csrc/attn/vmoba_attn/vmoba/vmoba.py"


def model(b):
    data=sorted(rows("vmoba_transfer",prep="evict"),key=lambda x:(int(x["chunks"]),float(x["threshold"])))
    assert len(data)==12 and all(yes(x,"valid") and x["new_material"]=="-1" for x in data)
    assert all(float(x["unres_pct"])==0 and yes(x,"contiguous") for x in data)
    rows1=[(q["chunks"],fmt(q["threshold"]),fmt(q["first_mean"],1),fmt(q["selected_pct"],1),
            fmt(q["local_any_ratio"],3),fmt(q["local_argmax_ratio"],3),pct(q["new_ratio"],1)) for q in data]

    b.add("models","wan","模型产生的布尔掩码能触发回归吗？",f"""
    归约轴和首个真值的位置能改变 {link("FG",12859)} 的效果。选择一个实际会对同一掩码沿首轴执行 ANY 和 Argmax 的调用者，把另一项有回归的 {link("FG",952)} 一起接入。原函数调用 ATen。这是受控替换，两项都已计入历史样本。

    ### 取出第一层注意力的输入

    用 [Wan 2.1 1.3B]({WAN}) 的预训练权重处理高斯噪声，时间步 999，文本特征置零。三个进程各取六个请求，保留投影和旋转位置编码后的 Q、K、V。调用 [SGLang 的 VMoBA 分块与选择逻辑]({API})。同一批输入调整块数和阈值。下面只计选择函数，排除投影、分块、注意力计算和后续去噪。

    {tab("块数|阈值|首次命中行|选中 %|ANY 比|Argmax 比|函数变化",rows1)}

    行号从零起，先对 12 × 4,096 个位置求平均，再取请求中位数。两个单测列是清缓存后新旧时间比。函数列同时替换两处，比较两轮确认的平均比值。全部输出与原函数逐值一致。

    ### 已知回归的适用边界

    这 12 项中掩码都连续，真值从某一行开始单调出现，没有一路找不到真值的列。最长的归约为 512。提高阈值会推迟首次命中，ANY 的收益会缩小，但这里没有重现长轴测试的损失。这组输入近似初始去噪步骤，不能据此推断整段视频的生成耗时。
    ""","VMOBA.md vmoba.py vmoba_paths vmoba_checks vmoba_transfer",kind="dense")

    table=[(x["chunks"],fmt(x["threshold"]),fmt(x["old_us"],1),pct(x["any_ratio"],1),
           pct(x["argmax_ratio"],1),pct(x["new_ratio"],1),pct(x["torch_ratio"],1),
           fmt(x["interaction_us"],1)) for x in data]
    mx=max(abs(float(x["interaction_us"])) for x in data)
    n=sum(float(x["new_ratio"])<float(x["torch_ratio"]) for x in data)
    rr={}
    for p in ("evict","repeat"):
        residuals=[abs(float(z["error_us"])) for z in rows("vmoba_transfer",prep=p)]
        rr[p]=f"{fmt(median(residuals),1)} / {fmt(max(residuals),1)}"

    b.add("models","wan-add","单点替换的节省相加，能预测一起替换吗？",f"""
    在同一选择函数中保留两个旧实现，用它作为统一分母。每个请求各做 11 轮整函数图回放。除了同时替换、分别替换，也测项目原有的两个 ATen 调用。同一进程中各实现共享请求，顺序随机。表中百分比为相对全旧实现的耗时变化。

    {tab("块数|阈值|旧 µs|只换 ANY|只换 Max|同时换|ATen|差 µs",table)}

    **最右列**用同时替换的耗时差减去两项单独替换的耗时差。12 项最大绝对差 {fmt(mx,1)} µs。这里的两处改动在原调用环境中近似可加。这是描述性残差，未做等效性检验。

    ### 换成单测来估计

    两处各单测 31 轮。相加后预测联合替换，清缓存的绝对误差中位数 / 最大值为 {rr["evict"]} µs，重复输入为 {rr["repeat"]} µs。128 块、阈值 0.25 时，清缓存预测节省 237.3 µs，实际仅节省 167.9 µs。在当前场景，计入调用环境能够减小最大偏差。

    ### 上游还有一个选择

    联合替换相对两个旧 kernel 全部更快，点估计仅有 {n} 项快于原 ATen。维护者要区分升级已有实现和向原项目引入第三方实现这两个决策。后者的对照组是项目实际调用的 ATen。
    ""","vmoba_transfer vmoba_full vmoba_runs vmoba_report.py",kind="dense")
