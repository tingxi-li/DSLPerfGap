"""Which developer comparisons can actually be traced back to printed inputs?"""
from collections import Counter
from statistics import geometric_mean as gm

from book import EXP,load,tab,rows,one,fmt,pct,yes


def public(b):
    claims=load(EXP/"review_claims.csv")
    pairs=load(EXP/"review_pairs.csv")
    assert len(claims)==52 and len({v["url"] for v in claims})==52
    assert sum(yes(v,"api_merged") for v in claims)==37
    assert len(pairs)==147 and len({(v["pr"],v["index"]) for v in pairs})==137
    urls={int(v["pr"]):v["url"] for v in claims}
    entries=[]
    for f,title in (("I","I　llama.cpp"),("J","J　ONNX Runtime"),("K","K　PyTorch 归一化"),
                    ("L","L　PyTorch 其他算子"),("M","M　LMDeploy"),("IJKLM","合计")):
        q=[r for r in claims if r["frame"] in f]
        entries.append((title,len(q),sum(x["basis"] in ("gain","pair") for x in q),
                        sum(x["basis"]=="pair" for x in q),sum(x["operator"]=="pair" for x in q),
                        sum(bool(x["panel"]) for x in q)))
    assert entries[-1][1:]==(52,30,23,18,16)
    pool=[v for v in pairs if v["pr"]=="11053"]
    assert len(pool)==18 and all(v["metric"]=="cycles" for v in pool)
    example=one("ort_gates",pr=11053,phase="graph",gate="public")
    assert yes(example,"repeated") and int(example["harmful_inputs"])==4
    b.add("changes","review-public","开发者报告的收益，有多少能追溯到测试输入？",f"""
    对 I 至 M 的全部 52 个 PR，先区分正文里出现何种数字，再看能否对应到本次测试。37 个有 GitHub 合并记录，另 15 个 PyTorch PR 在平台上标为关闭，可核实代码已进入主线。保留诊断与撤回项。每个 PR 只计一次。

    {tab("项目|PR|数值比较|成对数值|算子成对|可对应",entries)}

    数值比较包括只给出百分比的报告。成对数值要求两端均有绝对水平。算子成对进一步要求前向算子能单独辨认。[#18343]({urls[18343]}) 描述了单独的回退实现，[#7592]({urls[7592]}) 缺少完整形状，两者均无法对上现有测试。

    ### 16 个可对应的 PR 条件也不同

    记录 147 行映射，合并同一配置的重复行和跨设备记录后有 137 个本机输入。[#9648]({urls[9648]}) 与 [#67977]({urls[67977]}) 使用近似值，后者的一条陈述对应两种候选精度。两项都不参加对发表数字的门槛判断。其他 14 项中有 3 项明确与指定发行版或定制实现比较。这些比较未必等于本地两次 Git 提交的差异。

    **同一组尺寸。** [ONNX Runtime #11053]({urls[11053]}) 的三个表给出 18 组周期数。按旧版除以新版计算，几何平均加速 {fmt(gm(float(v['speedup']) for v in pool))}×。A100 上重测相同尺寸的图延迟，首轮加速 {fmt(example['speed0'])}×，三轮都放行。另 16 个输入有 {example['harmful_inputs']} 个确认回归。不能将周期数和延迟的差异直接归因给设备。

    **证据限制。** 本次由一人事后阅读，正文可能在合并后编辑。只含图片、外链和脚本的内容不计为正文数值。没有可核对的数字，仍有可能做过性能测试。
    ""","REVIEW_EVIDENCE.md review_claims.csv review_pairs.csv review_sources.py ort_gates",kind="dense")
    lineage(b)


def lineage(b):
    if not (EXP/"results/tables/later_lineage_panels.csv").exists():
        return
    evidence=rows("later_lineage_changes")
    assert len(evidence)==52 and sum(yes(t,"common") for t in evidence)==2
    parts=rows("later_lineage_lines")
    assert sum(int(t["restored"]) for t in parts)==11
    table=[]
    for scope,condition in (("all","落地版本"),("primary","仅主文件"),("listed","逐个查登记文件"),("scope","再查整个 ggml 目录")):
        a=one("later_lineage_panels",gate="anchor",scope=scope)
        c=one("later_lineage_panels",gate="paired",scope=scope)
        table.append((condition,a["n"],a["eligible"],a["admitted"],a["harm"],c["admitted"],c["harm"]))
    b.add("changes","review-lineage","落地前主线也在变，哪些反例还能保留？",f"""
    对 52 项逐一找回 PR 分支末端和它与主线父提交的共同祖先，只有两项的共同祖先就是这个父提交。分别比较相应的新旧文件。所有计时仍取自落地提交和实际父提交。

    {tab("要求两端一致|总数|可比|开发放行|回归|公开放行|回归",table)}

    开发列用一个预定输入。公开列要求报告中的每种设备与本机在对应示例上几何平均加速至少 1.10 倍，无一增时超过 20%，且本机通过数值检查。**三项公开反例都留下来**，分别是 Tile、GroupNorm 和 Softmax。排除明确比较其他实现的记录也保留三项。末行删去全部 9 项 llama.cpp，连带移除开发反例 #28713。各行集合重叠。

    ### 源码不同能否直接说明 GPU 运行的代码不同？

    ONNX Runtime 与 PyTorch 的 140 次提取中，三项改动的编译单元有差异。固定工具链重编，两项 ONNX Runtime 改动的 73 个设备代码段均一致。PyTorch #151917 的 11 段全不同。PR 分支少了其他平台使用的四行条件代码，另有注释变化。只补四个空行，宿主和设备代码段即全部一致。严格口径仍排除该项。

    源码和生成代码的核对仅限已提取的路径，不能由此确定作者究竟测了哪次提交。未给 PR 分支另计运行时间。
    ""","LATER_LINEAGE.md later_lineage_changes later_lineage_panels later_lineage_compiled later_lineage_lines",kind="dense")
