"""Do the identities of the replaced sites matter, holding their counts fixed?"""
from collections import Counter
from book import rows, one, tab, fmt, figure
import figures

PANELS=(("GN #1112","sites",1112,"gn"),("INT8 #20331","sites",20331,"int8"),
        ("LN #8935","sites",8935,"ln"),("RMS #26234","lm_scope",26234,""),
        ("RMS #27931","lm_scope",27931,""),("激活 #29512","lm_scope",29512,""),
        ("激活 #5614","lm_scope",5614,""),("诊断 #4733","lm_scope",4733,""),
        ("提取 #16828","attention_scope",16828,""),("Git #16828","kv_history",16828,""),
        ("强制 #63590","awq",63590,"awq_explicit"),("默认 #63590","awq",63590,"awq_default"))


def section(b):
    d=rows("position",kind="placement",start="first",end="last")
    assert len(d)==245 and all(r["k"]==r["l"]=="1" for r in d)
    assert Counter(x["material"] for x in d)==Counter(inside=229,negative=6,invalid=2,unstable=7,unresolved=1)
    assert {x["pr"] for x in d if x["material"]=="negative"}=={"1112"}
    assert Counter(x["half_band"] for x in d)==Counter(inside=206,negative=7,positive=3,invalid=2,unstable=7,unresolved=20)
    placement=[]
    groups=[]
    for label,study,n,op in PANELS:
        p=dict(study=study,pr=n,op=op)
        t=one("position_counts",**p,kind="placement",end="last",band="material")
        r=one("position_counts",**p,kind="residual",band="material")
        compared={}
        for x in rows("position_forecasts",**p,status="measured"):
            compared.setdefault(x["source"],set()).add(tuple(x[k] for k in "model size batch path tokens length chunk".split()))
        assert compared["zero"]==compared["first"]==compared["half"]==compared["all"]
        groups.append((label,{x["source"]:x for x in rows("position_error",**p)}))
        def counts(k):
            return k["inside"]+" / "+str(int(k["n"])-int(k["invalid"])-int(k["unstable"]))
        placement.append((label,counts(t),fmt(t["maximum_abs"]),counts(r),fmt(r["maximum_abs"])))
    b.add("models","position","次数相同，只把第一处换成最后一处呢？",f"""
    对至少测过三种替换范围的 245 个设置，用同一计时块直接相减。第一项将唯一的新版从开头挪到结尾。第二项检验先换前 k 处的影响，是否等于全换影响的 k / n，取 k 为总数 n 的一半向上取整。位置差和比例残差都除以全旧耗时，单位为百分点。

    {tab("改动|位置差带内 / 有效|最大绝对值|残差带内 / 有效|最大绝对值",placement)}

    有效设置的分母保留跨界项，排除数值或旧基线未通过者。带内要求两轮、两份基线的区间都在 ±1 个百分点内。最大值取有效项点估计的绝对值。各行共享模型，提取与 Git 共用一个 PR，含诊断项。

    **移动一次替换。** 229 项在带内，7 项旧基线不稳，2 项数值不合格，1 项跨界。6 项明确超界的都在 GroupNorm。把新版从第一处移到最后一处，ResNet 224、批量 16 的整模耗时减少 924 μs，相当于全旧前向的 5.51%。

    **用前半判断整体。** 同一 ResNet 设置的前半比按比例预期多花 11.65 个百分点。相比之下，#27931 的 30 个设置中最大绝对残差为 0.37 个百分点。

    如果带宽收紧到 0.5 个百分点，位置差落在带内的有 206 项，明确超界的有 10 项。新增的四项来自两次 RMSNorm、诊断激活和 AWQ。关于位置的判断需要和用户关心的时间尺度一起报告。
    ""","POSITION.md position.py position position_counts BASELINES.md",kind="dense")
    b.add("models","forecast","从部分替换预测全换，误差有多大？",f"""
    只看筛查轮。改 k 处测一次整模，把相对全旧版的百分比变化乘以 n / k。目标为另两轮全换的平均变化。每个设置算一次绝对误差，再按改动取中位数。进一步要求筛查轮的数值与旧基线也稳定，因此 Git #16828 比上页少一项。

    {figure(figures.forecast(groups),"误差单位为百分点，横轴用对数刻度。左边数字为设置数。叉号为首轮已做全换，仅复测带来的误差。")}

    ### 单处差值乘上几十倍，也放大计时波动

    RMSNorm #27931 共 30 项，直接预测没有变化的误差中位数为 0.48。用首处推算为 3.53，改用前半为 0.11。拿另一份全旧计时当作首处，实际没有替换，这个对照的预测误差也达到 3.90。

    **GroupNorm 是例外。** 先换前半，8 项里只有 1 项误差不超过 1 个百分点。首轮已经全换则有 7 项。应该检查每处处理的张量有多大，以及前半是否包含主要耗时的形状。选择不同的区域还要考虑计时本身的成本。

    这项比较检验外推误差。部分替换仍然需要跑整模，所测图在同一组中。没有证据表明前半测试比一次全换更省时。
    ""","POSITION.md position_error position_forecasts position_counts",kind="dense")
    example=rows("position_forecasts",pr=27931,model="q25_3",tokens=2048)
    ex={x["source"]:x for x in example}
    assert {x["status"] for x in example}=={"measured"}
    labels=[("aa","旧版对照"),("first","第一处"),("middle","中间一处"),("last","最后一处"),
            ("quarter","前四分之一"),("half","前半"),("all","全部")]
    data=[]
    for key,lab in labels:
        y=ex[key]
        data.append((lab,y["k"] if key!="aa" else "0",fmt(y["forecast"],2,signed=True),
                     fmt(y["forecast_alt"],2,signed=True),fmt(y["absolute"]),fmt(y["worst"])))
    check=[]
    for label,src in groups:
        if label in {"GN #1112","INT8 #20331","RMS #27931","激活 #29512","Git #16828","默认 #63590"}:
            check.append((label,src["half"]["eligible"],*(src[x]["within1_all"] for x in ("zero","first","half","all"))))
    b.add("models","forecast-aa","两份全旧基线相近，怎么会推到相反方向？",f"""
    Qwen2.5-3B，预填充 2,048 个 token，RMSNorm #27931。73 处全换，两轮相对于主基线的点估计分别为 {fmt(ex["all"]["truth1"],2,signed=True)}% 与 {fmt(ex["all"]["truth2"],2,signed=True)}%。更换分母后没有同时清楚越过 1% 收益线，故整模方向仍归入跨界。

    {tab("第 0 轮测量位置|替换数|推算 A|推算 B|误差 A|最坏误差",data)}

    两次推算均为耗时变化百分比。分别用第 0 轮的两份全旧图 A 和 B 作分母。误差 A 用主基线的两轮均值计算。最坏误差遍历两个预测和两轮中各两份旧图，共 8 种组合，单位为百分点。旧版对照用 A、B 互相假装一次替换，也乘 73。

    **首处测得的差值很小。** 仅替换第一处，相对 A 约 −0.077%，换分母变成约 +0.145%。乘 73 后，两次推算相差超过 16 个百分点。先换 37 处时，放大系数降到约 1.97。

    ### 最坏误差仍在 1 个百分点以内的设置数

    {tab("举例|有效|预测为零|首处|前半|全部",check)}

    即使直接全换，筛查与复测的差也不一定小于 1 个百分点。尤其是 Git 注意力，测完前半有 16 项满足，全部测完的结果也有波动。这项敏感性分析对每个设置分别取最坏情形，不能解释为未来请求出错的概率。
    ""","position_error position_forecasts model_baselines lm_scope_runs",kind="dense")
