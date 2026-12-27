"""Language model projection and normalization. See LM.md, CHOICE.md, TRANSFER.md."""
from book import fmt, link, rows, one, pct, tab, yes, figure

T="transfer_settings"
S="transfer_summary"
NET={"q25_3":"Qwen2.5-3B","smol17":"SmolLM2","tiny":"TinyLlama","qwen":"Qwen2.5-0.5B","q3":"Qwen3-0.6B"}
PATHS=(("decode",1,1),("decode",16,1),("decode",64,1),("prefill",1,128),("prefill",1,512),("prefill",1,2048))


def swiglu(b):
    default=dict(model="q25_3",pr=29512)
    settings=[]
    for path,k,n in PATHS:
        q=dict(**default,path=path,batch=k,tokens=n)
        r=one(T,**q)
        f=one("lm_scope_summary",**q,phase="module",arm="new")
        assert r["site"]=="18" and r["n"]=="36" and r["diluted"]=="1" and yes(f,"valid")
        settings.append((("解码 B"+str(k) if n==1 else "预填充 "+str(n)),
                         fmt(float(r["model_old_us"])/1000,2),pct(r["local_ratio"]),pct(f["ratio"]),
                         pct(r["one_ratio"]),pct(r["full_ratio"]),fmt(r["full_delta"],1,signed=True)))
    result=one(S,pr=29512)
    assert [int(result[k]) for k in ("eligible","local_faster","diluted_gain","diluted_all",
                                     "accumulated_gain","every_accumulated")]==[28,26,25,16,7,6]
    checks=rows("fidelity",pr=29512,arm="all")
    assert len(checks)==30 and all(yes(x,"all_exact") for x in checks)
    assert [sum(int(x[k]) for x in checks) for k in ("all_top_total","all_top_changed","all_ref_changed","all_old_to_ref")]==[7560,0,15,15]
    b.add("models","swiglu","单处收益被稀释，重复 36 次后会回来吗？",f"""
    {link("vLLM",29512)} 给多种门控激活引入向量化加载。取其公开提取版 SiLU 乘法，用预训练的门控与上投影权重，提前拼接为同一矩阵。以下比较保持投影和注意力不变。在 Qwen2.5-3B 的第 19 个 MLP 取到真实输入，依次计时该激活、这个 MLP、仅改该处的模型和 36 处都改的模型。

    ### 同一条请求，在四个层次上配对

    {tab("请求|旧整模 ms|激活|MLP|单处整模|全换整模|全换 μs",settings,"lrrrrrr")}

    解码保留 128 个历史 token，B 是批量。预填充批量为 1。百分比相对于该层次的旧版，末列为整模时间差。隐层输入和真实请求来自各自的全旧前向。单测前触及 256 MiB 缓冲区。

    **解码批量 1 和 64。** 两种负载下，激活都节约约 5.12 μs。MLP 分别节约 4.35 和 3.07 μs。只换一处，整模点估计略慢，但区间均在 ±1% 内。全部换完，批量 1 节约约 201 μs，批量 64 只节约 71 μs。后者旧整模还要多运行约 10 ms。

    ### 扩展至五个模型的 30 个设置

    2 个设置的重复旧基线不稳。其余 28 个中，26 个确认局部加速，其中 25 个单处整模仍在 ±1% 内。扩大到全网后，16 个局部加速的设置仍在带内，7 个满足严格累积收益判据。进一步要求每条确认请求都满足，累积还剩 6 个。

    30 项全换与同样拼接投影的旧版输出都逐值相等，7,560 个预测位置没有一个改变首选 token。与未拼接的原生模型相比，新旧各有 15 个位置不同。这些差异不能计入 PR 的影响。
    ""","LM.md TRANSFER.md lm_scope_summary transfer_settings transfer_summary fidelity",kind="dense")


PRS=[26234,27931,29512,5614,4733]


def pr(n):
    return link("FI" if n<=5614 else "vLLM",n)


def choices(b):
    table="deployment_summary"
    data=rows(table,mode="both",gate="speed10")
    assert all(int(x["invalid_screen"])==int(x["slower"])==0 for x in data)
    assert all(int(x["switch"])==0 for x in data if x["test"] in ("module","middle","all"))
    assert all(int(x["faster"])==int(x["missed"])==0 for x in data if x["deployment"]=="middle")
    screen=[]
    fidelity=[]
    for n in PRS:
        a=one(table,pr=n,mode="both",test="evict",gate="speed10",deployment="all")
        m=one(table,pr=n,mode="both",test="evict",gate="speed10",deployment="middle")
        assert int(a["missed"])==0
        screen.append((pr(n),a["switch"],a["local_gain"],m["inside"],a["faster"],a["inside"],a["unresolved"],a["unstable"]))
        z=one("fidelity_counts",phase="all",study="lm_scope",pr=n)
        assert z["top_total"]=="7560" and z["settings"]=="30"
        fidelity.append((pr(n),z["exact"],z["strict"],z["top_changed"],z["old_to_ref"],z["ref_changed"]))
    assert [x[4] for x in screen]==["0","9","7","1","0"]
    b.add("models","lm-choice","同一个加速门槛，应该用在哪一层？",f"""
    五个解码模型分别测两项 RMSNorm 和三项融合激活改动。每个 PR 有 30 个设置。给定模型和请求类型，只能选旧版或新版。筛查轮取旧模型中间层的真实输入，先扫过 256 MiB，再运行单次算子。首轮 6 条请求通过数值检查且加速达到 1.10× 就选新。另两轮按整模 ±1% 和双基线判定。

    ### 用算子作选择，分别看单处与全换的结果

    {tab("改动|选新|局部复现|单处带内|全换快|带内|跨界|不稳",screen)}

    局部复现要求两轮局部耗时比的区间上界均不超过 1 / 1.10。最后四列是选新后全换的结果。单处没有确认超出带宽的收益，全部替换也没有确认损失。#4733 仅作诊断。跨界指区间跨过 ±1% 的判定线，不稳指两次旧版计时差异过大。

    **同一门槛用在模块、单处整模或全换整模上，都会拒绝全部设置。** 这样会分别漏掉 #27931 的 9 项、#29512 的 7 项和 #5614 的 1 项整模收益。这组结果无法比较各规则能阻止多少全换损失。

    ### 整模全换后，输出检查一样严格吗？

    {tab("改动|逐值相等|逐元素通过|新旧不同|旧与原生不同|新与原生不同",fidelity)}

    前两列按 30 个设置计，要求三轮都通过。逐元素容差为 0.001 × (1 + |旧值|)。后三列分别数 7,560 个预测位置中首选 token 不同的位置。原生模型保留其自身的投影和归一化。

    RMSNorm #26234 的 30 项比较全部满足原定相对 L2 ≤ 0.005，最大为 0.00496，但 7 个设置中共有 11 个位置的首选项改变。若用逐元素规则，这个 PR 的 30 个全换比较都不合格。不能据此判断生成质量。
    ""","LM.md CHOICE.md deployment.py deployment_summary deployment_decisions FIDELITY.md fidelity_counts fidelity",kind="dense")

    plans=[("evict","单测，先扫缓冲区"),("repeat","单测，紧邻重放"),
           ("module","包含它的运算"),("middle","单处整模"),("all","全换整模"),
           ("additive","单测差值 × 位置数")]
    rows1=[]
    for key,desc in plans:
        a,b1,f=[one(table,pr=n,mode="both",test=key,gate="latency1",deployment="all")
                for n in (27931,29512,5614)]
        rows1.append((desc,*(x["switch"]+" / "+x["faster"]+" / "+x["missed"] for x in (a,b1,f))))
    good=rows("deployment_decisions",test="evict",gate="latency1",pr=27931,deployment="all",both="faster")
    assert len(good)==9 and all(r["path"]=="prefill" and r["tokens"] in ("512","2048") for r in good)
    costs=[]
    for key,desc in plans[:-1]:
        x=one(table,pr=27931,mode="both",test=key,gate="latency1",deployment="all")
        costs.append((desc,fmt(x["capture_s"]),fmt(x["measure_s"]),x["inside"],x["unresolved"]))
    b.add("models","lm-threshold","把门槛改成节时 1%，哪些收益还会被漏掉？",f"""
    保持全换的验证方式，把筛查条件降到该测量层次的耗时缩短超过 1%。以下三项改动都有确认的全换收益。其余两项没有此类收益。每格依次为**筛查选新数 / 后续确认收益数 / 留用旧版错过的收益数**。每列仍是 30 个设置。

    {tab("首轮用什么作决定|#27931|#29512|#5614",rows1)}

    **RMSNorm #27931。** 9 项全换收益都来自预填充 512 或 2,048 个 token。紧邻重放筛出 14 项，包含全部 9 项。包含后续 MLP 的测试漏掉 1 项。只改中间一处做整模筛查会漏掉 9 项。

    单测时间差乘上位置数，再除以同一轮全旧整模时间，筛查预计节时超过 1% 的设置。这个估计在 #29512 上保留了全部收益，在 #27931 上漏掉 4 项。它还需要知道全旧模型时间。

    ### 以 #27931 为例，30 个设置的首轮计时要多久？

    {tab("测量范围|准备秒|测量秒|选新后带内|选新后跨界",costs)}

    准备与测量按捕获组计。单处和全换整模在同一组里，包含其它位置与重复基线，两行不能相加。两种单测共用准备。没有分摊加载模型、获取中间张量和启动进程的时间。各组候选数量与计时轮数不同。

    **合并前可以先明确部署范围。** 只在中间一处安排整模测试会低估重复调用的收益。若准备全换，应在拟部署的范围复核，并单独设定值得关心的整模时间差。这些选择规则为事后分析，不能当作独立验证的新方法。
    ""","CHOICE.md deployment_summary deployment_decisions lm_scope_summary BASELINES.md",kind="dense")
