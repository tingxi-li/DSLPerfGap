"""An additional upstream project and real-logit deployment, kept separate by construction."""
from collections import Counter
from statistics import median
from book import TABLES,fmt,one,pct,rows,tab

OPS={1675:"偏置与最大值",1676:"贪心选词",1769:"草稿行准备",1853:"解码元数据",1854:"置信度输入",1846:"专家路由*"}
ALGO={"minimum":"从小到大","maximum":"从大到小","extremes":"两端交替",
      "unit":"单位变化","boundary":"二进制边界","path":"新分支","small":"最小参数","uniform":"均匀随机"}
NETS={"tiny":"TinyLlama 1.1B","qwen":"Qwen2.5 0.5B","pythia":"Pythia 410M",
      "smol17":"SmolLM2 1.7B","q25_3":"Qwen2.5 3B"}
LABEL={"loss":"↑","gain":"↓","bounded":"≈","open":"?","unresolved":"?","unstable":"*","invalid":"—","inside":"≈"}
FORECAST={"unchanged":"假定不变","relative":"照搬局部百分比","published":"原 PR 节约率 × 局部占比",
          "cold":"独立测量的时间差","tail":"紧接模型的时间差"}


def url(p):
    return f"[#{p}](https://github.com/ModelTC/LightLLM/pull/{p})"


def total(x,k):
    return sum(int(float(t[k])) for t in x)


def yes(t):
    return t=="1"


def panel(b):
    if not (TABLES/"light_panels.csv").is_file():
        return
    data=[one("light_panels",pr=p,phase="graph") for p in OPS]
    assert total(data,"additional")==391 and total(data,"public")==17
    group=[t for t in data if t["sample"]=="paired" and yes(t["admit"])]
    harm=sum(int(t["loss"])>0 for t in group)
    reversal=sum(int(t["target_reversal"])>0 for t in group)
    pairs=sum(int(t["plus2"])>0 for t in group)
    combined=sum(int(t["joint_loss"])>0 for t in group)
    assert len(group)==5 and total(group,"additional")==342
    assert total(group,"gain")==342 and not (harm or reversal or pairs or combined)
    detail=[]
    for t in data:
        p=int(t["pr"])
        detail.append((url(p),OPS[p],t["public"],fmt(t["printed_speed"]),fmt(t["local_speed"]),
                       t["additional"],t["gain"],t["loss"],t["plus2"]))
    b.add("changes","light-panel","换到 LightLLM，公开加速能延续到新输入吗？",f"""
    在此前未测的 LightLLM 上，从 2026 年 11 月起至 12 月 24 日的 132 个主线提交中，47 个标题以 perf( 开始。按采样、解码、推测执行和专家等范围选出 12 项，核对单卡前向路径、形状与公开耗时，保留 6 项。**先看过公开信息，再固定 17 个公开输入和 391 个增测输入，之后才在本机计时。**

    {tab("PR|算子|原例|H200 倍|A100 倍|增测|快|慢|另加 2 µs",detail,"llrrrrrrr")}

    前五项的提交账号相同。H200 列为 PR 中原耗时除以新耗时的几何平均。A100 列为本机复测原例、单次图回放的首轮几何平均。快慢和另加 2 µs 只数增测输入，后一列是慢中还有绝对增时证据的部分。

    **五项都通过两关，342 个增测输入全部确认加速。** 两关均要求平均加速至少 1.10 倍且任一原例增时不超过 20%。这组结果提醒我们，不能从几个反转案例推断每个项目都会出现回归。

    *专家路由 {url(1846)} 单列。PR 提到 Hopper 和融合缩放，落地代码的分组 TopK 入口没有架构门槛，模型外层仍另做缩放。这里只重建单组 TopK，无法确认原作者实际测量的版本。以上均不作设备或编译器版本归因。
    ""","LIGHT.md light_frame.csv light_sources.csv light_public light_panels light_links",kind="dense")


def clocks(b):
    if not (TABLES/"light_panels.csv").is_file():
        return
    data=rows("light_panels")
    public=rows("light_public")
    compact=[]
    modes=rows("light_modes",first="graph",second="eager")
    for p in OPS:
        x={t["phase"]:t for t in data if int(t["pr"])==p}
        g=x["graph"]
        def tag(k):
            t=x[k]
            return fmt(t["local_speed"])+" / "+t["loss"]
        compact.append((url(p),fmt(g["mimic_speed"]) if g["mimic_speed"] else "—",tag("graph"),tag("packed"),
                       tag("eager"),total([u for u in modes if int(u["pr"])==p],"reversed")))
    count=[t for t in public if t["author_speed"]]
    assert len(count)==13
    b.add("changes","light-modes","连续回放、单次回放和普通调用怎样影响筛查？",f"""
    尺寸对应不等于测量条件相同。对 LightLLM 的 13 个公开输入，按原作者报告的统计方式再测一次。每个图含 10 或 16 次调用，每个样本回放 50 次。前两项取两组各 7 次的中位数再平均，另外两项取 11 次的中位数。

    {tab("PR|原计法|写后单次|连续回放|普通调用|方向相反",compact)}

    原计法列只给本机原例的几何平均加速比。其后三列的左值为本机原例加速比，右值为增测输入中确认回归的个数。末列在全部输入上比较写后单次与普通调用，要求两边都确认且一快一慢。

    **同一改动能否过关也取决于调用方式。** 普通调用下 #1675 的平均加速为 1.74 倍，但最慢原例增时 23.17%，未过关。#1676 仍过关，63 个增测输入中 24 个慢逾 20%，均满足 2 µs 和同时界限。两种回放中这 24 个都加速。

    两种图用 CUDA 事件计时。单次在计时前写 256 MiB。连续回放先执行一遍同图，再按调用数折算。普通调用用主机计时至同步，包含分配与提交。每种条件都有 31 个随机配对块。

    预检含并列顺序、FP64 对数概率参考和对原地址写入新输入后复验。两份旧版独立捕获，两个复测进程都须通过两种对照。
    ""","LIGHT.md light_origins.csv light_public light_modes light_process CONTROL_FIELDS.md",kind="dense")


def budget(b):
    if not (TABLES/"light_budgets.csv").is_file():
        return
    budget=rows("light_budgets",sample="paired")
    lookup={(t["policy"],t["kind"],float(t["limit"])):t for t in budget}
    detail=[]
    for method,name in ALGO.items():
        q=lookup[method,"count",2.]
        detail.append((name,*(fmt(lookup[method,"count",k]["located"]) for k in (1,2,5)),
                       fmt(q["unsupported"]),fmt(q["seconds"]),fmt(lookup[method,"seconds",.25]["located"])))
    g=lookup["uniform","count",2.]
    assert float(g["harm"])==0 and all(not float(t["located"]) for t in budget)
    b.add("testing","light-budget","没有回归时，只能比较成本与误报",f"""
    只看 LightLLM 同一账号的五项可对应改动。{int(g["admitted"])} 项通过公开与本机两关，其中 {int(float(g["harm"]))} 项在增测列表中回归。分母按 PR，每项最多贡献一次定位。所有排序在 GPU 预检前固定，使用输入描述和源码中的条件。

    {tab("顺序|1 项|2 项|5 项|2 项误拦|合计秒|0.25 秒",detail)}

    前三列给首次报警即命中确认回归输入的 PR 数。误拦指报警但增测列表里没有确认回归的 PR。秒数为两项预算下所有放行改动的测试耗时总和。最后一列改给每项 PR 四分之一秒。均匀随机按次数计算精确期望，按时间使用 8,192 次排列。

    **范围。** 每次只动公开样例的一个参数，保留整数增减、缩小和二进制边界提议，再加分块、布局、并列、稀疏掩码等控制。路径分组从源码推断，不能保证真实分支发生变化。计费包括准备、校验和三种计时，排除进程启动、预检与复测。这里重排已有观测，未独立运行每条排序。

    **没有阳性，检出率和漏报率均无定义。** 表内的 0 是定位数量。取两项时，单位变化和最大优先都没有误拦，开销分别为 {fmt(lookup["unit","count",2.]["seconds"])} 和 {fmt(lookup["maximum","count",2.]["seconds"])} 秒。五项共用部分实现，另一个路由改动单列。
    ""","LIGHT.md light_grid.csv light_order.csv light_budget_prs light_budgets",kind="dense")


def percent(t,phase):
    if not yes(t["valid"]):
        return "—"
    return fmt(t[phase+"_pct"],2,signed=True)+LABEL[t[phase+"_label"]]


def real_scores(b):
    if not (TABLES/"greedy_matches.csv").is_file():
        return
    allrows=rows("greedy_matches")
    assert len(allrows)==30
    for kind in ("prefill","decode"):
        selected=[x for x in allrows if x["context"]==kind]
        name="预填 512 个词元" if kind=="prefill" else "缓存 511 个后解码一步"
        detail=[]
        for key,title in NETS.items():
            for v in (1,4,16):
                t,=[x for x in selected if x["model"]==key and x["batch"]==str(v)]
                detail.append((title if v==1 else "",v,
                               *(percent(t,s) for s in ("synthetic","cold","repeat","tail","full"))))
        b.add("models","greedy-"+kind,f"贪心选词　{name}",f"""
        将 {url(1676)} 的父版和合并版接在同一模型的末尾，输出第一最大值 ID 及其归一化对数概率。每个数是耗时的百分比变化，负数更快。仅整模一列测完整前向，前四列只计选词。

        {tab("模型|批量|合成|真实|紧接重复|接在模型后|整模",detail)}

        合成与真实都在图回放前写过 256 MiB。紧接重复使用同一真实输入，接在模型后使用前向刚写出的同一块显存。整模将前向与选词放进一个图，中间没有插入计时事件。

        ↑ 或 ↓ 表示确认变慢或变快。选词门槛为慢逾 20% 或加速逾 1.10 倍，整模为 ±1%。≈ 为整模界内，? 为未定，* 为对照不稳，— 为不可比。
        ""","GREEDY.md greedy_inputs greedy_cells greedy_matches",kind="dense")


def forecast(b):
    if not (TABLES/"greedy_matches.csv").is_file():
        return
    study=[t for t in rows("greedy_matches") if yes(t["valid"])]
    count=Counter(t["full_label"] for t in study)
    d=rows("greedy_overview",evidence="actual",margin=1)
    summary=[]
    for name,desc in FORECAST.items():
        observed={u["context"]:u for u in d if u["method"]==name}
        full=observed["all"]
        summary.append((desc,*(fmt(observed[c]["median_abs"],3) for c in ("prefill","decode","all")),
                        full["correct"],full["gain_as_bounded"],full["bounded_as_gain"]))
    allowed=len(study)
    clear=count["bounded"]+count["loss"]+count["gain"]
    b.add("models","greedy-predict","只测旧版整模，能否预判新版是否值得换入？",f"""
    在 LightLLM {url(1676)} 上，首轮只向预测规则提供旧版整模耗时和选词计时。把预填与解码放在同一组文档上，各取批量 1、4、16，使用五个预训练模型。后两轮换两组新文档，测新版完整前向核对预测。

    **共 {allowed} 个可比设置。** 整模确认加速超过 1% 的有 {count["gain"]} 个，慢逾 1% 有 {count["loss"]} 个，落在 ±1% 内有 {count["bounded"]} 个，其余 {allowed-clear} 个未定或对照不稳。选择同一 PR 接到多个模型，实验单位仍为一项改动。

    **局部收益有多大？** 紧接模型输出时，选词耗时下降的中位数为 {fmt(-median(float(t["tail_pct"]) for t in study))}%，但它只占旧版整模耗时的 {fmt(median(float(t["tail_share_pct"]) for t in study))}%（中位数）。实测整模耗时下降的中位数为 {fmt(-median(float(t["full_pct"]) for t in study))}%。Qwen2.5 0.5B 批量 4 的选词都快约 87%，整模在预填时只快 0.49%，解码时快 2.48%。

    {tab("估计方式|预填|解码|全部|判对|漏益|夸益",summary)}

    前三列是预测误差绝对值的中位数，单位为百分点。判对在结果明确的 {clear} 项中比较加速、界内、回归三分类。漏益指确认加速却预测界内，夸益指界内却预测加速。误差列保留所有可比设置。门槛与估计方式预先固定。

    **时间差如何折算？** 把选词节省的微秒数除以旧版整模耗时。第一种实测时间差来自独立回放，第二种紧接模型输出后测量，后者需要运行旧版模型。原 PR 估计按公开加速比折算旧版选词可节省的时间。所有结果针对 Transformers 里的单次模型调用，未测服务吞吐。
    ""","GREEDY.md greedy_predictions greedy_overview greedy_matches",kind="dense")


def matched(b):
    if not (TABLES/"light_clock_menu.csv").is_file():
        return
    seq=rows("light_clock_menu")
    assert len(seq)==141 and total(seq,"flagged")==53
    def subset(p,s):
        return [x for x in seq if int(x["pr"])==p and (s=="all" or yes(x[s]))]
    def counts(p,s):
        a=subset(p,s)
        joint=sum(x["wall_graph_joint"]=="gain" and x["wall_new_joint"]=="loss" for x in a)
        return (url(p),{"all":"全部","public":"公开","flagged":"原慢例"}[s],len(a),
                sum(x["wall_graph"]=="gain" for x in a),sum(x["wall_new"]=="loss" for x in a),
                total(a,"reversed"),total(a,"opposite"),joint)
    pairs=[counts(p,s) for p in (1675,1676) for s in ("all","public","flagged")]
    n=total(seq,"reversed")
    repeat=total(seq,"repeated")
    turn="同一只主机时钟也测到反转，单靠计时器差异无法解释这些输入。" if n else "本轮同一只主机时钟未确认从图快到直接调用慢的反转。"
    b.add("mechanism","light-matched","把图回放和直接调用放到同一只时钟上",f"""
    首轮 LightLLM 实验同时改变了计时器、调用方式和前置工作。这里选择曾在普通调用上变慢的两项，重新测完全部 141 个输入。对每一对都从主机同步后开始计时，到设备同步返回为止。旧版和合并版各自测直接调用与单次图回放。

    {tab("改动|输入集|总数|图快|直接慢|图快且直接慢|相反|同时仍反转",pairs,"llrrrrrr")}

    **{n} 个输入同时确认图回放加速和直接调用变慢。** {turn} 在前一实验的 53 个额外慢例中，本次有 {repeat} 个符合这个条件。原慢例和公开输入均包含在全部中。

    图快要求上界低于 1/1.10，直接慢要求下界高于 1.20。相反指图慢且直接快。最右一列对六种读数、六组比较和全部输入收紧界限。所有结果都先检查各自的旧版重复对照。图回放复用固定地址。

    两项改动的作者相同。前一轮 #1675 在原有普通调用的公开门槛已不达标，#1676 仍达标。保留原判定，未把本次计时加入放行样本。
    ""","LIGHT_CLOCKS.md light_clock_menu light_clock_summary light_clock_effects",kind="dense")


def submission(b):
    if not (TABLES/"light_clock_menu.csv").is_file():
        return
    def layout(p,k):
        t=one("light_clock_summary",pr=p,mode="wall",sample="reversed",test=k)
        label={"new":"原调用 / 父版","pool":"复用 / 父版","bound":"直接启动 / 父版","buffers":"复用 / 原调用","prepare":"直接启动 / 复用"}[k]
        def val(key):
            return fmt(t[key]) if t[key] else "—"
        outside=sum(int(t[x]) for x in ("open","inside","late","invalid","unstable"))
        assert outside+int(t["loss"])+int(t["gain"])==int(t["n"])
        return (url(p),label,val("ratio"),val("gap"),t["gain"],t["loss"],outside,t["joint_gain"])
    data=[layout(p,k) for p in (1675,1676) for k in ("new","pool","bound","buffers","prepare")]
    b.add("mechanism","light-submit","复用缓冲区、预先准备启动，效果各有多大？",f"""
    只在本轮图快且直接慢的输入上做解释。先通过原接口提供固定的缓冲区，随后在相同地址和流上直接提交已解析的两次 Triton 启动。图外核对函数、非指针参数和网格，保留原始合并版与父版。每行比值为前者耗时除以后者。

    {tab("改动|比较|比值|差 µs|快|慢|其余|同时快",data,"llrrrrrr")}

    比值和时间差分别取有效输入的中位数。前三行按原算子标准。后两行单独比较相邻步骤，需同时超过 5% 和 2 µs 才记方向。其余包含界内、未定或不可比。最后一列收紧多重比较界限。

    直接启动同时绕过包装逻辑、形状检查、参数准备和缓存查找。两项诊断没有给旧版作对称优化。减少开销只能说明这些工作合在一起有影响，固定地址的实验不能直接取代用户接口。
    ""","LIGHT_CLOCKS.md light_clock_summary light_clock_call.py light_clock_runs",kind="dense")


def preceding(b):
    if not (TABLES/"light_clock_menu.csv").is_file():
        return
    modes={"wall":"同步到完成","return":"到主机返回","write":"写后到完成","write_return":"写后到返回","event":"空队列事件","lead":"提前提交事件"}
    def data(p):
        n=one("light_clock_summary",pr=p,sample="all",mode="wall",test="new")["n"]
        for kind,title in modes.items():
            v=one("light_clock_summary",pr=p,sample="all",mode=kind,test="new")
            assert v["n"]==n
            yield (url(p),title,v["gain"],v["loss"],v["inside"],v["open"],int(v["invalid"])+int(v["unstable"]),
                   v["late"],fmt(v["ratio"]) if v["ratio"] else "—")
    b.add("mechanism","light-precede","直接调用的时间量到了哪一步？",f"""
    对相同输入使用合并版原始调用，与同条件父版比较。主机侧记录返回和同步完成两个时刻。另测两组 CUDA 事件，一组从空队列提交，另一组在开始事件前排入约 3 ms 的设备工作。

    {tab("改动|计时范围|快|慢|界内|未定|排除|迟交|中位比",[*data(1675),*data(1676)],"llrrrrrrr")}

    “写后”在计时前写 256 MiB 并同步。排除包括数值失败或旧版对照不稳。提前提交时，两次复测中任一实现、任一块在提交末事件时已经越过起点，整项就记为迟交。中位比只含有效输入。

    空队列事件可能包含等待主机的间隙，主机返回时间也可能包含等待设备的开销。表中各行有相同输入，不能累加为独立样本。
    ""","LIGHT_CLOCKS.md light_clock_summary light_clock_records light_clock.py",kind="dense")
