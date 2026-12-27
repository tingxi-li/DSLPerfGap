"""Index access and call path. Changes of a ratio are separate from absolute timing changes."""
from statistics import median
from book import fmt, link, one, pct, rows, tab, yes

FG="https://github.com/flagos-ai/FlagGems/blob/"
MERGE=FG+"bc974858be5f26b2ef4e57897e9170aa3932baf0/src/flag_gems/"
CAND=FG+"549398f227c27e276438a055ea3555733a96efa8/src/flag_gems/ops/index.py#L787-L797"
MODEL={"qwen":"Qwen","tiny":"TinyLlama"}
IDS={"real":"真实文本","shuffle":"打乱","sort":"排序","relabel":"同步重编号",
     "uniform":"均匀抽样","distinct":"互异","hot64":"仅 64 行","one":"仅 1 行"}


def mechanism(b):
    fixed = dict(pr=4579,model="tiny",length=2048)
    data=[]
    for p,name in IDS.items():
        local=one("lookup_summary",phase="lookup",arm="new",prep="evict",pattern=p,**fixed)
        vals=[int(r["distinct"]) for r in rows("lookup_patterns",pattern=p,**fixed) if r["run"]!="0"]
        assert len(vals)==12
        if p=="real":
            interaction="参照"
        else:
            effect=one("index_effect",pattern=p,prep="evict",**fixed)
            interaction=fmt(effect["both_lo"],3)+" – "+fmt(effect["both_hi"],3)
        data.append((name,fmt(median(vals),1),fmt(local["old_us"],3),fmt(local["new_us"],3),
                     fmt(local["ratio"],3),interaction))
    b.add("mechanism","index","输入影响延迟，也会改变优化的收益吗？",f"""
    真正的文本会反复访问相同的词。用均匀随机索引代替它，可能改变两个版本各自完成的工作。开发者更关心的是，这会把一次提升误判成回归吗？

    ### 固定 TinyLlama 的权重与 2,048 个位置

    用 {link("FG",4579)} 访问 32,000 × 2,048 的 FP16 词表。下面给出每次访问前触及 256 MiB 数据时的结果。每个输入来自一条独立计时序列，含 31 个交错配对块。唯一行数取两轮共 12 个请求的中位数。

    {tab("索引|唯一行数|旧版 μs|新版 μs|新 / 旧|交互比区间外沿",data)}

    **读法。** 交互比等于该分布的新旧耗时比除以同一请求真实索引的新旧耗时比。先在请求内相除，再按请求重采样。区间外沿覆盖两轮确认、每轮两份旧版分母。1 表示分布未改变 PR 的相对效果。

    ### 均匀抽样把两个版本一起推慢了 31.25%

    仅用一行，旧版和新版都节约 3.072 μs。打乱和排序只改变先后次序。给词表行与 ID 同步重编号还能逐元素保留原始输出。这三项的中位耗时都与真实输入一致。均匀抽样、全异、64 热行与单行构成不同的压力条件，不能将全部差异归因于某一项硬件行为。
    ""","DISTRIBUTION.md INDEX.md lookup.py lookup_patterns lookup_summary index_effect")

    stats=[]
    for pr in (1046,4579):
        for mode,label in (("evict","扫过 256 MiB"),("repeat","紧邻重放")):
            sample=rows("index_effect",pr=pr,prep=mode)
            assert len(sample)==42
            counts=[sum(int(x[k+"_x10"])!=0 for x in sample)
                    for k in ("old","new","stock","duplicate","both")]
            inside=sum(float(x["both_lo"])>=1/1.1 and float(x["both_hi"])<=1.1 for x in sample)
            stats.append(("#"+str(pr),label,*counts,inside))
    assert sum(r[-1] for r in stats)==137 and not any(r[-2] for r in stats)
    obs=rows("lookup_selection")
    assert len(obs)==36 and sum(x["linearized_candidate"]=="True" for x in obs)==18
    assert sum(int(x["checks"]) for x in obs)==7776
    b.add("mechanism","interaction","168 项比较中，哪些证据足够精确？",f"""
    将上页设计扩展到 {link("FG",1046)} 的 index_select、{link("FG",4579)} 的高级索引。每个 PR 在两个模型、128 / 512 / 2,048 个 token、两种访问条件下都用 7 种变换与真实输入比较。每行有 42 项，部分来自同一请求。

    ### 有多少项超过 1.10 倍？

    {tab("改动|条件|旧版|新版|原生|A/A|交互超界|交互在界内",stats,"llrrrrrr")}

    旧版、新版、原生三列比较各自对输入的敏感性。A/A 用两次旧版捕获的比值替代新旧比来计算交互。区间全部高于 1.10 或低于 1 / 1.10 才计为超界。原生方法为 PyTorch 的 embedding。

    **没有一项确认交互超界。** 137 项的区间完全落在界内，31 项仍跨界，全部来自 #4579。这一实现的访问时间常常只有几个微秒，1 μs 的差别就可能很大。即便把界限扩大到 1.20 倍，也应保留计时粒度这一限制。

    ### 确认执行条件，避免把结果归结为没有进入新分支

    **#4579 的筛查输入**是两组索引，分别访问四维张量中间两个维度。模型只用一个索引向量取词表的行。三轮、两个模型、三个长度，共 18 次记录中，新版的[候选配置判断]({CAND})均返回非空。该诊断能确认形状符合分支条件，不能确定每次执行的最终调优参数。

    查表与完整前向使用相同的 Multi-News 文档和分词配置。两个改动的索引频数摘要逐项相同。合计 7,776 次输出检查全部精确相等，包括重复的旧版和原生参照。分布交互的区间分析在部分结果可见后设计。
    ""","history_inputs.csv fg_ops.py lookup_selection.py lookup_selection lookup_index_changes index_effect",kind="dense")


def model(b):
    cells=[]
    for pr in (1046,4579):
        for m,label in MODEL.items():
            for n in (128,512,2048):
                key=dict(pr=pr,model=m,length=n)
                q=one("model_baselines",study="lookup",arm="new",**key)
                s=one("model_baselines",study="lookup",arm="stock",**key)
                a=one("lookup_projection",prep="evict",**key)
                assert yes(a,"exact") and yes(q,"valid_all") and q["every"]=="inside"
                assert s["every"]==("inside" if pr==4579 else "faster")
                cells.append(("#"+str(pr),label,n,fmt(a["local_old_us"],1),fmt(a["old_ms"],2),
                              pct(q["ratio"]),pct(s["ratio"])))
    before=one("prs",pr=1046)
    after=one("prs",pr=4579)
    b.add("models","lookup","查表只发生一次，替换的基线很重要",f"""
    两个改动在各自的开发输入上分别达到 {fmt(before["dev_gain"])}× 和 {fmt(after["dev_gain"])}×。将两对实现分别接入 Qwen2.5-0.5B 或 TinyLlama 的输入嵌入层。每次前向执行一次查表，计算最后一个位置的 logits。这里只比较 CUDA 图重放。

    {tab("改动|模型|长度|旧查表 μs|旧整模 ms|新版整模|原生整模",cells,"llrrrrr")}

    两列百分比都以本行旧版整模作分母，查表一列为单测。12 个新版整模设置中，每条确认请求对两份旧版分母的变化都在 ±0.41% 内。合并前能观察到的单测加速，未在这些输入的图重放中延续。

    ### 如果开发者可以直接调用原生接口

    **#1046** 取第 0 维时，两个版本均先将[选取维移至末尾并连续化]({MERGE}utils/shape_utils.py#L201-L209)，再[恢复输出排列]({MERGE}ops/index_select.py)。在 Qwen 的 128-token 请求中，旧版单测为 2,666 μs，原生为 8.2 μs。改用原生接口后，整模节省约 2.63 ms。#4579 与原生接口之间没有这么大的差距。

    选择用哪个接口，以及是否把接口内部的一次改动合并，涉及两项不同的决策。原生接口的优势不能计为 #1046 引入的回归。
    ""","lookup_summary lookup_projection model_baselines FOLDS.md",kind="dense")


def grid(b):
    slug="https://github.com/sgl-project/sglang/blob/dc0b3eb68fa9ee55233b82fbdee074a471153f62/"
    timing="https://github.com/triton-lang/triton/blob/v3.4.0/python/triton/testing.py#L73-L128"
    source="rank_local_mechanism"
    panel=[]
    for label,phase,prep in (("原计时器","published",""),("单次，预先扫过","merged","evict"),
                            ("单次，紧邻重放","merged","repeat")):
        full=rows(source+"_gates",phase=phase,prep=prep,subset="full")
        check=rows(source+"_gates",phase=phase,prep=prep,subset="ci")
        sample=rows(source+"_summary",phase=phase,prep=prep,baseline="old",arm="new")
        assert len(full)==len(check)==3 and len(sample)==22
        assert all(yes(r,"pass_gate") for r in full+check)
        assert all(yes(q,"valid") and yes(q,"exact") and float(q["max_ratio"])<1 for q in sample)
        assert phase=="published" or all(yes(q,"gain") for q in sample)
        panel.append((label,*(fmt(median(float(q[k]) for q in sample),3)
                              for k in ("old_us","new_us","delta")),
                      *(fmt(min(float(q["gain"]) for q in rs))+" – "+fmt(max(float(q["gain"]) for q in rs))
                        for rs in (check,full))))
    b.add("mechanism","rank-grid","同样节省约 7 μs，加速倍数可以翻倍",f"""
    {link("SGL",30948,"SGLang #30948")} 将词表分片上的掩码、查表和置零合并到一次 Triton 调用。我们取[合并时的基准]({slug}test/registered/jit/benchmark/bench_vocab_parallel_embedding.py)，核实掩码辅助函数在父提交和合并提交中相同。保留基准的两个入口和单因素设计。这是额外选取的案例。

    ### 完整的 22 项测试都能复现加速

    {tab("计时方式|旧版 μs|新版 μs|差值 μs|短集加速 ×|全集加速 ×",panel)}

    每个输入先取三轮中位数，表中耗时和差值列再分别取 22 项的中位数。最后两列给出三轮中各自几何平均加速倍数的范围。短集是源码中为 CI 指定的两个参数配置，不能据此认定它们实际阻止过合并。

    **工作负载。** 默认 120 个 token，隐藏维 6,144，词表 128,256，分成 8 份，BF16。短集另含 1 个 token。全集还改变 token 数、隐藏维、词表与分片组合、精度和归属，包含全在本地与全在其他分片两端。两种单次测量都在所有输入上确认加速超过 1.10×。两条路径都通过精确数值检查。

    ### 为什么不能只带走一个倍数？

    上游调用 [Triton 图计时器]({timing})，把按预估时间决定的多次调用放在同一张图中再均摊。单次比较每个区间只重放一次，按配对块交错两版与旧版副本。两边的时间都随计时方式改变，约 7 μs 的节省却相近。不同计时器同时改变了重复、计时边界和输入预处理，无法把差异完全归于一项固定开销。

    这里只测试了[多分片分支]({slug}python/sglang/srt/layers/vocab_parallel_embedding.py#L520-L554)的本地工作。单分片走另一条路径。通信、多卡并行和服务吞吐量都不在估计中。
    ""","DISTRIBUTION.md rank_local.py rank_local_mechanism_gates rank_local_mechanism_summary",kind="dense")


def ownership(b):
    panel=[]
    z=rows("index_effect",pr=30948)
    assert len(z)==96 and sum(r["new_x10"]!="0" for r in z)==3
    count=[sum(float(r["both_lo"])>=1/f and float(r["both_hi"])<=f for r in z) for f in (1.1,1.2)]
    assert count==[88,96] and all(r["both_x10"]=="0" for r in z)
    runs=rows("rank_local_summary",arm="new")
    assert len(runs)==192 and all(yes(r,"gain10") and yes(r,"exact") and yes(r,"valid_screen") for r in runs)
    for name,label in MODEL.items():
        for batch,length in ((1,128),(1,2048),(4,2048)):
            q,r=[one("rank_max_summary",model=name,batch=batch,length=length,prep="evict",pattern=k)
                 for k in ("real","relabel")]
            panel.append((label,f"{batch} × {length}",
                          *[fmt(float(t["busiest"])*100,1)+"%" for t in (q,r)],
                          *[fmt(t["new"],2) for t in (q,r)],
                          *[fmt(t["ratio_max"],3) for t in (q,r)]))
    b.add("mechanism","rank-input","改变词表归属，同时逐元素保留查表结果",f"""
    在 {link("SGL",30948,"SGLang #30948")} 上做第二个实验。用两个预训练模型的 FP16 词表和 Multi-News 请求，将词表分成 8 份。给所有 ID 施加一次随机双射，同时置换词表。这样保留位置、相等关系、词频集合和原始输出，改变每份词表服务的索引和地址。

    ### 负载更均匀，实际耗时能减少多少？

    {tab("模型|批量 × 长度|原占比|改占比|原 μs|改 μs|原新 / 旧|改新 / 旧",panel,"llrrrrrr")}

    占比是任务最重的分片负责的 token 数占全部的比例。耗时列分别是改编号前后，新版最慢分片的中位耗时。每个请求先对八份分别计时，再在新旧两版中各取最大值，最后按请求汇总。最后两列是两个最大值之比。每次测量前扫过 256 MiB。

    **Qwen 批量 4。** 最大份额从 84.6% 降到 22.3%。新版最耗时的分片从 23.30 降到 19.97 μs。具体看编号 0，它的新版耗时下降约 15.5%，旧版也下降约 5.5%。相对收益的交互比区间外沿为 0.878 到 0.922，跨过了 1 / 1.10。

    ### 分开报告耗时变化和优化收益

    6 种输入规模、8 个分片和两种计时准备得到 96 个重编号对照。新版自身耗时有 3 项改变超过 1.10 倍，其中两项仅差 1.024 μs。对新旧比的影响有 88 项区间完全落在 1 / 1.10 到 1.10 内，其余 8 项未决。扩大到 1.20 后全部在内。原编号和新编号下的 192 次比较全都确认加速。

    八份在一张卡上依次执行，逐份和求和都做了精确校验。最大值仅描述本地耗时，不含并发调度、跨卡传输与归约，不能换算为多卡端到端加速。
    ""","INDEX.md DISTRIBUTION.md rank_max_summary rank_local_patterns rank_local_summary rank_local_checks index_effect",kind="dense")


IT="iteration_summary"


def it(length,series,comparison="new",model="grid",phase="lookup"):
    return one(IT,length=length,series=series,comparison=comparison,model=model,phase=phase)


def iterator(b):
    prior=FG+"7f7724962bfc64a5b5c089eec2d6be6fec83b317/src/flag_gems/ops/index_select.py#L36-L42"
    python="https://docs.python.org/3.12/reference/expressions.html#generator-expressions"
    torch="https://github.com/pytorch/pytorch/blob/v2.8.0/torch/_tensor.py#L1176-L1196"
    values=[]
    for n in (1,128,512,1024,2048,4096,8192):
        wall=it(n,"wall")
        assert int(wall["unbind"])==n
        allm=[it(n,t) for t in ("wall","queued","graph")]
        assert all(yes(q,"valid") and yes(q,"stable") for q in allm)
        values.append((n,fmt(wall["guard_us"],1),*[fmt(wall[k],1) for k in ("old_us","new_us")],
                       *[fmt(q["ratio"],3) for q in allm]))
    interventions=[]
    for mode,name in (("wall","同步墙钟"),("queued","排队事件"),("graph","图重放")):
        interventions.append((name,*[fmt(it(8192,mode,k)["delta"],1,signed=True) for k in
                               ("remove","recover","no_assert","with_assert")]))
    b.add("mechanism","iterator","一个没有检查元素的断言，花掉了多少时间？",f"""
    {link("FG",1046)} 的[旧包装函数]({prior})把生成器表达式交给断言。[Python]({python}) 立即求值最外层可迭代对象，[PyTorch 2.8]({torch}) 在建立迭代器时调用 unbind。实测建立迭代器一次、读取下一个元素零次，拆出的张量数等于索引数。生成器对象本身的真值没有检验其中的元素。

    [合并版]({MERGE}ops/index_select.py)移除这条语句并更改设备掩码。对同一张 8192 × 1024 的 FP16 表，只用有效的不重复索引，按前缀改变长度。每轮均有 31 个交错块。单计断言和同步墙钟的单位为 μs。后三列为新旧耗时比。

    {tab("索引数|单计断言|旧墙钟|新墙钟|墙钟 r|排队事件 r|图重放 r",values,"rrrrrrr")}

    **区间选在哪？** 同步墙钟含主机准备。排队事件前在设备上加入延时和缓存准备，主机此时可继续工作。耗时足够长的主机准备会让事件区间也包含设备等待。图重放省去每次进入 Python。这三种观测不能直接相减来估计 CPU 时间。

    ### 8192 个索引，交叉替换的耗时差

    {tab("区间|旧端去断言|新端加断言|无断言换掩码|有断言换掩码",interventions)}

    前两列固定设备实现，后两列固定主机实现，均为 μs。移除和恢复语句分别节省和增加约 4.83 ms。图重放时新端反而慢约 7.7%，低于主回归门槛。只对有效输入归因，未检验非法索引的行为。
    ""","ITERATION.md iteration_design.py iteration.py iteration_summary iteration_runs",kind="dense")


def iterator_model(b):
    full=[]
    crossed=[]
    for model,name in MODEL.items():
        for n in (128,2048):
            def collect(m="new",s="wall",phase="full"):
                x=it(n,s,m,model,phase)
                assert yes(x,"valid") and yes(x,"stable")
                return x
            a=collect()
            g=collect(s="graph")
            l=collect(phase="lookup")
            assert g["shift"]=="inside" and a["shift"]==("inside" if n==128 else "faster")
            full.append((name,n,pct(l["ratio"]),fmt(float(a["old_us"])/1000),pct(a["ratio"]),
                        pct(a["lower"],unit=False)+" 至 "+pct(a["upper"]),pct(g["ratio"])))
            crossed.append((name,n,*[fmt(collect(q)["delta"],1,signed=True) for q in
                            ("new","remove","recover","no_assert")]))
    b.add("models","iter-full","相同请求，普通前向与图重放给出不同答案",f"""
    在 {link("FG",1046)} 的前向对照中，保持原模型、输入、词表和最后位置 logits 不变，逐条匹配前述索引实验中的真实文本。现在直接调用模型，以同步墙钟重测单次选行与完整前向。查表、普通模型前向分别用 31、11 个随机配对块。每轮 6 个请求，各轮用不同请求。

    {tab("模型|token|查表|整模旧 ms|整模变化|区间外沿|整模图重放",full)}

    两个模型分别是 Qwen2.5‑0.5B 和 TinyLlama。区间对应普通前向，采用请求聚类重采样。要求确认两轮各自相对于两份旧端耗时的四个区间都超过 ±1% 才报告方向。图重放列来自同一组输入早先的图实验。

    ### 保持输入不变，重新放入主机语句

    {tab("模型|token|完整改动|旧端去断言|新端加断言|去掉断言后换掩码",crossed)}

    表中是同步墙钟下的整模配对差，单位 μs。长请求中，只移除旧端的这条语句就能复现约 1.15 ms 的绝对节约。给新端加回它，两个模型都重新增加约 1.14 ms。保持无断言，仅更换设备掩码，差异远小于上述变化。

    **怎样理解“局部收益被稀释”？** 在长请求的普通前向下，单次查表节省约 1.29 ms，整模仍节省约 1.15 ms。百分比缩小，绝对收益大多还在。图重放时连本次调用的主机步骤都不再重复，未观察到同等收益。两种观察的执行方式和计时区间同时改变，不能将整模差异全归于计时器。
    ""","ITERATION.md iteration_report.py iteration_cases iteration_runs iteration_summary lookup_summary",kind="dense")
