"""User-directed vLLM prefill follow-up, including the host model."""
from book import TABLES,fmt,link,one,pct,rows,tab,yes

MODELS={"q25_3":"Qwen2.5-3B","q3":"Qwen3-0.6B","smol17":"SmolLM2-1.7B"}
TITLES={"q25_3":"16 / 2 / 128","q3":"16 / 8 / 128","smol17":"32 / 32 / 64","extra":"32 / 8 / 128"}
SUMMARY="long_summary"
ISSUE="https://github.com/vllm-project/vllm/issues/18152"
URL="https://github.com/vllm-project/vllm"
CORPUS="https://huggingface.co/datasets/THUDM/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672"


def grid(shape,q,a="old",z="new",n=8192):
    return one(SUMMARY,model="grid",shape=shape,length=n,chunk=q,base=a,arm=z)


def full(t,a="old",z="new"):
    return one(SUMMARY,model=t,base=a,arm=z)


def valid(u):
    return yes(u,"stable") and yes(u,"valid")


def ratio(u,d=3):
    return fmt(u["ratio"],d) if valid(u) else "排除"


def band(u,d=3):
    return " – ".join(fmt(u[k],d) for k in ("lower","upper")) if valid(u) else "排除"


def ms(t,key,d=2):
    return fmt(float(t[key])/1000,d)


def mechanism(b):
    if not (TABLES/"long_summary.csv").exists():
        return
    checks=rows("long_checks",model="grid")
    z=rows(SUMMARY,model="grid")
    m=rows(SUMMARY,model="grid",base="old",arm="new")
    assert len(m)==64 and len(checks)==1536 and len(z)==640
    ab=[]
    for key,label in TITLES.items():
        for n in (8000,8192):
            t=grid(key,n,n=n)
            ab.append((label,f"{n:,}",ms(t,"old_us"),ms(t,"new_us"),ratio(t),band(t),
                       ratio(grid(key,n,"old","skip",n))))
    table=[]
    for q in (1,2,128,4096,8192):
        table.append((f"{q:,}",*(ratio(grid(k,q)) for k in TITLES)))
    b.add("mechanism","prompt-user","同样是 8K 提示，头的配置会改变结论",f"""
    {link("vLLM",16828)} 合入八天后，[用户报告 #18152]({ISSUE}) 称在 40 GB A100 上，8K 预填充明显变慢。原帖未说明模型、分块和头配置。我们分别取 8,000 和 8,192 个词元。在空历史上一次完成预填充，计入缓存写入和注意力。下表单位为毫秒。最后一列只在合入版增加因果边界，仍与同一旧版比较。

    {tab("Q 头 / KV 头 / 宽|长度|旧|合入|合 / 旧|复测区间|限 / 旧",ab)}

    再保持总长 8,192，逐行增加本次处理的词元数，同时缩短已有历史。每格列合入与旧版的耗时比，越大越慢。这里可以同时看到单词元解码到两词元追加、追加到完整预填充的变化。

    {tab("本次词元|"+"|".join(TITLES.values()),table)}

    总共 64 个工作负载。{sum(yes(x,"harm") for x in m)} 个确认慢至 1.20 倍以上，{sum(yes(x,"gain") for x in m)} 个确认加速超过 1.10 倍。{sum(yes(x,"valid") for x in checks):,} / {len(checks):,} 项对照 FP32 的数值检查通过。每项每轮只取一个随机输入。此为据原帖设计的重现范围，原帖未提供足以复现其请求的信息。
    ""","LONG.md long_history.csv long_summary long_checks long_recovery",kind="dense")
    bounds(b)
    snapshots(b)


def bounds(b):
    table=[]
    for q in (1,2,128,4096,8192):
        c=grid("q3",q)
        g=[grid(k,q,"new","skip") for k in TITLES]
        assert len({float(t["fraction"]) for t in g})==1
        table.append((f"{q:,}",fmt(100*float(c["fraction"]),2)+"%",*(ratio(t) for t in g)))
    rows_out=[]
    for key,label in TITLES.items():
        t=grid(key,8192)
        a=grid(key,8192,"new","skip")
        z=grid(key,8192,"old","skip")
        q=one("long_recovery",model="grid",shape=key,length=8192,chunk=8192)
        rows_out.append((label,ms(t,"delta"),ms(a,"delta"),ms(z,"delta"),
                         *[fmt(q["recovered"+k],2) if q.get("recovered"+k) else "—" for k in ("1","2")]))
    resolved=rows(SUMMARY,model="grid",base="new",arm="skip")
    old=rows(SUMMARY,model="grid",base="old",arm="new")
    remain=rows(SUMMARY,model="grid",base="old",arm="skip")
    lost=lambda z:{tuple(t[k] for k in ("shape","length","chunk")) for t in z if yes(t,"harm")}
    b.add("mechanism","prompt-causal","删去必被掩掉的工作能挽回多少时间",f"""
    vLLM #16828 的二维内核会访问整段 KV。对每个查询块，超过最末可见词元的键都会被因果掩码屏蔽。保持布局、块宽、分派和缓存写入不变，只缩短内层循环。总长为 8,192。第二列按循环边界计算保留的分块比例。后四列是修改后与合入版的配对耗时比。

    {tab("本次|保留|"+"|".join(TITLES.values()),table)}

    单词元时不减少分块，完整预填充时去除接近一半。以下列出完整预填充的时间差，单位毫秒，正为变慢。挽回量为节约的时间除以合入增加的时间。两次独立复测分别给出，分母为正才计算。

    {tab("Q 头 / KV 头 / 宽|合入 − 旧|限制 − 合入|限制 − 旧|挽回 1|挽回 2",rows_out)}

    **挽回量可超过 1。** 旧版接近合入时，略过大段无效工作可能让合入版反超。32 / 32 / 64 同样节约了可观时间，但与更快的旧版还有很大距离。把单词元、追加和完整预填充合在一起，{sum(yes(t,"gain") for t in resolved)} / {len(resolved)} 项确认受益于缩短循环。在原来 {len(lost(old))} 项确认回归中，{len(lost(old)&lost(remain))} 项仍触发同一判据。分块数来自源码推算。
    ""","LONG.md long_design.py long_prompt.py long_recovery long_summary",kind="dense")


def snapshots(b):
    changes=(("old","new"),("before_split","split"),("split","causal"))
    series=[]
    for base,arm in changes:
        g=rows(SUMMARY,model="grid",base=base,arm=arm)
        for tag,f in (("1",lambda t:t["chunk"]=="1"),("中间",lambda t:t["chunk"] not in ("1",t["length"])),
                      ("完整",lambda t:t["chunk"]==t["length"])):
            a=[t for t in g if f(t)]
            r=[float(t["ratio"]) for t in a if valid(t)]
            series.append((link("vLLM",{"new":16828,"split":19152,"causal":20308}[arm]),tag,len(a),len(r),
                           sum(yes(t,"gain") for t in a),sum(yes(t,"harm") for t in a),
                           fmt(min(r),3),fmt(max(r),3)))
    snapshots=[]
    for key,label in TITLES.items():
        snapshots.append((label,*(ratio(grid(key,8192,"old",a)) for a in
                                   ("new","tag090","before_split","split","causal"))))
    b.add("mechanism","prompt-fixes","两次后续修改分别覆盖解码和预填充",f"""
    按提交沿革追踪该文件。第一张表中每项改动只和自己的直接父版比较。后两组把各自历史文件接到同一个 V1 调用路径上，固定编译环境。中间组含追加 2 个、128 个和一半长度的请求。判快慢分别要求加速超过 1.10 倍、耗时超过 1.20 倍。

    {tab("改动|本次|项数|有效|快|慢|最小比|最大比",series)}

    单词元时，#19152 后出现分段注意力及归约。其他查询仍在二维路径。#20308 改动的是二维循环。实际核名逐项记录。下面另将完整 8,192 词元的四个文件快照都与 #16828 的旧版比较。

    {tab("Q 头 / KV 头 / 宽|合入|0.9.0|0.9.1|0.9.2|0.10.0",snapshots)}

    v0.9.1 和 v0.9.2 分别与 #19152 两端的文件一致。v0.10.0 与 #20308 合入后的差别仅涉及导入。#16828 合入到 v0.9.0 之间还有别的编辑。各列测一个算子文件，不代表软件包整体，也没有证据表明后两次改动由该用户报告直接促成。
    ""","LONG.md long_history.csv long_tags.csv long_dispatch long_summary",kind="dense")


def models(b):
    if not (TABLES/"long_summary.csv").exists():
        return
    highlight(b)
    checks=[x for x in rows("long_checks") if x["model"]!="grid"]
    assert len(checks)==3*18*8
    g=[]
    rates=[]
    for key,name in MODELS.items():
        z=full(key)
        c=full(key,"old","skip")
        g.append((name,ms(z,"old_us"),ms(z,"new_us"),ratio(z),band(z),ms(c,"new_us"),ratio(c)))
        for arm,snapshot in (("tag090","0.9.0"),("before_split","0.9.1"),("split","0.9.2"),("causal","0.10.0")):
            t=full(key,"old",arm)
            prior="split" if arm=="causal" else "before_split" if arm=="split" else ""
            u=full(key,prior,arm) if prior else None
            rates.append((name,snapshot,ms(t,"new_us"),ratio(t),ratio(u) if u else "—",
                          band(u) if u else "—"))
    b.add("models","prompt-forward","8K 预填充的变化能传到整次前向吗",f"""
    在 [LongBench QMSum]({CORPUS}) 中，按记录编号选择三个模型均有至少 8,192 个词元的 18 个不同上下文。使用各自分词器，同一文本截取不同前缀。每轮 6 篇互不重叠。显式调用历史 Triton 路径，同时替换所有层。一次完整前向包含缓存写入、生成第一个词元的分数及取最大值，单位毫秒。排除分词、调度及网络传输。

    {tab("模型|旧|合入|合 / 旧|复测区间|限制|限 / 旧",g)}

    {tab("模型|算子快照|整模 ms|比旧|比父版|比父版区间",rates)}

    **比旧**的分母固定在 #16828 之前。**比父版**只针对 #19152 和 #20308。每篇文本在 CUDA 图内配对计时 7 轮。区间在各复测进程内按请求重抽样，再取包络。{sum(yes(t,"valid") for t in checks)} / {len(checks)} 次数值对照通过，{sum(yes(t,"top") for t in checks)} 次选择与模型原生参考相同的首个词元。运行环境不覆盖默认后端选择或服务延迟。
    ""","LONG.md long_docs.csv long_tags.csv long_summary long_runs long_checks",kind="dense")
    if (TABLES/"long_transfer.csv").exists():
        transfer(b)


def transfer(b):
    edits=[]
    for key,name in MODELS.items():
        for base,arm,tag in [("old","new","#16828"),("new","skip","只限循环"),("before_split","split","#19152"),
                             ("split","causal","#20308")]:
            t=one("long_transfer",model=key,base=base,arm=arm)
            if not yes(t,"ok"):
                edits.append((name,tag,t["calls"],"—","—","—","—","排除"))
                continue
            edits.append((name,tag,t["calls"],fmt(float(t["share"])*100,1)+"%",
                          *(pct(t[k]) for k in ("naive","scaled","actual")),fmt(t["scaled_error_pp"],2)))
    rows0=rows("long_transfer")
    good=[t for t in rows0 if yes(t,"ok") and t["role"]=="edit"]
    within=sum(float(t["scaled_error_pp"])<=1 for t in good)
    smaller=sum(float(t["scaled_error_pp"])<float(t["naive_error_pp"]) for t in good)
    evidence=sum(yes(t,"scaled_inside") for t in good)
    b.add("models","prompt-transfer","把算子时间差乘以层数，能预测整模吗",f"""
    这三个提示前向在每一层都调用相同形状的注意力。拿第一轮独立算子的中位**时间差**乘以层数，再除以当轮完整前向的基线耗时，得到预测百分比。另一种估计直接套用单点的耗时比。表内实测来自其余两轮共 12 篇文本，按轮取中位比并求均值。误差单位为百分点。

    {tab("模型|改动|层数|估算占比|单点|按层|实测|按层误差",edits)}

    占比用第一轮的单次调用基准时间乘以层数，除以该次改动对应的整模基线。单点测随机输入，计时前清缓存。模型用真实提示连续执行。两边的输入值、缓存和地址可不同。估算占比不代表实测的内核时间分解。重复基线与其他历史快照见随附数据。

    三个真实改动与三个模型的交叉中，{len(good)} 项通过校验。按层估计有 {within} 项误差不超过 1 个百分点，{smaller} 项误差小于单点直接外推，{evidence} 项落进整模复测区间。只限循环是对 #16828 的受控修改。看到局部结果和首个模型后才提出此分析。三个模型共享文档，不能据此估计跨项目准确率。
    ""","LONG_TRANSFER.md long_transfer long_transfer_requests long_raw long_summary",kind="dense")


def host_contrast(g):
    from math import log2
    from figures import Canvas, pos, INK, GREY, RUST, TEAL, LINE
    c=Canvas("prompt-layers","同样的 8,192 个词元，单次注意力与全层替换的耗时比",343)
    x=pos(.5,32,221,727,log2)
    c.rect(221,43,x(1)-221,265,"#edf7f4")
    c.text(8,25,"模型与替换范围",16,INK,700)
    for val in (.5,1,2,4,8,16,32):
        c.mid(x(val),25,str(val)+"×",15,INK,700 if val==1 else 400)
        c.line(x(val),43,x(val),308,INK if val==1 else LINE,1.6 if val==1 else .9)
    for i,(name,local,whole) in enumerate(g):
        y=64+89*i
        c.text(8,y+20,name,15,INK,700)
        for offset,kind,t in ((0,"单次",local),(35,"整模",whole)):
            a=y+offset
            v=float(t["ratio"])
            assert valid(t) and .5<=v<=32
            col=TEAL if not offset else RUST
            c.end(200,a+5,kind,15,col,700)
            c.line(x(1),a,x(v),a,col,6)
            c.rect(x(v)-3.5,a-5,7,10,col)
            c.text(x(v)+10,a+5,ratio(t),15,col,700)
        c.line(8,y+62,762,y+62,LINE,.9)
    c.mid(474,332,"新 / 旧耗时比，横轴为对数刻度",14,GREY)
    return c.finish()


def highlight(b):
    if not (TABLES/"long_transfer.csv").is_file():
        return
    from book import figure
    g=[]
    table=[]
    for key,name in MODELS.items():
        local=grid(key,8192)
        whole=full(key)
        fix=full(key,"old","skip")
        g.append((name,local,whole))
        est=one("long_transfer",model=key,base="old",arm="new")
        table.append((name,est["calls"],fmt(float(est["share"])*100,1),ms(whole,"old_us"),
                      ms(whole,"new_us"),ratio(fix),ratio(full(key,"old","causal"))))
    b.add("models","prompt-layers","同一项改动，整模多花 3% 还是变成 8.63 倍？",f"""
    [vLLM 用户报告]({ISSUE})给出一个值得复测的情景。在 40 GB A100 上预填充长提示，合入 {link("vLLM",16828)} 后反而变慢。这里清空历史，用 18 篇 [QMSum]({CORPUS}) 会议文本，每个模型各取前 8,192 个词元。显式调用相同的历史 Triton 路径，替换全部层，测一次生成首个词元的前向。

    {figure(host_contrast(g),"单次使用与真实模型相同的头配置和长度，随机输入。整模用真实权重和文本。两轮确认，各六篇不同文本。")}

    {tab("模型|层|占比 %|旧 ms|新 ms|限 / 旧|后 / 旧",table)}

    Qwen3 和 SmolLM2 合入后都要约 2.5 秒，但旧版单次注意力分别约 85 和 4.8 ms。表中占比用首轮单次旧版时间乘以层数，除以旧版整模时间。

    **只限制循环。** 保留合入版分块和布局，跳过因果关系保证用不到的键。限 / 旧是这项干预后的整模比值。两种 Qwen 由慢转快，SmolLM2 仍慢。后 / 旧是后续 {link("vLLM",20308)} 的算子快照对最初旧版。所有比较固定编译环境，未测服务调度或默认后端。

    这是已有 PR 的追踪实验。即使长度相同，仍需对照每个模型自己的旧版。
    ""","LONG.md LONG_TRANSFER.md long_summary long_checks long_transfer long_docs.csv",kind="dense")
