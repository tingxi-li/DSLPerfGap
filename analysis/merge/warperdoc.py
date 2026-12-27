"""The same logits and the same consumer from TopK to a full decoder step."""
from collections import Counter
from statistics import median
from book import TABLES,fmt,one,rows,tab,yes

NAMES={"tiny":"TinyLlama 1.1B","qwen":"Qwen2.5 0.5B","pythia":"Pythia 410M",
       "smol17":"SmolLM2 1.7B","q25_3":"Qwen2.5 3B"}
CONTEXT={"prefill":"预填","decode":"解码","two":"双请求"}
PRS=(40941,45312,78409)
SCOPE={"op":"TopK","filter":"过滤器","model":"完整模型"}
STATES={"loss":"慢","gain":"快","bounded":"界内","unresolved":"待定","unstable":"漂移"}
FIELDS=("loss","gain","bounded","unresolved","unstable")


def total(p,arm="new",base="old",subset="all"):
    return one("warper_totals",pr=p,arm=arm,base=base,subset=subset)


def point(x):
    return fmt(x,2,signed=True)


def count(seq,field):
    return sum(int(t[field]) for t in seq)


def section(b):
    if not (TABLES/"warper_totals.csv").exists():
        return
    checks=rows("warper_checks")
    assert len(checks)==360
    failed={(v["model"],v["context"],v["k"]) for v in checks if not yes(v,"valid")}
    paired=rows("warper_effects",arm="new",base="old")
    assert len(paired)==348-sum(2+(k!="1") for _,_,k in failed)
    table=[]
    for p in PRS:
        t=total(p)
        for s,scope in SCOPE.items():
            base=s+"_label_"
            table.append((f"#{p}",scope,t["n"],*[t[base+f] if f!="bounded" or s=="model" else "—"
                          for f in FIELDS],point(t[s+"_median"])))
    b.add("models","warper","替换下一词过滤器，影响能传到解码器吗？",f"""
    在真实权重的五个模型里，替换 Transformers 4.55.4 的 TopKLogitsWarper 中唯一的 TopK。三项历史修改来自 Paddle。基准是各自的父版，另测原生 PyTorch。固定同一批分数，依次测算子、过滤器和截至过滤输出的完整前向。

    {tab("改动|范围|可比|慢|快|界内|待定|漂移|中位 %",table)}

    120 个设置有 {len(failed)} 个未通过全部检查。#78409 不含 k=1。局部慢需增时超过 20%，快需加速超过 1.10 倍。完整模型用 ±1% 作为门槛，四个区间全部落在其内才算界内。中位列为各设置耗时变化百分比的中位数。

    每进程 9 组文档，每组随机交错 15 个块，先在组内取配对比值中位数。两个确认进程分别取跨组第 2、8 个有序值，对历史父版和重复父版都作比较。三个 PR 共享代码历史，设置也共享文档。
    ""","WARPER.md warper_checks warper_totals warper_effects warper_documents.csv",kind="dense")

    q=[]
    for model,name in NAMES.items():
        for key,ctx in CONTEXT.items():
            records=rows("warper_effects",model=model,context=key,arm="new",base="old",pr=40941)
            if not records:
                continue
            fields=[]
            for s in SCOPE:
                v=[float(t[s+"_pct"]) for t in records]
                fields.extend((sum(t[s+"_label"]=="loss" for t in records),point(median(v))))
            q.append((name,ctx,len(records),*fields))
    b.add("models","warper-path","同一项 #40941，从预填转到逐词解码",f"""
    {tab("模型|路径|点数|算慢|算 %|滤慢|滤 %|模慢|模 %",q)}

    每行改变 k，取 1、2、8、16、20、32、50、64、128、256。算、滤、模分别指 TopK、过滤器、完整前向。“慢”统计确认回归的设置，百分比取各设置中位数。

    预填使用 512 个词元，只在最后位置过滤。解码将前 511 个词元写入真实缓存，计一次末词前向。另在两个模型同时解码两条请求。每个设置用 27 组 LongBench 文档，分三进程。输入传输、构建解码前缀、抽样及服务排队均不在内。
    ""","warper_assets.csv warper_effects warper_checks warper_documents.csv",kind="dense")

    transition=[]
    for p in PRS:
        t=total(p)
        for s in ("op","filter"):
            for code in ("loss","gain"):
                line=[int(t[f"{s}_{code}_model_{w}"]) for w in FIELDS]
                assert sum(line)==int(t[f"{s}_label_{code}"])
                transition.append((p,SCOPE[s]+STATES[code],sum(line),*line))
    b.add("models","warper-conditional","局部变慢的那些输入，整图是快是慢？",f"""
    每一行只取指定局部测法得到同一方向的设置，右侧统计它们各自的完整前向结论。同一输入可以同时在算子和过滤器两行。两者不能相加。

    {tab("改动|局部条件|点数|整图慢|快|界内|待定|漂移",transition)}

    局部用真实 FP32 分数，图重放前写满 256 MiB。FP16 模型用连续预热的整图。分数逐项相同，调用上下文仍有差异。局部时间占比来自分开计时的比值，不保证可加。方向未决的设置保留。
    ""","warper_effects warper_totals warper_decisions",kind="dense")

    choices=[]
    for arm,base,title in (("new","old","排序对父版"),("set","old","集合对父版"),("set","new","集合对排序")):
        t=total(40941,arm,base)
        for s,scope in SCOPE.items():
            choices.append((title,scope,t["n"],t[s+"_label_loss"],t[s+"_label_gain"],
                            t[s+"_all_label_loss"],t[s+"_all_label_gain"],point(t[s+"_median"])))
    ties=rows("warper_ties",arm="40941_set",valid=1)
    b.add("models","warper-set","过滤器只取第 k 名的分数，需要完整排序吗？",f"""
    Paddle #40941 的一项额外干预请求无序集合，取集合最小分数为阈值。k=1 时直接取值。算子列只计选择，过滤器和整图计入求最小值的成本。所有版本都屏蔽严格低于阈值的词元。一般要求返回有序索引的调用无法这样替换。

    {tab("比较|范围|点数|慢|快|严慢|严快|中位 %",choices)}

    严列要求两次复测中所有 18 组文档在相应对照下都越过门槛。集合对排序直接比较合入版的两种实现，只有一份分母。

    在处理的 {count(ties,"rows"):,} 行分数中，{count(ties,"tied_rows"):,} 行在门槛处分数并列，{count(ties,"more_rows"):,} 行保留超过 k 个词元。集合实现有 {count(ties,"different_set"):,} 个文档组与原生 TopK 的索引集合不同。只统计全部通过的设置，最终过滤分数逐位相同。
    ""","WARPER.md warper_sources.csv warper_totals warper_ties warper_documents",kind="dense")

    envelope=[]
    for p in PRS:
        t=total(p)
        for margin in (1,2,5):
            envelope.append((p,f"±{margin}%",t["n"],*[t[f"margin{margin}_{v}"] for v in FIELDS]))
    share=[]
    for p in PRS:
        t=total(p)
        share.append((p,*[fmt(float(t[s+"_share"])*100,3) for s in ("op","filter")],
                      *[fmt(t[s+"_mae"],3) for s in ("op","filter")]))
    b.add("models","warper-threshold","改变整图告警门槛，结论稳定吗？",f"""
    {tab("改动|门槛|点数|慢|快|界内|待定|漂移",envelope)}

    {tab("改动|算子占比 %|过滤占比 %|算子误差|过滤误差",share)}

    第二表为各设置中位数。分别用孤立时间差除以同一设置的父版整图时间，估算整图变化。误差是与实际整图增幅相差的百分点绝对值。这里用到了确认进程的计时，只检验相加近似，不能作为事前预测精度。
    ""","warper_events warper_effects warper_totals warper_runs",kind="dense")

    fixed_scores(b)
    family_check(b)


def fixed_scores(b):
    from figures import Canvas,INK,BLUE,GREY,TEAL,LINE,RUST,PALE,RBG
    from book import figure
    ks=(1,2,8,16,20,32,50,64,128,256)
    stable={}
    doc=rows("warper_documents")
    seen=Counter()
    for t in doc:
        group=tuple(t[j] for j in ("model","context","run","doc"))
        x=tuple(t[j] for j in ("ids","cache","logits"))
        assert yes(t,"valid") and stable.setdefault(group,x)==x
        seen[group]+=1
    assert len(stable)==324 and set(seen.values())=={10}
    c=Canvas("warper-k","Paddle #40941 对五个语言模型完整前向时间的影响，按 k 和调用方式分组",461)
    c.text(2,18,"整模时间变化（%）",15,INK,700)
    c.text(204,18,"▲ 变慢",15,RUST,700)
    c.text(309,18,"▼ 变快",15,TEAL,700)
    c.text(412,18,"界内",15,BLUE,700)
    c.text(487,18,"灰字为未定，× 为父版漂移",14,GREY)
    c.text(2,49,"模型",14,GREY)
    c.text(129,49,"路径",14,GREY)
    for j,k in enumerate(ks):
        c.mid(202+59*j,49,"k="+str(k),14,INK,700)
    i=0
    short={"tiny":"TinyLlama","pythia":"Pythia","smol17":"SmolLM2","qwen":"Qwen 0.5B","q25_3":"Qwen 3B"}
    palette={"loss":(RBG,RUST,"▲"),"gain":("#def2eb",TEAL,"▼"),"bounded":(PALE,BLUE,""),
             "unstable":("#f4f4f4",GREY,"×"),"unresolved":("#f4f4f4",GREY,"")}
    for net in short:
        for path,title in CONTEXT.items():
            data=rows("warper_effects",model=net,context=path,pr=40941,arm="new",base="old")
            if not data:
                assert path=="two"
                continue
            series={int(t["k"]):t for t in data}
            assert len(data)==10
            y=58+33*i
            if path=="prefill":
                c.text(2,y+20,short[net],15,INK,600)
                c.line(0,y-2,765,y-2,LINE)
            c.end(165,y+20,title,14,INK)
            for j,k in enumerate(ks):
                t=series[k]
                verdict=t["model_all_label"]
                bg,fg,icon=palette[verdict]
                x=202+59*j
                value=float(t["model_pct"])
                txt=f"{abs(value):.1f}" if icon in ("▲","▼") else f"{value:.1f}" if abs(value)>=.05 else "0.0"
                c.rect(x-28,y,56,30,bg)
                c.mid(x,y+20,icon+txt,14,fg,700 if icon else 400)
            i+=1
    assert i==12
    b.add("models","warper-k","只改变 k，同一模型的前向性能就会反转",f"""
    固定 Paddle #40941，在 12 条模型与请求路径上遍历 k。每条路径的 27 个文档组中，逐组核对所有 k 的输入、缓存和过滤前分数摘要。过滤后分数可以随 k 改变。在同一 k 内，比较双方输出逐位相同。

    {figure(c.finish(),"每格为合并版相对父版的整模时间变化。严格判定要求所有 18 个复测文档组与两份父版都越过同一条 ±1% 界线。上下三角分别表示增加和减少。")}

    单请求解码中，TinyLlama 在 k=1 慢 3.04%，在 k=256 快 7.45%。Pythia 的预填和解码、SmolLM2 的解码也有相反方向。Qwen2.5 0.5B 单请求解码的十项在常规判定下均变慢，严格要求下九项变慢。

    两条双请求路径的 20 项全部在界内。此时不再走合并版的单行 RadixTopK 分支。批量、整模计算和输入一同改变，不能把变化全部归于分支。这里还未包含随机采样或服务延迟。
    ""","warper_effects warper_documents warper_nodes.py WARPER_FAMILY.md",kind="dense")


def family_check(b):
    data=rows("warper_effects")
    originals=[t for t in data if t["arm"]=="new"]
    direct=sum(t["base"]=="new" for t in data)
    n=len(data)
    assert (len(originals),n,direct)==(348,588,120)
    tests=(2*n-direct)*3*2
    assert tests==6336 and tests*2/2**18<.05
    table=[]
    for p in PRS:
        for c,name in CONTEXT.items():
            v=[t for t in originals if int(t["pr"])==p and t["context"]==c]
            groups={k:{t["model_all_label"] for t in v if t["model"]==k} for k in {t["model"] for t in v}}
            counts=Counter(t["model_all_label"] for t in v)
            table.append((p,name,len(v),*(counts[f] for f in FIELDS),len(groups),
                          sum({"loss","gain"}<=labels for labels in groups.values())))
    b.add("models","warper-family","三个改动中，哪些在同一个模型和路径上反转？",f"""
    按模型、路径与改动分组，看不同 k 能否同时找到变慢和变快。严格判定要求两个进程的全部 18 组与两份历史父版均支持该结论。反转以组计，其他结果以设置计。#45312 未过主开发门槛。

    {tab("PR|路径|设置|慢|快|界内|未定|漂移|组|反转组",table)}

    **更正比较数。** 原方案按至多四种方案各 120 个设置计算。实际有 348 个历史对比和 120 个集合对父版的对比。原上限没有计入集合与有序合并版直接比较的 120 项。后者只用一个参照，全部计入后共 588 项。

    468 项各两份参照，120 项各一份，覆盖三个计时范围和两侧，共 6,336 个比值端点。若 18 组独立且有共同中位数，全部使用极值时联合误判概率上界为 6,336 / 2¹⁸。把绝对时间差一同计入，上界约为 0.04834，仍低于 0.05。

    不要求不同 k 之间独立。组内时间依赖、语料分层及进程漂移会影响上述假设。这只是一项敏感性检查，不能套用于原来的第 2 和第 8 顺位。门槛和计时均未变更。
    ""","WARPER.md WARPER_FAMILY.md warper_decisions warper_effects",kind="dense")
