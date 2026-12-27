"""Fixed-address TopK order intervention and the observed counterexamples."""
from math import log2
from book import TABLES,figure,fmt,one,pct,rows,tab,yes
from figures import Canvas,BLUE,INK,GREY,LINE,RBG,RUST,TEAL,pos

NAMES={"rise":"升序","fall":"降序","mix":"乱序","half":"先升后降"}
PHASES={"cold":"单次","repeat":"重复"}
LABELS={"gain":"快","loss":"慢","other":"未定","unstable":"漂移"}


def point(k,phase="cold",m=1,n=32768):
    return dict(pr=40941,k=k,phase=phase,m=m,n=n)


def section(b):
    if not (TABLES/"tail_order_totals.csv").is_file():
        return
    alltests=rows("tail_order_effects")
    assert len(alltests)==1144 and sum(yes(t,"primary") for t in alltests)==2
    focus(b)
    overview(b)
    reversal(b)
    controls(b)
    grid(b)
    if (TABLES/"pd_rank_cases.csv").is_file():
        compare_rank(b)
        rank_sweep(b)
    if (TABLES/"topk_switch_paths.csv").is_file():
        switch_example(b)
        switch_replay(b)
        switch_work(b)


def focus(b):
    data=[]
    paired=[]
    for key,label in PHASES.items():
        for code,name in NAMES.items():
            x=one("tail_order_variants",**point(32,key),order=code)
            ins=x["insert1"] if x["insert1"]==x["insert2"] else x["insert1"]+" / "+x["insert2"]
            data.append((label,name,ins,fmt(x["old_us"]),fmt(x["new_us"]),pct(x["ratio"],1),
                         LABELS[x["label"]],LABELS[x["strict"]]))
        q=one("tail_order_order",**point(32,key),baseline="fall")
        paired.append((label,fmt(q["old_ratio"]),fmt(q["new_ratio"]),fmt(q["ratio"],3),
                       f'[{fmt(q["lo"],3)}, {fmt(q["hi"],3)}]',f'[{fmt(q["lower"],3)}, {fmt(q["upper"],3)}]'))
    b.add("mechanism","tails-fixed","只重排永远选不上的元素，TopK 耗时如何变？",f"""
    预先指定 Paddle #40941，一行 32,768 个 FP32 分数，取最大的 32 项并排序。每个实现复用同一个图实例。输入地址、输出地址、直方图和正确答案的每一位都不变。最后 1,024 个分数保持原位，只调换之前各块的次序。父版和合并版耗时单位为 µs。

    {tab("模式|块次序|插入|父版|合并|变化|判定|严",data)}

    **两种次序下都变慢，幅度不同。** 单次重放时合并版约 280 µs。升序把父版从约 152 µs 拉长到 215 µs，所以相对增时较小。

    插入指从源码推算的父版每线程初次扫描中成功更新候选表的次数。每隔 256 个位置取一值，最多留 5 项。下表在同一计时块内先取升序与降序之比，再比较新旧耗时比的变化。

    {tab("模式|父升/降|新升/降|比值之比|区间|同时界",paired)}

    输入复制在计时之外。单次先写 256 MiB，重复则先执行同一图。升降仅指除末块外的块顺序，每组 256 个值仍随机打散。每轮使用新的组内次序。
    ""","TAIL_ORDER.md tail_order_variants tail_order_order tail_order_checks",kind="dense")


def overview(b):
    data=[]
    for p in (10009,21087,30403,40941,45312,78409):
        for key,label in PHASES.items():
            t=one("tail_order_totals",pr=p,subset="common",phase=key,m=1)
            data.append((p,label,t["cases"],t["valid"],t["loss"],t["gain"],t["flip"],
                         t["strict_flip"],t["mix_hit"],t["located"]))
    b.add("mechanism","tails-all","六项优化中，哪些会被落选元素的排列影响？",f"""
    覆盖扩样里的全部 TopK 改动。四种行宽，13 个 k，单行有序输出。#78409 排除 k 为 1。合并版始终对比自己的父版。OneFlow #10009 只返回索引，其余为 Paddle。每种模式共 308 个设置。

    {tab("PR|模式|设置|有效|慢|快|反转|严反转|乱序中|任一中",data)}

    **单次模式没有确认反转。重复模式有五个，均为 #45312。** 预先指定的 #40941 连同加密网格都没有确认反转。

    慢或快要求至少一个顺序在两次复测、两份父版下都慢逾 20% 或加速逾 1.10 倍。反转要求同一设置同时满足两者。严列对全部 572 个设置、两种模式、两次复测、两侧与 23 个对比校正。

    中指首轮报警且该顺序确认回归。乱序中只用一次随机块排列，任一中取四种的并集，测试量不同。不同 PR 可能共享历史代码。这里的设置未要求先通过开发输入。
    ""","tail_order_grid.csv tail_order_effects tail_order_totals tail_order_design.py",kind="dense")


def controls(b):
    data=[]
    for m in (1,2):
        for n in (8192,32768,131072,262144):
            t=one("tail_order_totals",pr=40941,m=m,phase="cold",subset=n)
            data.append((m,f"{n:,}",t["cases"],t["stable"],t["old_higher"],t["new_higher"],
                         t["lower"],t["rise_fall"],t["strict_rise_fall"]))
    more=[]
    for m in (1,2):
        for k in (1,8,32):
            a=one("tail_order_order",**point(k,m=m),baseline="fall")
            entry=one("tail_order_effects",**point(k,m=m))
            more.append((m,k,fmt(a["old_ratio"]),fmt(a["new_ratio"]),pct(entry["rise_ratio"],1),
                         pct(entry["fall_ratio"],1),LABELS[a["left"]]+" / "+LABELS[a["right"]]))
    b.add("mechanism","tails-control","父版和合并版对顺序同样敏感吗？",f"""
    仅看 #40941 的单次图重放。一行覆盖 k 从 1 到 64 及 128、256。两行按原菜单。父升、新升表示升序比降序确认慢逾 10%。比降表示升序的新旧耗时比低于降序的 1/1.10。反转只比较升、降两组。

    {tab("行|宽|数|稳|父升|新升|比降|反转|严",data)}

    {tab("行|k|父升/降|新升/降|升序改动|降序改动|升 / 降",more)}

    下表固定宽 32,768。新版单行走基数选择，双行不走该路径。改变行数也改变工作量，所以只在同一行数内比较两种排列。不能凭初次插入次数解释全部时间差。
    ""","tail_order_order tail_order_effects tail_order_totals tail_order_check.py",kind="dense")


def grid(b):
    q=rows("tail_order_effects",pr=40941,m=1,phase="cold")
    assert len(q)==264 and all(yes(t,"valid") for t in q)
    c=Canvas("tail-order-curve","Paddle #40941 的耗时比随 k 与落选元素的排列变化",389)
    c.text(4,16,"新旧耗时比   ·   对数轴",15,INK,700)
    for i,(name,color,symbol) in enumerate((("升序",BLUE,"circle"),("降序",RUST,"diamond"))):
        c.point(246+85*i,11,color,4.8,symbol)
        c.text(257+85*i,16,name,15,color,700)
    c.end(771,16,"浅橙区高于 1.20   ·   横轴为 k",15,GREY)
    results=[]
    for i,n in enumerate((8192,32768,131072,262144)):
        data=sorted((t for t in q if int(t["n"])==n and int(t["k"])<=64),key=lambda v:int(v["k"]))
        assert [int(t["k"]) for t in data]==list(range(1,65))
        left=40+(i%2)*390
        top=55+(i//2)*175
        x=pos(1,64,left,left+332)
        y=pos(.5,5,top+124,top,log2)
        c.text(left,top-9,f"{n:,} 列",15,INK,700)
        c.rect(left,top,332,y(1.2)-top,RBG)
        for a in (.5,1,2,4):
            c.line(left,y(a),left+332,y(a),GREY if a==1 else LINE,1 if a==1 else .7)
            c.end(left-7,y(a)+4.5,f"{a:g}",13.5,GREY)
        for j in (1,8,16,24,32,40,48,56,64):
            c.mid(x(j),top+141,str(j),13.5,GREY)
        for field,color,mark in (("fall",RUST,"diamond"),("rise",BLUE,"circle")):
            for k,t in enumerate(data,1):
                v=float(t[field+"_ratio"])
                assert .5<=v<=5
                c.point(x(k),y(v),color,2.9 if field=="fall" else 2.1,mark)
        states=[(t["rise_label"]=="loss",t["fall_label"]=="loss") for t in data]
        cells=[states.count(k) for k in ((True,True),(True,False),(False,True),(False,False))]
        results.append((f"{n:,}",*cells,sum(t["rf_label"]=="lower" for t in data),
                        sum(t["rf_strict"]=="lower" for t in data)))
    b.add("mechanism","tails-grid","落选元素的次序会影响哪些 k 的判断？",f"""
    Paddle #40941，单次图回放。每组覆盖单行前 64 个整数 k。每个点对应一个新旧耗时比。纵轴和 k 均相同。只在同一列数和同一 k 下比较同一对输入。

    {figure(c.finish(),"同一组分数的块升序和块降序，固定末块和所有选中值及索引。图中展示两轮复测点估计的均值，是否确认仍须查区间。")}

    {tab("列数|均慢|仅升慢|仅降慢|均未确认慢|比降|严",results)}

    前四列计数合计为 64。只在一种次序下确认回归时，另一种可以是加速或未定。比降另行检验两种次序下新旧耗时比的差距是否超过 1.10 倍。严列采用同时界。未列出的 k 为 128 和 256，前页统计包含两者。
    ""","tail_order_effects tail_order_order tail_order_variants",kind="dense")


def reversal(b):
    selected=rows("tail_order_effects",flip=1)
    assert len(selected)==5 and all((r["pr"],r["phase"],r["strict_flip"])==("45312","repeat","1")
                                    for r in selected)
    assert not yes(one("framework_changes",pr=45312,phase="graph",gate="dev"),"primary")
    data=[]
    contrasts=[]
    for t in selected:
        k,n=t["k"],int(t["n"])
        def pick(mode):
            return one("tail_order_effects",pr=45312,n=n,k=k,phase=mode,m=1)
        for phase,name in PHASES.items():
            a=pick(phase)
            data.append((f"{n:,}",k,name,*(pct(a[key+"_ratio"],1) for key in NAMES),
                         LABELS[a["rise_label"]]+" / "+LABELS[a["fall_label"]]))
        pair=one("tail_order_order",pr=45312,n=n,k=k,phase="repeat",baseline="fall",m=1)
        contrasts.append((f"{n:,}",k,fmt(pair["old_ratio"]),fmt(pair["new_ratio"]),
                          fmt(pair["ratio"]),f'[{fmt(pair["lower"])}, {fmt(pair["upper"])}]'))
    b.add("mechanism","tails-reversal","固定答案和执行路径，仍能看到快慢反转吗？",f"""
    所有确认反转的设置都来自 Paddle #45312。此改动在原开发输入上未达到 1.10 倍门槛，只作机制研究。列出五个设置和对应的单次对照。各格是新旧耗时的百分比变化，每个顺序使用同一对实现。

    {tab("列数|k|模式|升序|降序|乱序|先升后降|升 / 降",data)}

    {tab("重复时列数|k|父升/降|新升/降|比值之比|同时界",contrasts)}

    例如 131,072 列取前四项，重复时升序使父版耗时增加到降序的 2.66 倍，新版只增加到 1.32 倍。8,192 列取前 64 项时方向相反。这些例子从结果中选出，五组均通过同时校正。
    ""","tail_order_effects tail_order_order tail_order_variants framework_changes",kind="dense")

def compare_rank(b):
    out=[]
    sets={"held":"留出","vector":"向量扩展","matrix":"矩阵来源","vocab":"词表","all":"全部"}
    for key,title in PHASES.items():
        for name,tag in sets.items():
            a=one("pd_rank_totals",phase=key,comparison="vector",subset=name)
            q=one("pd_rank_totals",phase=key,comparison="original",subset=name)
            c=one("pd_rank_totals",phase=key,comparison="control",subset=name)
            assert a["invalid"]==a["unstable"]=="0" and c["strict_bounded"]==c["cases"]
            out.append((title,tag,a["cases"],*(a[j] for j in ("slower","faster","bounded","unresolved")),
                        q["strict_slower"],q["strict_faster"],c["strict_bounded"]))
    keys=("vector","original","control")
    total=[]
    for ph,name in PHASES.items():
        groups=[{t["index"]:t for t in rows("pd_rank_cases",phase=ph,comparison=a)} for a in keys]
        assert all(len(z)==69 for z in groups)
        assert all(t["strict"]==groups[1][i]["strict"] for i,t in groups[0].items())
        for k in (1,5000):
            q=[one("pd_rank_cases",phase=ph,n=104903,k=k,comparison=a) for a in keys]
            total.append((name,k,fmt(q[0]["old_us"],1),fmt(q[0]["new_us"],1),
                          *(fmt(v["ratio"],3) for v in q)))
    b.add("mechanism","topk-rank","同一行数据，声明为向量还是矩阵会影响结论吗？",f"""
    Paddle #40941 合并三天后，[#41296](https://github.com/PaddlePaddle/Paddle/pull/41296) 为修复索引维数限制，将分支条件从单行改成一维。用修复后的同一个程序，固定地址、数据、排序要求和 k。对比 [N] 与 [1,N]。三维对照只在矩阵前补 1，用 [1,1,N]。

    {tab("图|来源|数|慢|快|内|未|原慢|原快|三维内",out)}

    {tab("图|k|矩阵 μs|向量 μs|向量比|原改动比|三维比",total)}

    第二张表 N 为 104,903。向量比和三维比共用矩阵为分母。原改动比在向量上实测 #40941 与父版，未把修复前的矩阵交给受限分支。修复动机是正确性，未增加优化样本。

    上表慢、快、内、未依次是向量确认变慢、变快、界内和未定。末三列按同时区间。69 个设置、两种图回放下，向量和原改动的同时判定逐项一致。三维对照全部在 1.10 倍界内。
    ""","PD_RANK.md pd_rank_cases pd_rank_totals pd_rank_checks",kind="dense")

def rank_sweep(b):
    widths=sorted({int(t["n"]) for t in rows("pd_rank_cases",topic="vector")})
    data=[]
    for n in widths:
        for k in (1,8,32,256,5000):
            a,d=[one("pd_rank_cases",phase=ph,comparison="vector",n=n,k=k) for ph in PHASES]
            v=one("pd_rank_cases",phase="cold",comparison="original",n=n,k=k)
            assert a["reported"]==d["reported"]==str(int(k==5000))
            def show(q):
                return f'{fmt(q["ratio"],3)} [{fmt(q["lower"],3)}, {fmt(q["upper"],3)}]'
            data.append((f"{n:,}",f"{k:,}",show(a),show(d),fmt(v["ratio"],3)))
    b.add("mechanism","topk-rank-k","保留公开输入的长度，只改取出元素的个数",f"""
    [Paddle #40941](https://github.com/PaddlePaddle/Paddle/pull/40941) 展示了三个长度，均取前 5,000 个。每个长度都用独立打乱的 1 到 N，改变 k 时固定所有输入值。下表主列是修复后向量与矩阵之比。末列在单次回放中直接复测历史改动。

    {tab("长度 N|取 k|单次与同时区间|重复与同时区间|原改动",data)}

    三个长度重复同一个变化。公开的 k 下向量明显占优，改成 1、8 或 32 都转为变慢。k 为 256 时没有确认方向。长度上扩展到更多相近的词表，也无法代替对 k 的覆盖。

    三轮分进程，每轮 31 块。单次在写入 256 MiB 后计一次，重复先执行一次同图。两个复测进程和两份矩阵的第 5、27 位取外界，校正含 69 个设置、两种回放、两轮确认、两端和五个对比。所有分数与有序索引精确一致。
    ""","PD_RANK.md pd_rank_cases pd_rank_runs pd_rank_design.py",kind="dense")

def switch_example(b):
    cases=dict(n=131072,k=4,phase="repeat")
    c=Canvas("topk-choices","同样的反转可以通过加速两个顺序或拖慢两个顺序消除",282)
    c.text(3,18,"#45312   ·   与父版的耗时比",15,INK,700)
    for i,tag in enumerate(("升序","降序")):
        c.point(403+105*i,12,BLUE if i==0 else RUST,5,"circle" if i==0 else "diamond")
        c.text(415+105*i,17,tag,15,BLUE if not i else RUST,700)
    c.end(768,17,"右侧列的是 μs",14,GREY)
    x=pos(.42,3.55,201,622)
    c.rect(x(1/1.1),36,x(1.2)-x(1/1.1),211,RBG)
    for val in (.5,1,1.5,2,2.5,3,3.5):
        c.line(x(val),36,x(val),247,INK if val==1 else LINE)
        c.mid(x(val),267,fmt(val,1),14,GREY)
    c.end(768,43,"升序    /    降序",14,GREY)
    for i,(key,title,setting) in enumerate((("new","合并版","512 线程，容量 1"),
             ("b256c1","只恢复线程数","256 线程，容量 1"),("b512c5","只恢复容量","512 线程，容量 5"),
             ("b256c5","两项均恢复","256 线程，容量 5"))):
        y=64+i*51
        c.text(3,y-2,title,16,INK,700)
        c.text(3,y+17,setting,14,GREY)
        times=[]
        for j,order in enumerate(("rise","fall")):
            v=one("topk_switch_versions",**cases,order=order,arm=key)
            col=BLUE if j==0 else RUST
            yp=y+(-7 if j==0 else 7)
            c.line(x(1),yp,x(v["ratio"]),yp,col,2.5)
            c.point(x(v["ratio"]),yp,col,5,"circle" if not j else "diamond")
            times.append(fmt(v["new_us"],1))
        c.end(768,y+5,"  /  ".join(times),15,INK,700)
    table=[]
    for key,title in (("block","只恢复线程数"),("capacity","只恢复容量"),("both","两项均恢复"),("factorial","两因素交互")):
        q=[one("topk_switch_contrasts",**cases,order=k,arm=key) for k in ("rise","fall","interaction")]
        table.append((title,*(fmt(t["ratio"],3) for t in q),f'[{fmt(q[2]["lower"],3)}, {fmt(q[2]["upper"],3)}]'))
    b.add("mechanism","topk-choices","反转消失后，两种顺序可能都变慢",f"""
    仍取 131,072 个元素的前 4 个。把末块以外的分数块按升序或降序排列，答案不动。新一组输入中，父版耗时分别约为 376 和 141 μs。合并版在这两种顺序下分别约为父版的 0.795 和 1.60 倍。

    {figure(c.finish(),"重复回放。每种顺序使用自己的父版时间。只恢复线程数后两边都慢。只恢复候选容量后两边都快。两项都恢复时仍保留合并版其余改动。")}

    {tab("对照|升序比|降序比|升 / 降|同时区间",table)}

    前三行按同一块取合并版所选实现除以对照。把容量从 5 缩到 1，升序耗时变成 1.35 倍，降序变成 2.91 倍。线程数从 256 增至 512 的收益相近。末行取容量 1 与容量 5 下线程数效应之比。
    ""","TOPK_SWITCH.md topk_switch_versions topk_switch_contrasts topk_switch_paths",kind="dense")

def switch_replay(b):
    tbl=[]
    detail=[]
    lab={"gain":"快","loss":"慢","other":"未"}
    for ph,ttl in PHASES.items():
        for group,g in (("known","已知"),("other","其余")):
            q=one("topk_switch_totals",subset=group,phase=ph,arm="native")
            vals=[q["planned"],q["strict_flip"],q["strict_any_loss"]]
            for a in ("block","capacity","both"):
                z=one("topk_switch_totals",subset=group,phase=ph,arm=a)
                vals.append(z["strict_flip"]+" / "+z["strict_any_loss"])
            tbl.append((ttl,g,*vals))
        for v in rows("topk_switch_paths",phase=ph):
            if not (yes(v,"known") or yes(v,"native_strict_flip")):
                continue
            summary=[]
            for a in ("native","block","capacity","both"):
                summary.append("".join(lab[v[a+"_"+order+"_strict"]] for order in ("rise","fall")))
            ratios=[fmt(v["native_"+order+"_ratio"],3) for order in ("rise","fall")]
            detail.append((ttl,f'{int(v["n"]):,}',v["k"],*ratios,*summary))
    b.add("mechanism","topk-replay","另取三组数值，五个反转复现了几个？",f"""
    重复回放复现 4 个。原有 5 个之外再见 2 个，均为 k = 3。262,144 取 5 在单次回放中反转，重复回放升序的点估计 0.912 不足以确认加速。两种回放分别计算，不合并成独立改动。

    {tab("图|组|数|反转|慢|线程|容量|都恢复",tbl)}

    右侧三列是恢复指定参数后的反转数和至少一边变慢数。下表只列已知例及各自新增反转。快、慢、未按升序、降序依次给出相对父版的同时判定。两列比值为实际合并版。

    {tab("图|长度|k|升序|降序|合并|线程|容量|两项",detail)}

    只恢复容量后，仍反转的 8,192 取 64 原来就用容量 5，改动没有生效。两项都恢复时，全部 48 组都没有确认变慢，仍有未定项。#45312 没通过主开发门槛，单列为机制对照。
    ""","TOPK_SWITCH.md topk_switch_paths topk_switch_totals topk_switch_checks",kind="dense")

def switch_work(b):
    table=[]
    extra=[]
    for k in range(1,10):
        points=[]
        for n in (131072,262144):
            d=rows("topk_switch_steps",n=n,k=k)
            assert len(d)==12
            assert all(int(t["rescans"])==(k-1 if t["capacity"]=="1" else 0) for t in d)
            assert {int(t["extra"]) for t in d if t["capacity"]=="1"}=={n//512*(k-1)}
            for phase in PHASES:
                for order in ("rise","fall"):
                    a=one("topk_switch_contrasts",n=n,k=k,order=order,phase=phase,arm="capacity")
                    points.append(fmt(a["ratio"]))
        table.append((k,k-1,*points))
    checked=rows("topk_switch_steps",n=131072,k=4)
    for order in ("rise","fall"):
        for cap in (1,5):
            h={(int(t["per_min"]),int(t["per_max"]),int(t["rescans"]),int(t["extra"]))
                  for t in checked if t["order"]==order and int(t["capacity"])==cap}
            (lower,upper,count,visits),=h
            assert lower==upper
            extra.append((NAMES[order],cap,lower,count,visits))
    b.add("mechanism","topk-refill","为什么候选容量的代价会随着 k 改变？",f"""
    对两个较长输入固定 512 线程。取相同编译产物中容量 1 除以容量 5 的配对耗时，四列为一组，分别给出单次、重复的升序和降序。计时之外按合并版的候选列表逻辑在 CPU 重放。全部 216 组输入和有序答案均核对摘要。

    {tab("k|再扫|131K 单升|降|重升|降|262K 单升|降|重升|降",table)}

    前 9 名都在最后 256 个元素里，分属不同线程。容量为 1 时，每输出一个元素，获胜线程就用新一遍扫描补位，最后一次除外。容量 5 在这组输入上无需补位。以 131,072 取 4 为例，每个线程初扫 256 个值。

    {tab("顺序|容量|初扫每线程入表|再扫次数|再扫访问值数",extra)}

    降序时初扫入表次数较少，追加扫描的相对成本更显眼。但 k 为 1 时两边都不用补位，升序仍有差异。修改容量也会改变插入和编译后的控制流。这里是算法重放，不能据此推断设备访存次数。
    ""","TOPK_STEPS.md switch_steps.py topk_switch_steps topk_switch_contrasts",kind="dense")
