"""Trace a repeat_interleave change across controlled rows and natural graphs."""
from math import log2,ceil,floor
from book import TABLES,figure,fmt,one,pct,rows,tab,yes
from figures import Canvas,pos,INK,BLUE,GREY,TEAL,RUST,LINE
from atendoc import pr

MODE={"clustered":"集中","periodic":"等距","permuted":"乱序","hub":"单长行"}
SIZES=(4096,32768,1048576)


def label(z,k):
    return fmt(z[k+"_ratio"],2)+("↑" if yes(z,k+"_harm") else "↓" if yes(z,k+"_gain") else "")


def main(b):
    if not (TABLES/"snap_profiles.csv").exists():
        return
    a=rows("snap_profiles",name="anchor")
    raw=rows("snap_profiles",mode="raw")
    assert len(a)==2 and len(raw)==10
    fields=("fill","even","permuted","sorted","ptr")
    ex=[]
    for v in raw:
        ex.append((v["name"],*(label(v,k) for k in fields),fmt(v["ptr_delta"],1,signed=True)))
    numbers=[]
    for k,cn in zip(fields,("原序","均摊","打乱","升序","PyG"),strict=True):
        n=lambda col:sum(yes(t,k+"_"+col) for t in raw)
        rev=sum((yes(t,"fill_harm") and yes(t,k+"_gain")) or
                (yes(t,"fill_gain") and yes(t,k+"_harm")) for t in raw)
        numbers.append((cn,n("harm"),n("gain"),n("robust"),n("robust_gain"),rev))
    small,large=sorted(a,key=lambda q:int(q["n"]))
    b.add("mechanism","snap-data","重复索引的行长度和排列会改变优化效果",f"""
    PyTorch {pr(43354)}。同样生成 1,048,576 个索引，4,096 行各写 256 个时，新旧耗时比为 {label(small,"fill")}，每行只写一个时为 {label(large,"fill")}。对 10 张真实图也保留总输出长度和行数，分别改变各行需要写出的个数或排列。

    {tab("入度来源|原序|均摊|打乱|升序|PyG|PyG 差 µs",ex)}

    前四列只测写出索引的核。打乱和升序还保留每种度数的频次。PyG 一列回到原始编号，包含构造行编号、差分、前缀和与后续选择。↑ 是两轮下界均超过 1.20，↓ 是两轮上界均低于 1/1.10。右列为 PyG 新减旧的配对时间差。

    {tab("对照|慢|快|严慢|严快|与原序相反",numbers)}

    严格列要求同输入还通过绝对差超过 2 µs、旧版复本检查和多重比较校正。末列要求两边都确认且一快一慢。每行反复使用这 10 张图，不能相加计算回归数。
    ""","SNAP.md snap_sources.csv snap_profiles snap_records snap_cells",kind="dense")
    curves(b)
    mechanism(b,raw)


def lines():
    rows0=rows("snap_cells",family="controlled",phase="fill",base="old",target="new",n=1048576)
    assert len(rows0)==47
    lo=min(-1,floor(log2(min(float(t["ratio"]) for t in rows0))))
    hi=max(1,ceil(log2(max(float(t["ratio"]) for t in rows0))))
    c=Canvas("snap-series","相同输出长度下调整非零行及最长行",316)
    y=pos(2**lo,2**hi,265,48,log2)
    x=pos(2,18,83,747)
    c.text(2,16,"新 / 旧 · 对数轴",15,GREY,700)
    for i in range(lo,hi+1):
        c.line(82,y(2**i),747,y(2**i),GREY if i==0 else LINE,1.4 if i==0 else .8)
        c.end(72,y(2**i)+4,f"{2**i:g}" if i>=0 else "1 / "+str(2**-i),14,GREY,700 if i==0 else 400)
    for s in (1.20,1/1.10):
        c.line(82,y(s),747,y(s),RUST if s>1 else TEAL,1,"3 4")
    for i in range(2,19,2):
        c.mid(x(i),286,f"{2**i:,}",14,INK)
    c.mid(411,312,"最长行写出的索引数",15,INK,700)
    style=((TEAL,"circle"),(BLUE,"diamond"),(GREY,"square"),(RUST,"cross"))
    for j,((k,cn),(color,shape)) in enumerate(zip(MODE.items(),style,strict=True)):
        c.point(220+119*j,12,color,5,shape)
        c.text(232+119*j,17,cn,15,color,700)
        seq=sorted([v for v in rows0 if v["mode"] in ("even",k)],key=lambda v:int(v["h"]))
        last=None
        for t in seq:
            a,b=x(log2(int(t["h"]))),y(t["ratio"])
            if last:
                c.line(*last,a,b,color,1.8)
            c.point(a,b,color,4.2,shape)
            last=(a,b)
    return c.finish()


def curves(b):
    data=[]
    for n in SIZES:
        for mode,cn in MODE.items():
            if mode=="hub" and n!=SIZES[-1]:
                continue
            g=[one("snap_curves",n=n,placement=mode,comparison=k) for k in ("native","small","large")]
            t=g[0]
            data.append((f"{n:,}",cn,fmt(t["start"],2),fmt(t["end"],2),
                         *(v["first_gain"] or "—" for v in g),t["last_harm"] or "—",t["exceptions"] or "—"))
    b.add("mechanism","snap-curves","同样生成四百多万个索引，长行在哪里很重要",f"""
    固定为 1,048,576 行，共写 4,194,304 个索引，两实现都启动 2,048 个线程块。前三组让非零行写同样多的元素，随长度翻倍，非零行数减半。第四组只增加第一行，其余行各移出至多一个元素。四组共用所有行均为 4 的起点。

    {figure(lines(),"原始新旧实现的时间比。红色虚线为回归线，绿色为加速线。连线仅为读图，区间判定见表。")}

    {tab("行数|分布|起点|终点|首快|旧网格|新网格|末慢|例外",data,"rlrrrrrrr")}

    起点和终点列为时间比。首快给出首次确认加速时的行长，末慢给出最后一次确认回归时的行长，例外为首快之后未确认加速的点数。旧网格和新网格把两端都固定到指定网格，再求首快。短序列终点为 4,096，单长行终点为 262,144。
    ""","SNAP.md snap_curves snap_cells snap_grid.csv snap_grid.py",kind="dense")


def mechanism(b,raw):
    variants=[]
    chosen=[]
    for t in raw:
        z=[]
        for n in (1,2,4,8,16):
            r=one("snap_cells",index=t["index"],phase="fill",base="old",target="group"+str(n))
            z.append(fmt(r["ratio"],2))
        pick={"old":"旧","new":"新"}.get(t["pick"],t["pick"].replace("group",""))
        variants.append((t["name"],*z,fmt(t["fill_ratio"],2),pick,fmt(t["pick1"],2)+" / "+fmt(t["pick2"],2)))
        chosen.append((t["name"],t["old_grid"],t["new_grid"],label(t,"small"),label(t,"large"),
                       fmt(t["old_more_ratio"]),fmt(t["new_fewer_ratio"])))
    b.add("mechanism","snap-grid","交换启动网格与改变每行线程数的结果",f"""
    固定同一张图的原序向量。直接在 CUDA 图上交换新旧版网格，每块始终为 512 个线程。前两列为线程块数。固定旧、固定新代表两版共用相应网格时的新旧比。末两列在单一版本内换用另一版的网格，给出相对于本版本原配置的时间比。

    {tab("输入|旧块|新块|固定旧|固定新|旧扩大|新缩小",chosen)}

    {tab("输入|1|2|4|8|16|32|选择|两轮复测",variants)}

    第二表在新版中改变每行线程数并使用相配的网格，列出相对原始旧版的时间比。1 到 16 是干预实现，32 为真实新版。按第 0 轮各图的时间比单独选最好的一项，允许保留旧版，末列给出该选择在后两轮的时间比。这是已知输入上的调参检查。
    ""","SNAP.md snap_nodes snap_cells snap_profiles snap_runs snap_design.py",kind="dense")


def gat(b):
    if not (TABLES/"gat_scopes.csv").exists():
        return
    vals=rows("gat_scopes")
    full=[x for x in vals if x["sample"]=="Cora"]
    assert len(full)==4 and len(vals)==16
    def value(t,k,d=1):
        if not yes(t,k+"_valid"):
            return "排除"
        return pct(t[k+"_ratio"],d,unit=False)
    first=[]
    for z in full:
        first.append((z["copies"],*(value(z,k) for k in ("index","ptr","module","all","event","coo"))))
    labels={"first":"首处","layer":"首层","ptr_sites":"六处指针","soft_sites":"六处统计","all":"全部","aa":"重复旧"}
    scope=[(t["copies"],*(value(t,k,2) for k in labels)) for t in full]
    detail=[]
    for t in full:
        if not yes(t,"all_valid"):
            continue
        info=[fmt(float(t["all_old_us"])/1000,3),fmt(t["all_delta"],2,signed=True)]
        detail.append((t["copies"],*info,*(pct(t["all_"+f],2) for f in ("lower","upper","adj_lo","adj_hi"))))
    b.add("models","gat-transfer","从生成行编号到完整图神经网络前向",f"""
    PyTorch {pr(43354)}。仅第一行为原始图，后面复制整图，保留各自独立的节点与边。所有百分数为当前设置中替换后的时间增量，负值表示更快。两项局部测试重放 CUDA 图。模块与模型使用同步墙钟计时，事件一列另给整模的设备区间。

    {tab("图数|填索引|行指针展开|首层模块|CSR 全换|事件|COO 对照",first)}

    {tab("图数|首处|首层|六处指针|六处统计|全部|重复旧",scope)}

    CSR 各列沿用同一旧基线。最后一列用旧实现重复执行。上下两表不能直接相减分解耗时，实际整模保留输出尺寸同步、框架调用与提交间隙。

    {tab("图数|旧 ms|增量 µs|下界|上界|校正下界|校正上界",detail)}

    最后一表对 CSR 全换列出后两轮区间的包络，以及同时校正后的包络。点估计包括第 0 轮，增量由配对时间差给出。只在上下界都落入相应范围时才判断为等效。
    ""","GAT.md gat_grid.csv gat_scopes gat_trace gat_checks gat_cells",kind="dense")
    neighborhoods(b,vals,labels,value)


def neighborhoods(b,vals,labels,value):
    sub=[t for t in vals if t["sample"]=="three_hop"]
    assert len(sub)==12
    cases=[(int(t["group"])+1,t["queries"],t["n"],fmt(t["all_old_us"],0) if yes(t,"all_valid") else "排除",
            *(value(t,k,2) for k in ("first","ptr_sites","soft_sites","all","aa"))) for t in sub]
    effects=[]
    for k,name in labels.items():
        ok=[t for t in sub if yes(t,k+"_valid")]
        cnt=lambda fld:sum(yes(t,k+"_"+fld) for t in ok)
        effects.append((name,len(ok),cnt("slow"),cnt("fast"),*(cnt("within"+s) for s in ("1","2","5")),
                        cnt("within_adj2")))
    b.add("models","gat-neighborhood","小请求下，哪些差异能与重复测量区分",f"""
    同一组查询每次使用越来越长的前缀，三组之间的目标节点不同。对三跳诱导子图做完整 CSR 前向。旧版用 µs 表示，其余为相对耗时变化的百分数。每个查询集都对照自己的旧实现。

    {tab("组|目标|节点|旧 µs|首处|指针|统计|全部|重复旧",cases)}

    {tab("替换|可比|慢|快|等效 1%|等效 2%|等效 5%|校正 2%",effects)}

    慢、快检验两个复测区间是否都在零变化的同一侧。等效检验整个区间能否放进指定误差带。小而稳定的变化可以同时通过方向检验和等效检验。最后一列以同时校正后的区间重新判断。
    ""","GAT.md gat_grid.csv gat_scopes gat_cells gat_runs",kind="dense")
