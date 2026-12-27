"""Grid-only interventions on two related Paddle changes."""
from statistics import median
from book import TABLES,fmt,one,rows,tab,yes

PRS=(72225,72623)
PHASE={"cold":"单次","eight":"八连测"}


def pool(pr,policy="grid",phase="cold",panel="common"):
    return one("geometry_summary",pr=pr,phase=phase,panel=panel,policy=policy,subset="all")


def geometry(b):
    if not (TABLES/"geometry_matched.csv").is_file():
        return
    main=[]
    for panel in ("earlier","common"):
        for phase,tag in PHASE.items():
            for pr in PRS:
                x=pool(pr,phase=phase,panel=panel)
                main.append(("原有" if panel=="earlier" else "新增",tag,pr,x["n"],x["new_harm"],x["original_harm2"],
                             x["rescue"]+" / "+x["at_risk"],x["strict_rescue"]+" / "+x["strict_at_risk"],x["harm"]))
    b.add("mechanism","geo-result","只加线程块，能让同一份设备代码恢复吗？",f"""
    Paddle 的两项索引改动采用同一套规划逻辑。合入后，每个线程按四个向量来分配工作。保留每块的线程数、向量宽度、参数、共享内存和设备函数，只把网格放大至每线程一个向量足够覆盖输出。核对实际启动并逐值比对。原版、合入版、带干预开关但沿用合入决策的副本分别实测。

    {tab("输入|方式|PR|测点|原回归|加 2 μs|消除 / 重现|同时界|余回归",main)}

    **新增的单次测量中，两版本共同重现的 436 点有 435 点满足消除判据。** 原回归计合入版。加 2 μs 另要求增量下界过线。重现要求合入版及副本在两次确认中相对两个旧版分母都慢过 20%，且旧版复测稳定。消除还要求干预耗时比的上界对副本低于 1 / 1.10，对旧版低于 1.20。余回归统计干预后全部确认回归。

    同时界横跨两种计时和两项改动，新增单次中仍有 341 / 352 点达标。其余点证据不足。原有 48 点独立复跑，不与新增面板合计。两个 PR 只代表同一项目中的一种设计选择。
    ""","GEOMETRY.md geometry_summary geometry_cases geometry_runs",kind="dense")

    alts=[]
    for pr in PRS:
        for p,label in (("grid","只加块"),("plan","重新规划"),("scalar","只改标量"),("previous","沿用旧网格与块"),("conditional","小网格才加块")):
            x=pool(pr,p)
            alts.append((pr,label,x["rescue"],x["new_losses"],x["retained"],x["sacrificed"],x["worse"]))
    gap,=[t for t in rows("geometry_effects",policy="grid",phase="cold",panel="common",at_risk=1,rescue=0)]
    b.add("mechanism","geo-cost","处理慢点，还要复测原来最快的点",f"""
    以下只看新增单次测量。同一可切换版本不干预时，#72225 有 20 个明确收益点，#72623 有 68 个。保留要求对旧版仍达到 1.10 倍。失去表示未再达标，新增回归要求跨过 20% 的另一条线。变慢一列直接与未干预副本相比。

    {tab("PR|干预|消除|新增回归|保留收益|失去收益|变慢 >20%",alts)}

    **对 GatherND，一律加块会失去 26 个原收益。** 仅在网格小于 216 块时干预可多留 12 个。216 取自本机 SM 数的两倍，参照已有规划器，设计时看过早期结果。该规则只在这批点上分析，尚待独立验证。

    只改标量保留原网格，不消除这批回归。只加块唯一未过线的重现点是 #{gap['pr']} 的 FP32 宽 {gap['inner']}、{gap['k']} 次热点索引。相对副本的耗时比中位为 {fmt(gap['control'],3)}，上界约 {fmt(gap['control_hi'],4)}，没有严格小于 1 / 1.10。它已不再确认回归。
    ""","geometry_effects geometry_summary geometry_layouts GEOMETRY.md",kind="dense")

    counts=[]
    for phase,tag in PHASE.items():
        for subset,label in (("all","全部"),("t=f16","FP16"),("t=f32","FP32"),("fixed=1","固定输出")):
            x=one("geometry_matched",phase=phase,subset=subset)
            q=rows("geometry_triples",phase=phase,**({} if subset=="all" else dict([subset.split("=")])))
            counts.append((tag,label,len(q),*(x[f"new_harm_{i}"] for i in range(4)),
                           sum(int(t["new_harm"])>0 and int(t["new_gain"])>0 for t in q)))
    ex=[]
    for pr,mode,name in ((72225,1,"首轴"),(72225,0,"第二轴"),(72623,0,"二维索引")):
        opts=dict(pr=pr,mode=mode,panel="common",phase="cold",t="f16",k=16384,inner=8,dist="iid")
        a,g=[one("geometry_cases",arm=arm,**opts) for arm in ("new","grid")]
        ex.append((pr,name,fmt(a["old_us"],3),fmt(a["new_us"],3),fmt(a["ratio"],3),fmt(g["new_us"],3),g["grid"]))
    b.add("mechanism","geo-matched","取完全相同的行，三条路径得出相反判断",f"""
    将 8192 行按位置一一映射到 8 × 1024。用首轴和带单例前轴的 Gather，以及行列成对的 GatherND，读取相同数值。逐进程核对源数据、展平后索引与输出的散列。下表按三条路径中合入后回归的条数计组。两向指同一组同时存在确认收益与确认回归。固定输出为 32,768 个元素，与精度行重叠。

    {tab("方式|范围|组数|0 条|1 条|2 条|3 条|两向",counts)}

    ### FP16，宽 8，均匀抽 16,384 行，单次耗时以 μs 计

    {tab("PR|路径|旧版|合入|合入 / 旧|加块后|块数",ex)}

    合入版都是 128 块，每块 64 线程。**三条路径合入后的耗时相同，各自的旧实现耗时不同。** 判断能否迁移时要保留对应的历史分母。这三条路径处理相同任务，索引表示和历史设备函数有别。
    ""","geometry_matched geometry_triples geometry_cases geometry_layouts",kind="dense")

    dist=[]
    for phase,tag in PHASE.items():
        for d,name in (("cycle","顺序循环"),("hot16","16 个热点"),("same","重复一行")):
            q=rows("geometry_frequencies",phase=phase,dist=d)
            assert len(q)==30
            dist.append((tag,name,*(fmt(median(float(x[a+"_factor"]) for x in q),3) for a in ("old","merged","grid")),
                         *(sum(x["iid_new_"+v]!=x["new_"+v] for x in q) for v in ("harm","gain")),
                         sum(yes(x,"reversal") for x in q)))
    b.add("mechanism","geo-frequency","重复索引能改变用时，能否单独改变结论？",f"""
    固定取 4096 行，选宽 7、8、31、32 和 128。每种方式和分布各有 30 对，来自五种宽度、两种精度和三条路径。每对仅换索引序列。核对源数据和各自版本的设备函数、网格、块与共享内存相同。比较独立均匀抽样与三种访问序列。

    ### 各版本用时相对自身均匀抽样用时的中位比

    {tab("方式|分布|旧版|合入|加块后|回归变|收益变|反转",dist)}

    比值低于 1 表示该版本在新分布上较快。回归变、收益变分别统计相应判断改变的对数。反转要求一侧确认收益，另一侧确认回归。**180 个对比中，分布变化没有单独造成一次这样的反转。** 同一均匀参照多次使用，180 不能视为独立样本量。

    ### 测试上的含义

    分布可能同时加快两版程序。若只报告单一版本，容易把访问序列带来的整体变化读成改动的收益。对这两个 PR，测试预算有限时还需覆盖不同切片宽度和索引路径。这里没有测量硬件缓存命中率，其他 Embedding 实现和更大的表要单独验证。
    ""","geometry_frequencies geometry_layouts geometry_matched.py",kind="dense")
