"""The same NMS problem with one FP32 threshold or a pair of scores changed."""
from book import TABLES, figure, fmt, one, rows, tab, yes
from figures import BLUE, GBG, GREY, INK, LINE, PALE, PAPER, RBG, RUST, TEAL, Canvas
from nmsdoc import MARKS, STATUS, link

TESTS = ("below_big","below_small","equal_big","equal_small")
LABELS = ("低 · 大","低 · 小","等 · 大","等 · 小")
COUNT = (8192,10240,12288)
PHASES = {"one":"完整调用","suffix":"预存掩码后筛选"}
TITLES = {"score_below":"低一格，换分数","score_equal":"恰相等，换分数",
          "threshold_big":"大框先，升门槛","threshold_small":"小框先，升门槛"}


def ready():
    return (TABLES/"nms_rank_summary.csv").is_file()


def sign(t):
    return fmt(t["ratio"],3)+STATUS[t["label"]]


def scenario():
    # Show a single group of N=8. The first seven small boxes have width 1.
    c=Canvas("nms-star","一个大框和七个小框在非极大值抑制中的去留",144)
    c.rect(0,0,776,144,"#f5f8f9")
    for j,(title,hub,small,keep) in enumerate([
        ("大框分数最高",True,False,"留 1 个"),("换前两名",False,True,"留 7 个"),
        ("门槛恰等于交并比",True,True,"留 8 个")]):
        center=129+259*j
        if j:
            c.line(259*j,10,259*j,134,LINE)
        c.mid(center,25,title,17,INK,700)
        c.mid(center,48,"门槛比 1/8 低一格" if j<2 else "两种顺序相同数量",15,GREY)
        left=center-108
        c.rect(left,60,216,39,TEAL if hub else LINE)
        c.rect(left+3,63,210,33,PAPER)
        for k in range(7):
            c.rect(left+4+27*k,67,23,25,BLUE if small else PALE)
        c.mid(center,128,keep,18,INK,700)
    return c.finish()


def star(b):
    if not ready():
        return
    values=[]
    for n in COUNT:
        for k,name in zip(TESTS,LABELS):
            item=one("nms_rank_inputs",n=n,size=n,run=0,name=k)
            x,y=(one("nms_rank_effects",n=n,size=n,name=k,phase=p) for p in PHASES)
            values.append((f"{n:,}",name,f'{int(item["kept"]):,}',
                           *(fmt(x[g],1) for g in ("old_us","new_us")),sign(x),sign(y)))
    paired=rows("nms_rank_reversals",phase="one")
    def total(edge):
        chosen=[r for r in paired if r["n"]==r["size"] and r["edge"]==edge]
        assert len(chosen)==3
        return sum(yes(t,"reversal") for t in chosen)
    b.add("mechanism","nms-star","只交换两个分数，NMS 优化还有效吗？",f"""
    Torchvision {link(8766)} 把筛选从 CPU 移到 GPU。看到首轮结果随框的重叠程度变化后，固定所有坐标。一个大框包住互不相交的小框，每个小框和大框的交并比相同。算法只移除与已选框交并比**严格大于**门槛的框。

    {figure(scenario(),"示意用 8 个框。绿为留下的大框，蓝为留下的小框，灰为剔除。实测用下表三种框数。")}

    低、等指门槛比交并比低一个 FP32 间隔或恰相等。大、小指哪一个排第一。只对调相邻的最高两分，其他分数不动。表中是旧版与合入版的整次微秒数，以及两段各自的配对新旧比。

    {tab("框数|设置|保留|旧 µs|新 µs|整次比|筛选比",values,"llrrrrr")}

    **同一框数下的整次反转。** 低一格时交换最高两分 {total("score_below")}/3，恰相等时 {total("score_equal")}/3。大框排第一时升一格门槛 {total("threshold_big")}/3。每次反转须两端分别确认快和慢。{MARKS}

    筛选阶段对每种输入重用相同排序和重叠掩码，计时都含等待。首轮筛查，另两轮各 31 组，重复旧版作对照。这是构造的机制实验，不能推断检测器遇到这种输入的概率。
    ""","NMS_RANK.md nms_rank_inputs nms_rank_effects nms_rank_reversals",kind="dense")


def fullgrid():
    ts=rows("nms_rank_effects",kind="paired")
    cells={(r["phase"],int(r["n"]),int(r["size"]),r["name"]):r for r in ts}
    assert len(ts)==len(cells)==144
    c=Canvas("nms-star-grid","每组框数与分数或门槛的交叉控制",465)
    for j,(phase,title) in enumerate(PHASES.items()):
        x0=96+344*j
        c.mid(x0+166,18,title,17,INK,700)
        for i,g in enumerate(["2","8","32","128","512","全部"]):
            c.mid(x0+27+i*56,44,g,16,GREY)
    c.text(4,44,"每组框数",15,GREY)
    for h,n in enumerate(COUNT):
        top=54+136*h
        c.rect(0,top,776,23,PALE)
        c.text(6,top+17,f"{n:,} 个框",15,INK,700)
        for v,k in enumerate(TESTS):
            y=top+26+26*v
            c.text(10,y+19,LABELS[v],16,INK)
            for j,p in enumerate(PHASES):
                for i,g in enumerate((2,8,32,128,512,n)):
                    r=cells[p,n,g,k]
                    label=r["label"]
                    x=96+j*344+i*56
                    fg,bg={"gain":(TEAL,GBG),"loss":(RUST,RBG)}.get(label,(INK,PAPER))
                    c.rect(x,y,55,25,bg)
                    c.mid(x+27,y+18,fmt(r["ratio"],2)+STATUS[label],15,fg,700 if fg!=INK else 400)
    return c.finish()


def series(b):
    if not ready():
        return
    details=rows("nms_rank_checks")
    assert len(details)==18*3*4*4*2*2
    checks=sum(yes(r,"valid") for r in details)
    pair=rows("nms_rank_effects",phase="one",name="score_equal")
    low=rows("nms_rank_effects",phase="one",name="score_below",size=2)
    near=sum(float(t["order_lo"])>=.95 and float(t["order_hi"])<=1.05 for t in pair)
    assert len(pair)==18 and len(low)==3
    b.add("mechanism","nms-rank-grid","逐组缩小分数交换的影响范围",f"""
    把输入平分为互不重叠的组。每组一个大框，其余小框。每个小框面积 1，大框面积为不小于每组框数的最小 2 的幂。低一格时大框先保留一个，小框先保留除大框外的每一个。每组只有两个框时，交换前后保留数相同。全部指所有框在同一组，只换一对分数。

    {figure(fullgrid(),"每格是该条件下同一 PR 的新旧比。低与等是门槛，大与小指每组哪个框得分最高。")}

    {MARKS} 固定每组框数后再横向比较同组两段的结果，不能把各列当成固定坐标。跨列连坐标和交并比门槛都会变化。

    **两种保留数不变的对照。** 事后以 ±5% 为参照，门槛恰相等时，整次调用中换分数前后两个新旧比的比值，{near}/18 个校正区间完全落在这个范围。门槛低一格、每组两个框时，三个区间均在 {fmt(min(float(t["order_lo"]) for t in low),3)} 至 {fmt(max(float(t["order_hi"]) for t in low),3)} 之间。区间针对优化的相对效果，不约束单版的绝对耗时。

    每个条件的排序、框、掩码和保留索引都可在 CPU 上重新推算。对原版、重复原版、新版和安装版分别在计时前后查索引及次序，{checks:,}/{len(details):,} 次吻合。
    ""","NMS_RANK.md nms_rank_design.py nms_rank_inputs nms_rank_checks nms_rank_effects",kind="dense")


def contrasts(b):
    if not ready():
        return
    groups=[]
    for p,title in PHASES.items():
        for edge,label in TITLES.items():
            q=one("nms_rank_summary",phase=p,edge=edge)
            groups.append((title,label,*(q[k] for k in "usable reversals to_loss strict increasing decreasing".split())))
    center=[]
    for n in COUNT:
        for p in PHASES:
            records=[one("nms_rank_effects",phase=p,n=n,size=n,name=k)
                     for k in ("score_below","score_equal","interaction")]
            lo,hi=(fmt(records[-1][k],3) for k in ("order_lo","order_hi"))
            center.append((f"{n:,}","整次" if p=="one" else "筛选",*(sign(t) for t in records),f"{lo} – {hi}"))
    update=one("nms_rank_inputs",run=0,n=10240,size=10240,name="below_big")
    alt=one("nms_rank_inputs",run=0,n=10240,size=10240,name="below_small")
    b.add("mechanism","nms-rank-compare","交换分数的影响取决于门槛",f"""
    只变一项，再比较改动的新旧比。每行 18 对。反转要求一端确认加速，另一端确认减速。转慢是其中由快转慢的对数。严反使用校正界。升与降单独检验比值的相对移动，允许两端同向。

    {tab("范围|固定和改变项|可判|反转|转慢|严反|升|降",groups,"llrrrrrr")}

    **只换两分。** 每组测量内先求新版除旧版的耗时比，再用小框先除以大框先。交互列按同组的低门槛效应除以相等时的效应。最后一列给交互的校正区间。上表的升和降与下表的 ↑ ↓ 均指相对变化越过 1.20 或 1/1.10，不能据此单独判定反转。

    {tab("框数|范围|低一格|恰相等|交互|校正区间",center,"llrrrr")}

    **检查执行次数。** 10,240 个框，门槛低一格时，按源码计算，交换两分会让更新的 64 位字总数从 {int(update["updates"]):,} 变成 {int(alt["updates"]):,}。两版都只为保留框更新，GPU 版在其中还有块内同步。返回个数也变了，实验没有分离各条指令的开销。

    两进程和两份旧版各自用 31 组中的第 5 与第 27 项，取四个区间的包络。校正覆盖 2,592 个单侧界，假设同进程配对组独立。各行共享输入。
    ""","NMS_RANK.md nms_rank_runs nms_rank_effects nms_rank_reversals nms_rank_summary",kind="dense")


def full(b):
    spread(b)
    star(b)
    series(b)
    contrasts(b)


def spread(b):
    if not (TABLES/"nms_spread_summary.csv").exists():
        return
    spread=[]
    exposure=[]
    scopes=sorted({(int(r["n"]),int(r["classes"])) for r in rows("nms_spread_effects")})
    assert scopes==[(10000,0),(10000,10),(10000,80),(20000,10),(20000,80)]
    tests=rows("nms_spread_inputs")
    err=max(float(r["side_error"]) for r in tests)
    for n,c in scopes:
        def name(arm):
            return f'{n//1000}k · {c or "无"} · {arm}'
        for m,label in (("draw","原分"),("rank","名次")):
            q=[one("nms_spread_effects",n=n,classes=c,distribution=m,grid=i)
               for i in [1,16,256,1024,4096,n]]
            spread.append((name(label),*(fmt(t["ratio"])+STATUS[t["decision"]] if t["decision"]!="invalid" else
                                         ("× 序" if yes(t,"same_set") else "× 集") for t in q)))
            if m=="draw":
                def span(t):
                    a,h=int(t["kept_min"]),int(t["kept_max"])
                    return f"{a:,}" if a==h else f"{a:,}–{h:,}"
                exposure.append((name("原分"),q[0]["ties_max"],span(q[0]),span(q[2]),span(q[4]),span(q[5])))
    a,d=[one("nms_spread_summary",distribution=k) for k in ("draw","rank")]
    assert all(t["invalid"]==t["unstable"]=="0" for t in (a,d))
    assert all(t["strict"]==t["reversed"]=="6" and t["settings"]=="2" for t in (a,d))
    assert all(t["decision"]=="gain" for t in rows("nms_spread_effects",classes=80))
    b.add("mechanism","nms-spread","复用公开生成器的输入，只把框平移到不同位置",f"""
    对 Torchvision 的公开生成器，取 5,000 < 框数 ≤ 25,000 的全部五个设置。每轮用同一份坐标、分数和标签作起点。按输入行号轮流分配到间隔 16 的网格，平移两个角，交并比门槛仍为 0.7。不同格的框不相交，末列一框一格。

    {tab("框数 · 类 · 分数|1 格|16|256|1,024|4,096|全分开",spread)}

    无类别测 {link(8766)} 将筛选移至 GPU，多类别测 {link(8925)} 改为一次筛选。原分保留随机分数，名次另用无并列分数保持稳定排序。新旧耗时比 ↓ 确认加速至少 1.10×，↑ 确认增时逾 20%，? 未定。

    {tab("原分 · 保留个数|并列|1 格|256 格|4,096 格|全分开",exposure)}

    保留数取三轮范围。并列为分数总数减不同分数个数，取三轮最大。索引和顺序全部相符。与 1 格比较，原分反转 {a["reversed"]}/{a["comparable"]} 对，名次反转 {d["reversed"]}/{d["comparable"]} 对，均通过校正。反转集中在两种设置。80 类时始终加速。

    两项改动属于同一段历史，未计入主样本。这是首轮后设计的实验。原分 1 格与本机公开复测输入字节一致，{a["anchor_matches"]}/5 个判定一致。平移后 FP32 边长偏差最多 {fmt(err,6)}，类别偏移也会改变。
    ""","NMS_SPREAD.md nms_spread_effects nms_spread_inputs nms_spread_summary",kind="dense")
