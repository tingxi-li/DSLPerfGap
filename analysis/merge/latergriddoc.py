"""Independent remeasurement after a failure. Pairing and eligibility are external."""
from collections import Counter
from itertools import product
import json
import math
import re

from book import TABLES, fmt, one, rows, tab, yes

PREFIX="later_grid_"
OPS={28713:"Top‑K",4012:"独热",4989:"按轴收集",11053:"平铺",46170:"组归一化",122970:"Softmax",
     144679:"Softmax",43354:"重复",151917:"收集",4529:"专家索引"}
LABEL={"direct":"直接","graph":"图","primary":"主"}
NAMES={"m":"行数","n":"列数","shape[0]":"首维","shape[1]":"宽度","shape[2]":"末维","dtype":"精度",
       "depth":"类别数","groups":"组数","spatial":"空间","total":"输出量","scale[0][1]":"重复数",
       "extra[0][0]":"索引行数","q[0]":"词元数"}


def axis(p,key):
    if int(p)==46170 and key in ("m","n"):
        return {"m":"批量","n":"通道"}[key]
    return NAMES[key]


def available():
    return (TABLES/(PREFIX+"summary.csv")).is_file()


def summary(pr="all",method="ordinary",view="primary"):
    return one(PREFIX+"summary",pr=pr,method=method,view=view)


def extract(t,key):
    col,*path=re.findall(r"[^][.]+",key)
    result=json.loads(t["parameters"])[col]
    for i in path:
        result=result[int(i)]
    return result


def message(v,key):
    return f'{v[key]} 个输入、{v[key+"_prs"]} 个 PR'


def primary(b):
    if not available():
        return
    v,z=summary(),summary(method="joint")
    assert [int(v[k]) for k in ("prs","losses","cells","original_gain","original_gain_prs")]==[10,22,82,8,5]
    entries=[]
    for p,op in OPS.items():
        r=summary(p)
        entries.append((op+" #"+str(p),r["losses"],r["original_gain"],r["pair"],r["one_clear"],
                        r["one_gain"],summary(p,"joint")["one_gain"],r["flips"]+"/"+r["edges"]))
    entries.append(("合计",*(v[k] for k in ("losses","original_gain","pair","one_clear","one_gain")),
                    z["one_gain"],v["flips"]+"/"+v["edges"]))
    b.add("mechanism","later-grid","只改一个参数，回归能转为加速吗？",f"""
    后批 10 个确认回归的 PR 有 22 个回归输入。以往从 16 个留出输入中寻找只有一项参数不同的加速输入，只覆盖 **8 个输入、5 个 PR**。这次给每个回归配上差异项最少的加速输入，将两端参数交叉组合。另开三个进程，重新测量全部 82 个不同组合，其中 43 个在原清单之外。

    {tab("改动|回归|原有|两端|排除|转快|严格|反转边",entries)}

    原有表示原清单内已有一步反转，两端表示配对的回归和加速都在三轮复现。**从复现回归的原点只改一项标量**，排除表示足以排除超过 20% 的增时，转快还要求三轮确认至少 1.10× 加速。严格列用同时区间和两份旧版重算转快。末列在任意起点上统计反转边数 / 可比单参数边数。

    ### 能增加多少诊断证据

    转快覆盖 {message(v,"one_gain")}。其中 {v["additional"]} 个输入在原清单里找不到这样的加速邻居。严格检查下仍覆盖 {message(z,"one_gain")}。若放宽起点到同一设计的任意组合，{v["flips_prs"]} 个 PR 至少出现一次反转。这项复验用已知的失败来选点，不能用来计算对未知 PR 的检出率。不同形状会改变工作量，不保证在应用中能自由切换。
    ""","LATER_GRID.md later_grid_inputs.csv later_grid_summary later_grid_replication",kind="dense")


def edges(b):
    """Choose the first suitable edge in fixed order, independent of effect magnitude."""
    data=rows(PREFIX+"edges",primary=1,method="ordinary",scalar=1,reversal=1)
    strict=rows(PREFIX+"edges",primary=1,method="joint",scalar=1,reversal=1)
    def key(t):
        return int(t["pr"]),int(t["a"]),int(t["b"])
    robust=set(map(key,strict))
    assert robust<=set(map(key,data))
    cases={(int(t["pr"]),int(t["index"])):t for t in rows(PREFIX+"cells",primary=1,method="ordinary")}
    entries=[]
    for p in OPS:
        chosen=sorted((q for q in data if int(q["pr"])==p),
                      key=lambda q:(key(q) not in robust,yes(q,"old_menu"),key(q)))
        if not chosen:
            entries.append(("#"+str(p),"—",*("—" for i in range(6))))
            continue
        t=chosen[0]
        ids=[cases[p,int(t[s])] for s in ("a","b")]
        slow,fast=sorted(ids,key=lambda x:x["label"]=="gain")
        assert slow["label"]=="loss" and fast["label"]=="gain"
        x=t["coordinate"]
        pair=" → ".join(str(extract(r,x)) for r in (slow,fast))
        def timing(z):
            return " / ".join(fmt(z[k]) for k in ("old_us","new_us"))
        entries.append(("#"+str(p)+(" ＊" if key(t) in robust else ""),axis(p,x),pair,
                        timing(slow),fmt(slow["ratio"]),timing(fast),fmt(fast["ratio"]),
                        "原" if yes(t,"old_menu") else "补"))
    v=summary()
    s=summary(method="joint")
    b.add("mechanism","later-edges","同一个参数的两端，新旧各花多少时间？",f"""
    从同一交叉设计里找两个只差一项标量的输入，其中一个确认回归，另一个确认加速。**每个 PR 至多列一条边**。优先选择两份旧版和同时区间都确认的边（＊），再优先原 16 项以外的组合，最后按交叉设计的编号取第一对。没有合格边记为横线。

    {tab("PR|改动项|取值变化|旧 / 新 µs|慢比|旧 / 新 µs|快比|点",entries)}

    左边的两次耗时来自同一个回归输入，右边来自加速输入。慢比和快比均为新耗时除以旧耗时。先在每轮求中位数，再跨三轮取中位数，不能直接相除两列时间。补表示至少一个点不在原留出清单中。

    ### 重叠的设计只记一次

    {v["edges"]} 条可比单参数边中，{v["flips"]} 条在 {v["flips_prs"]} 个 PR 上反转，其中 {v["fresh"]} 条涉及补点。再要求所属设计的两端复现，保留 {v["paired_flip"]} 条。用同时区间和两份旧版判定，{s["flips"]} 条边跨 {s["flips_prs"]} 个 PR 仍反转。

    整个形状的秩变了，或同时改变数据和索引的共用宽度，均计为复合变化。{v["compound"]} 条这样的可比边另列。这里控制了参数记录中其他字段，派生的乘积、调度、输入内容仍可能随之变化。
    ""","LATER_GRID.md later_grid_design later_grid_cells later_grid_edges",kind="dense")


def interactions(b):
    s=summary(method="joint")
    obs=rows(PREFIX+"faces",method="joint",primary=1,valid=1)
    assert len(obs)==int(s["face_valid"])
    entries=[]
    for p in OPS:
        d=[t for t in obs if int(t["pr"])==p]
        if not d:
            continue
        z=summary(p,"joint")
        axes=sorted({axis(p,t[k]) for t in d for k in ("axis_x","axis_y")})
        entries.append(("#"+str(p),"、".join(axes),len(d),z["face_interaction"],z["face_opposed"]))
    pool=[t for t in obs if yes(t,"opposed")] or [t for t in obs if yes(t,"interaction")] or obs
    t=max(pool,key=lambda v:abs(math.log(float(v["interaction_ratio"]))))
    p=t["pr"]
    assert p=="11053" and float(t["x1_lo"])==1.2 and s["face_opposed"]=="0"
    x,y=t["axis_x"],t["axis_y"]
    a,u,w,d=[one(PREFIX+"cells",method="joint",pr=p,primary=1,index=t[k]) for k in "abcd"]
    def inside(k):
        return fmt(t[k+"_ratio"])+"  ["+fmt(t[k+"_lo"])+" – "+fmt(t[k+"_hi"])+"]"
    example=[(extract(left,y),fmt(left["ratio"],3),fmt(right["ratio"],3),inside("x"+str(i)))
             for i,(left,right) in enumerate(((a,u),(w,d)))]
    b.add("mechanism","later-faces","第一个参数的作用，取决于第二个参数吗？",f"""
    固定其余参数，取两个标量各自的两个值。对每个角计算 r = 新 / 旧。横向改动的作用是右侧 r 除以左侧 r。再用下行的作用除以上行的作用，得到交互比。若各参数的作用在比例上可相乘，这个比值应为 1。

    {tab("改动|涉及的参数|完整四角|交互|反向",entries)}

    **同一组四个点只数一次。** {s["face_valid"]} 组中，{s["face_interaction"]} 组在 {s["face_interaction_prs"]} 个 PR 上的交互比严格高于 1.20 或低于 1/1.20。反向要求同一轴的作用在另一轴的两个取值下分别越过一高一低两条线。全部结论均需同时区间、两份旧版和三个进程支持。

    ### #{p}　横向改{axis(p,x)}，纵向改{axis(p,y)}

    {tab(axis(p,y)+"|"+axis(p,x)+" "+str(extract(a,x))+"|"+axis(p,x)+" "+str(extract(u,x))+"|横向作用与界限",example)}

    表内两列是 r，交互比为 **{inside("interaction")}**。先在同轮同一份旧版下运算，再取三轮中位数。界限由各角同时区间向外传播。例子优先取作用反向的四角，其次是交互，再取对数距离最大者，便于解释。

**为何反向数为 0？** 第二行横向作用的下界刚好是 1.20，没有严格超过门槛。这组四角支持存在交互。进一步要求两行都能确认强度足够且方向相反，证据不足。
    ""","LATER_GRID.md later_grid_faces later_grid_cells later_grid_runs",kind="dense")


def replication(b):
    v=summary()
    attempts=rows(PREFIX+"membership")
    checks=rows(PREFIX+"checks")
    inputs=rows(PREFIX+"cells",method="ordinary",primary=1)
    assert len(inputs)==82 and len(attempts)==100 and len(checks)==246
    assert Counter(a["excluded"] for a in attempts)=={"":97,"tile_output":1,"gather_count":2}
    assert sum(not t["original"] for t in inputs)==43 and all(t["original"]!="0" for t in inputs)
    raw=[]
    for view,method in product(LABEL,("ordinary","joint")):
        t=summary("all",method,view)
        n=int(t["cells"])-int(t["cells_unavailable"])-int(t["cells_invalid"])
        raw.append((LABEL[view]+(" · 严格" if method=="joint" else " · 常规"),n,t["cells_gain"],
                    t["cells_loss"],t["cells_within"],t["cells_open"],t["rep_loss"],t["rep_gain"],
                    t["pair"],t["one_gain"]))
    b.add("mechanism","later-timers","增加输入之后，原来的两端还在吗？",f"""
    已知后批 10 个 PR 在同一份清单内都有加速与回归。逐个回归输入匹配同一 PR 的加速输入，先最少改变列表结构，再最少改动标量和结构项，平手取原始编号最小者。两端都排除开发输入。加速端可复用。

    交叉组合得到 100 个位置。按既定约束排除 2 个索引数超出范围的组合和 1 个输出超过 2²⁶ 个元素的平铺组合，其余 97 个位置合并为 82 个不同输入。另换随机种子和顺序，3 轮共 {sum(int(t["n_checks"]) for t in checks):,} 次检查，{sum(not yes(t,"valid") for t in checks)} 个输入轮次未通过。预检不计。

    {tab("计时|有效|快|慢|其余界内|未定|慢端|快端|两端|一步",raw)}

    ### 各列的分母

    前五个数字按不同输入统计。快要求新旧比的上界低于 1/1.10，慢要求下界超过 1.20。其余界内排除了慢，未确认快。后四列以全部 22 个配对为参照，列出慢端和快端各自及共同复现数，最后是一项标量能把复现回归变成加速的原点数。

    主计时对 Top‑K 直接提交，其余用图回放。单看图时 {summary(view="graph")["cells_unavailable"]} 个组合无相应路径。每个组合每轮 31 个配对块，常规用同 RQ1 的逐项区间，但三轮均须通过。严格在 82 个输入、两种计时、两份旧版、三轮、双尾共 1,968 项上分配 5% 误差，每端取第 5 和第 27 顺位。区间依赖同轮块间独立的假设。
    ""","LATER_GRID.md later_grid_membership later_grid_checks later_grid_runs later_grid_summary",kind="dense")


def full(b):
    if available():
        primary(b)
        replication(b)
        edges(b)
        interactions(b)
