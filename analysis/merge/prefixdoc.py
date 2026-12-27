"""A full forward for every ordered prefix of Liger's Git change."""
from math import ceil, floor
from statistics import median

from book import TABLES, figure, fmt, one, rows, tab, yes
from figures import BLUE, GREY, INK, LINE, PALE, RUST, TEAL, Canvas, pos

SPEC = [("resnet",n,b) for n in (224,288) for b in (1,16)] + [
    ("bit",448,1),("bit",448,4),("unet",32,1),("unet",32,16)]
FOCUS = ("resnet",288,1)
LONG = {"resnet":"ResNet","bit":"BiT","unet":"U-Net"}
KEYS = ("model","size","batch")
SIGN = dict(gain="↓",loss="↑",bounded="≈",unresolved="?",invalid="×",unstable="~")
LEGEND = "单位为旧版整模耗时的百分比。↑ 慢，↓ 快，≈ 在 ±1% 内，? 未定，× 数值失败，~ 旧版漂移。"
SOURCE = "[Liger-Kernel #1112](https://github.com/linkedin/Liger-Kernel/pull/1112)"
NAME = "gn_prefix_"


def setting(k):
    return dict(zip(KEYS,k))


def display(k):
    return f"{LONG[k[0]]} {k[1]} × {k[2]}"


def est(key,contrast,src="git",mode="graph"):
    return one(NAME+"estimates", **setting(key), effect=contrast, phase=mode,source=src)


def delta(v,label="classification",digits=2):
    return fmt(v["pct"],digits,signed=True)+SIGN[v[label]]


def ci(t,kind=None):
    head = kind+"_" if kind else ""
    return "["+fmt(t[head+"lo"])+", "+fmt(t[head+"hi"])+"]"


def curve_chart(g):
    n = len(g)
    assert [int(x["prefix"]) for x in g]==list(range(1,n+1))
    values = [float(v[f]) for v in g for f in ("pct","curve_lo","curve_hi","add_pct")]
    a = 5*floor(min(-3,min(values))/5)
    b = 5*ceil(max(3,max(values))/5)
    step = 5*max(1,ceil((b-a)/35))
    c = Canvas("ordered-git","按实际调用顺序替换 GroupNorm 后的整模耗时变化",327)
    x, y = pos(0,n,63,749),pos(a,b,274,48)
    c.text(12,24,"耗时变化（%）",15,INK,700)
    c.line(218,18,242,18,TEAL,3)
    c.text(249,24,"整模实测",15)
    c.line(361,18,385,18,BLUE,2,"5 3")
    c.text(391,24,"逐次累加单测",15)
    c.rect(526,10,25,13,PALE)
    c.text(558,24,"多重比较区间",15)
    for i in range((a//step)*step,b+1,step):
        if i<a:
            continue
        c.line(x(0),y(i),x(n),y(i),GREY if not i else LINE,1.1 if not i else .7)
        c.end(52,y(i)+5,fmt(i,0),14,GREY)
    for i in (0,5,10,15,20,25,30,35,40,45,53):
        c.mid(x(i),296,i,14,GREY)
    c.mid(402,321,"依次替换的位置数",15,INK)
    xp,yp,yf = x(0),y(0),y(0)
    for t in g:
        i = int(t["prefix"])
        act,add = y(t["pct"]),y(t["add_pct"])
        ok = yes(t,"usable")
        if ok:
            c.rect(x(i)-4,y(t["curve_hi"]),8,y(t["curve_lo"])-y(t["curve_hi"]),PALE)
            c.line(x(i),y(t["curve_lo"]),x(i),y(t["curve_hi"]),GREY,1.2)
        c.line(xp,yf,x(i),add,BLUE,1.5,"5 3")
        if ok and yp is not None:
            c.line(xp,yp,x(i),act,TEAL,2.)
        c.point(x(i),act,TEAL if ok else RUST,2.9 if ok else 3.5,"circle" if ok else "cross")
        xp,yp,yf = x(i),act if ok else None,add
    return c.finish()


def primary(b):
    if not (TABLES/(NAME+"summary.csv")).exists():
        return
    summary = rows(NAME+"summary", **setting(FOCUS),method="curve")
    s, = summary
    g = rows(NAME+"curves", **setting(FOCUS))
    assert len(g)==53
    hits = [(x["prefix"],x["width"],fmt(x["pct"],signed=True),ci(x,"curve"),
             SIGN[x["curve"]],fmt(x["add_pct"],signed=True))
            for x in g if int(x["prefix"]) in (1,11,12,15,53)]
    a = sum(yes(x,"usable") for x in g)
    k = s["first_gain"] or "无"
    permanent = s["permanent"] or "无"
    assert (k,permanent,g[11]["curve"])==("11","15","bounded")
    b.add("models","git-prefix","逐处替换全部 53 个位置，结论何时改变？",f"""
    之前用公开提取实现测到一次范围反转。这里固定 ResNet‑50 GN 的 288 × 288 单图前向，换成 {SOURCE} 的父提交和合并提交，重新取图。第 k 个部署只改前 k 处 GroupNorm，其余保留旧版。每个点都单独捕获和计时。可用点 {a} / 53，若有 × 则不参与误差比较。

    {figure(curve_chart(g),"实线为两轮确认中位数的均值。每列灰线取两份旧版分母的区间外沿。蓝线将先前首轮的单次增时按实际顺序累加，除以此次首轮的旧版前向耗时。")}

    {tab("位置数|末处组宽|实测 %|校正区间 %|判定|累加估计 %",hits,"rrrrcr")}

    全部八个设置共 412 个前缀，按前缀、旧版分母和方向同时校正。图回放下，前 **{k}** 处首次确认快过 1%，12 处又回到 ±1% 内，前 **{permanent}** 处起才始终快过 1%。这是事后定位。换成同步即时执行，首处 −0.05%，全换 −2.33%，未确认同样的反转。
    ""","GN_PREFIX.md gn_prefix_curves gn_prefix_summary gn_prefix_estimates rollout_scores.csv",kind="dense")


def details(b):
    if not (TABLES/(NAME+"summary.csv")).exists():
        return
    res = rows(NAME+"estimates")
    traces = rows(NAME+"graphs")
    inputs = rows(NAME+"inputs")
    checks = rows(NAME+"checks")
    local = rows(NAME+"local")
    assert len(inputs)==264 and sum(bool(x.get("curve")) for x in res)==412
    count = lambda name:sum(int(x.get(name,"") or 0) for x in checks)
    checked = 2*len(checks)
    active = [x for x in traces if x["arm"]!="stock"]
    comp = [x for x in local if x["arm"].startswith("release_")]
    t = []
    for key in SPEC:
        vals = [est(key,z,src) for src in ("release","git") for z in ("first","all")]
        t.append((display(key),*(delta(x) for x in vals),*(SIGN[x["joint"]] for x in vals[2:])))
    b.add("models","git-replication","从提取实现换回真实提交，还能复现吗？",f"""
    {SOURCE} 是两个主面板中唯一有单处与全部替换方向相反证据的改动。专门复验这项观察。复用八个设置，更换请求，每进程 11 个。分类器用 528 张新图，同一图片可跨模型与设置使用。U-Net 用新噪声。表首列为模型、边长和批量。

    {tab("设置|提取首处|提取全换|Git 首处|Git 全换|校首|校全",t,"lrrrrcc")}

    {LEGEND} 最后两列把全部设置、来源、两种替换范围、CUDA Graph 和即时执行一并校正。每侧均与自己的全旧模型比，均为 FP32。每请求 15 组配对计时。主判定取两轮确认中每一轮、两份旧版分母的区间外沿。校正另用两轮共 22 个请求的顺序统计量，假定各请求独立。

    **检查。** 逐图核对目标启动数及网格。{len(active):,} 张替换图中 {sum(yes(v,"other_same") for v in active):,} 张的其余启动记录摘要与 Git 旧版相同。抽取每种输入的真实激活，{len(comp):,} 个提取实现与对应的 Git 启动中，{sum(yes(x,"text_matches_git") for x in comp):,} 个设备可执行段逐字节相同，{sum(yes(x,"cross_exact") for x in comp):,} 个的输出和两项统计量都完全相同。代码相同不保证分配和计时条件相同。

    **核对输出。** 两种执行模式、计时前后共 {checked:,} 项整模对照，{count("parent_valid"):,} 项满足自身旧版门槛，{count("parent_exact"):,} 项精确相同。另有 {count("stock_valid"):,} 项满足原生模型门槛。按实际对照双方保留或排除，完整失败清单随数据提供。
    ""","GN_PREFIX.md gn_prefix_inputs gn_prefix_local gn_prefix_graphs gn_prefix_checks gn_prefix_failures",kind="dense")
    allocation(b)
    specialization(b)
    direct(b)
    forecasts(b)


def allocation(b):
    data = []
    for k in SPEC:
        z = [est(k,x) for x in ("first","rest","all","interaction","first_given_rest","rest_given_first")]
        data.append((display(k),*(delta(v,digits=1) for v in z)))
    focus = [est(FOCUS,x) for x in ("first","rest","all","interaction")]
    title = {"first":"第一处","rest":"其余 52 处","all":"全部 53 处","interaction":"交互差"}
    b.add("models","git-disjoint","首处和其余位置的变化能否直接相加？",f"""
    固定四张图。A 全旧，B 只改第一处，C 改其余位置，D 全改。对 Git 父版和合并版逐组计算差。交互差为 (D − B − C + A) / A。末两列分别固定其余已换、首处已换，计算 (D − C) / A、(D − B) / A。所有贡献使用共同分母。

    {tab("模型|首处|其余|全换|交互差|再加首处|再加其余",data)}

    {LEGEND} 估计和区间均先在同一计时组里计算，表中中位数不保证相加。

    ### 固定 288 × 288 单图的两轮确认

    {tab("替换|增时 µs|变化 %|区间 %|第一轮 %|第二轮 %",[(title[v["effect"]],fmt(v["delta_us"]),fmt(v["pct"]),ci(v),fmt(v["process1"]),fmt(v["process2"])) for v in focus])}

    288 单图的交互差区间完全位于 ±1 个百分点内，支持这一精度下近似相加。仅知道区间跨零不足以得出该结论。
    ""","GN_PREFIX.md gn_prefix_pairs gn_prefix_runs gn_prefix_estimates",kind="dense")


def specialization(b):
    labels = ["git_old","git_new","divisor","constants"]
    first = [one(NAME+"local",run=0,arm=a,index=0,**setting(FOCUS)) for a in labels]
    stages = ("first","divisor","constants","divisor_vs_first","constants_vs_first","every")
    vals = [(display(k),*(delta(est(k,x),digits=1) for x in stages)) for k in SPEC]
    b.add("models","git-specialization","只给第一处更多尺寸信息会怎样？",f"""
    从合并代码出发，在首处把每通道的空间位置数写成常量（除数），或把组宽及组内通道数声明为编译期常量（两项）。二者都保持分块和每组启动规则。另将两项常量用于所有位置。固定同一套 Triton 和 CUDA 工具链。

    {tab("设置|首处原改|除数|两项|除数比首处|两项比首处|全换两项",vals)}

    {LEGEND} 两个“比首处”列以只改第一处的原合并版为分母，其余以全旧 Git 为分母。只控制编译时可见的信息，生成的机器代码可以同时有多项变化。

    ### ResNet，单图 288，第一处的首轮记录

    {tab("实现|组宽|块大小|线程束|寄存器|溢出|共享内存 B|程序摘要",[(s,*(v[k] for k in ("span","tile","warps","registers","spills","shared")),v["executable"][:9]) for v,s in zip(first,("父版","合并","除数","两项"),strict=True)],"lrrrrrrl")}

    程序摘要取设备可执行段的散列前九位。表中资源值来自编译产物和加载元数据，不能用来估计运行时命中率、实际发出的访存请求或动态指令数。
    ""","GN_PREFIX.md GROUP.md gn_prefix_local gn_prefix_estimates",kind="dense")


def direct(b):
    t = []
    for k in SPEC:
        direct = [est(k,x,mode="eager") for x in ("first","rest","all")]
        t.append((display(k),*(delta(x,digits=1) for x in direct),*(SIGN[x["joint"]] for x in (direct[0],direct[2])),
                  *(delta(est(k,x,mode="eager"),digits=1) for x in ("git_minus_release_first","git_minus_release_all"))))
    b.add("models","git-eager","保留 Python 调用开销，再看替换范围",f"""
    仍然复用相同权重、请求和计划。每处都预先绑定回调，在计时开始前指定版本。每次前向先同步，完成后再次同步，计入中间的主机工作。每个请求 11 组随机配对。不要把该测量与图回放之差全部解释为 Python 成本。

    {tab("设置|首处|其余|全换|校首|校全|来源差首|来源差全",t,"lrrrccrr")}

    {LEGEND} 前五个结果列为 Git 即时执行。校首和校全是与图回放共同校正的方向。来源差用两个来源各自相对旧版的变化相减，正值表示 Git 一侧的变化更慢，单位为百分点。

    ### ResNet，288 单图的首处与全部

    {tab("实现|提交方式|首处 %|区间 %|全部 %|区间 %",[(s,m,delta(z),ci(z),delta(w),ci(w)) for s in ("git","release") for m in ("graph","eager") for z,w in [(est(FOCUS,"first",s,m),est(FOCUS,"all",s,m))]],"llrrrr")}

    若旧版重复项的中位数在任一确认进程里偏移达到 1%，该比较标为不稳定。即时执行只有每次一个请求的前向，不包含持续排队时的吞吐收益。
    ""","GN_PREFIX.md gn_prefix_checks gn_prefix_estimates gn_prefix_runs",kind="dense")


def forecasts(b):
    t = []
    for k in SPEC:
        g = rows(NAME+"curves", **setting(k))
        outcomes = [one(NAME+"summary",method=kind,**setting(k)) for kind in ("classification","curve")]
        valid = [x for x in g if yes(x,"usable")]
        err = [fmt(median(float(v[label]) for v in valid)) if valid else "—" for label in ("add_abs","first_abs")]
        t.append((display(k),len(g),*(v[z] or "—" for v in outcomes for z in ("first_gain","permanent")),
                  len(valid),*err))
    b.add("models","git-forecast","单测增时如何估算一串替换的代价？",f"""
    用实际调用顺序建立两种预测。第一种查先前提取实现中每种签名的首轮单测，按前缀内频次把增时逐项相加。第二种直接把首处单测增时乘以替换次数。两者都除以此次 Git 首轮旧版整模时长。和另两轮 Git 前缀实测比较。

    {tab("设置|总数|首快|连快|校首|校连|可用|累加误差|首乘误差",t)}

    首快为首次确认快过 1% 的位置。连快为从该位置直到最后都明确更快的最早位置。校首和校连同时覆盖全部 412 个前缀，使用两个确认进程合计 22 份请求的顺序统计量。— 表示不存在这样的点或没有可计算的误差。可用要求前缀内单测可用、整模通过数值与重复旧版检查。误差为该设置下可用前缀的绝对误差中位数，单位为百分点。

    **外推限制。** 多个前缀共享几乎全部位置。位置和前缀不能当成独立模型。比较涉及旧样本与新样本、单测与整个网络、提取实现与 Git 代码，估计误差可能来自其中多种差异。不能把观察到的最早加速位置当作经独立测试验证的选择规则。
    ResNet 批量 16 在 288 分辨率预检时显存不足。两种分辨率都把主对照与其他前缀分三组，每组重测两份旧版，配对都在组内完成。跨组比较可能受时间漂移影响。其余设置在同一组内交错运行。
    ""","GN_PREFIX.md GN_MEMORY.md ROLLOUT.md gn_prefix_summary gn_prefix_curves rollout_scores.csv")
