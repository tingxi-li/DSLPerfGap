"""Fixed-version interventions on scalar divisibility and reduction tile width."""
from statistics import median

from book import TABLES, fmt, link, rows, tab, yes

C = (2,4,8,16)
PREP = {"evict":"冲刷", "repeat":"重放"}
CENTERS = (4096,8192,16384,32768)
MASK = {"x":"X","y":"Y","w":"W","xy":"XY","xw":"XW","yw":"YW","omit":"XYW"}
GRID = "组宽 W 为每组通道数 C 乘以每通道元素数 H。固定 FP32、批量 16、12 个组。"
INFO = "每个格子用三个进程中位比的中位数，区间取后两轮配对区间的外沿。× 表示数值检查未过。"


def rate(t,k="ratio"):
    return fmt(t[k],2) if yes(t,"valid") and t.get(k) else "×" if not yes(t,"valid") else "—"


def bounds(t):
    return (fmt(t["lower"])+" – "+fmt(t["upper"])) if yes(t,"valid") else "×"


def omit(b):
    fixed=rows("divisibility",offset=0,baseline="fixed")
    data={(int(t["cpg"]),t["prep"],t["arm"]):t for t in fixed}
    obs=rows("divisibility",offset=0,baseline="eight",arm="eight_omit")
    controls=[]
    facts=[]
    for prep,d in PREP.items():
        for c in C:
            a=data[c,prep,"omit"]
            r,=[v for v in obs if v["prep"]==prep and int(v["cpg"])==c]
            controls.append((d,c,rate(a,"old_us"),rate(a,"new_us"),rate(a),bounds(a),rate(r),bounds(r)))
            if prep=="evict":
                facts.append((c,*(rate(data[c,prep,k]) for k in MASK)))
    raw=rows("divisibility_runs",baseline="fixed",arm="omit")
    valid=[q for q in raw if int(q["width"])%16 and yes(q,"valid")]
    kept=sum(q["sass"]==q["base_sass"] for q in valid)
    b.add("mechanism","facts-gn","输入完全一样，拿掉整除信息会怎样？",f"""
    {link("Liger",1112)} 的一元素跳变可能同时涉及分块和编译期已知信息。{GRID} 保持 W = 16,384、每块 16,384 个元素、张量地址和全部运算不动，仅让同一版 Triton 在特化时忽略部分标量能否被 16 整除。没有对输入编造任何对齐保证。

    {tab("准备|C|原 µs|去除 µs|比值|4 束区间|8 束比值|8 束区间",controls)}

    原、去除和比值使用每块 4 个 warp。8 束用 8 个 warp 独立重做。每个比值的分子都去除了三个信息，分母使用默认特化。冲刷指计时前扫描缓冲区，重放指连续调用。均在新实现内比较。

    **逐项去除。** X、Y 是输入与输出的组间步幅，W 是标量组宽，表头表示去除哪几个信息。每格以保留全部信息为分母，4 个 warp，冲刷后测量。

    {tab("C|"+"|".join(MASK.values()),facts)}

    {INFO} 对其余输入再做一项负对照。W 本就不能被 16 整除时，{kept}/{len(valid)} 份有效的 4 束对照前后静态汇编指纹一致。这里按每轮每种准备计，不能把它们当作不同形状。
    ""","DIVISIBILITY.md divisibility divisibility_runs",kind="dense")


def periodic(b):
    data=[]
    for v in sorted(rows("periodic",kernel="fixed"),key=lambda x:(x["prep"],int(x["cpg"]),x["side"])):
        data.append((PREP[v["prep"]],v["cpg"],"左" if v["side"]=="minus" else "右",
                     v["other"],*(rate(v,k) for k in ("aligned_us","other_us","contrast","after_removal","removal"))))
    assert len(data)==16
    actual=rows("divisibility",baseline="old",arm="new",prep="evict")
    assert len(actual)==64
    b.add("mechanism","facts-period","把 GroupNorm 的检查从三个邻点扩到 64 个输入",f"""
    {GRID} 对每个 C 扫描以 W = 16,384 为中心、H 在中心两侧各 32 / C 个整数的全部输入，含中心本身。跨输入共用数值前缀。冲刷后的实际新旧版在 {sum(yes(t,"valid") for t in actual)}/64 个输入上可比。

    {tab("准备|C|侧|余数非零|整 µs|余 µs|余 / 整|去后比|去 / 原",data)}

    每侧单列，表中不含中心。固定新实现、块宽 16,384、4 个 warp。每侧恰有两个 W 可被 16 整除的输入，计作“整”。其余的中位时间计作“余”。C = 16 时没有另一类输入，留空。

    “去后比”是去除两步幅与组宽整除信息后重算的余 / 整。“去 / 原”只看整除组，比较去除前后耗时。每轮先对每类输入取时间中位数，再求比值。表为三轮中位数。不同 H 之间没有配对，差异只作描述。前页保持同一输入的干预才能直接检验去除信息的影响。
    ""","DIVISIBILITY.md periodic periodic_runs divisibility",kind="dense")


def reductions(b):
    conditions=rows("tile_summary",offset=0,prep="evict")
    index={(int(v["m"]),int(v["center"]),v["baseline"],v["arm"]):v for v in conditions}
    data=[]
    for m in (16,128):
        for c in CENTERS:
            def pair(a,h):
                return index[m,c,a,h]
            v=pair("no interaction","interaction")
            data.append((m,f"{c:,}",rate(pair("small","large")),rate(pair("small","smallxyn")),
                         rate(pair("large","largexyn")),rate(v),bounds(v),rate(pair("old","new"))))
    static=rows("tile_static")
    t={(v["m"],v["center"],v["offset"],v["run"],v["arm"]):v for v in static}
    missing=0
    n=0
    for k,v in t.items():
        if k[-1] not in ("small","large") or int(v["n"])%16==0:
            continue
        y=t[(*k[:-1],k[-1]+"xyn")]
        missing += int(v["sass"]!=y["sass"])
        n += 1
    b.add("mechanism","facts-rms","另一段归约代码也会受整除信息影响吗？",f"""
    {link("FG",2308)} 调整 RMSNorm。父版每行只用一个块。合入后，宽度超过 4,096 时改成循环处理。这里单独干预父版，测试同样的机制。固定输入、输出缓冲、步幅、FP16 和 4 个 warp，交叉改变块宽和保留的信息。冲刷后每格做 31 个随机顺序配对。

    {tab("行数|列数|加倍|去小|去大|交互|交互区间|新 / 旧",data)}

    **怎么读。** 小块等于列数，大块是两倍。“加倍”仅把块宽翻倍。“去小”和“去大”分别在两种块宽下，忽略输入、输出的行步幅及列数是否可被 16 整除，除以各自的默认耗时。交互在每组内先求去大 / 去小。交互大于 1 说明更大的块放大了去除信息的相对代价。

    最后一列单独实测完整 PR 的新旧实现。只改父版的实验有助于解释为什么旧版本来就慢，不能把这些干预当成合入效果。{INFO}

    **负对照。** 在列数无法被 16 整除时，去除本来就没有的信息，{missing}/{n} 对静态汇编指纹不同。计数按形状、块宽和进程，不从指纹推断访存次数、实际溢出或缓存命中率。
    ""","TILE.md tile_static tile_summary tile_runs",kind="dense")


def transitions(b):
    grid=rows("tile_transitions",offset=1)
    table=[]
    for prep,label in PREP.items():
        for m in (16,128):
            for c in CENTERS:
                g=[t for t in grid if t["prep"]==prep and int(t["m"])==m and int(t["center"])==c]
                assert len(g)==3 and all(t["target"]=="largexyn" for t in g)
                def value(k):
                    return fmt(median(float(t[k]) for t in g)) if all(yes(t,"valid") for t in g) else "×"
                table.append((label,m,f"{c:,}",*(value(k) for k in ("old_jump","new_jump","modeled","residual")),
                              sum(yes(t,"same_sass") for t in g)))
    b.add("mechanism","facts-one","不加这一列，能重现跨过边界的延迟吗？",f"""
    对 {link("FG",2308)} 的父版，多一列会同时扩大块宽并丢失标量的整除信息。在原输入上同时触发两项改变，检查能否重现真实跳变。冲刷与连续重放分列。所有数字均为耗时比，报告三轮中位数。

    {tab("准备|行数|原列数|旧跳变|新跳变|同输入|残余比|同汇编",table)}

    **旧跳变和新跳变**是在各自完整实现上，多一列相对原宽的耗时比。**同输入**是原宽上调整父版块宽和整除信息相对原宽正常分块的比值。**残余比**用多一列的父版耗时除以同输入干预后的时间。越接近 1，干预后的时间越接近邻点。

    同汇编为三轮中实际邻点和同输入干预的静态汇编指纹相同的轮数。跨输入是描述性比较，区间推断只用于同输入的交叉干预。所有设置还测了 −16、−1、+16 和不动时的重复基线。此项跟踪一项已知案例。
    ""","TILE.md tile_transitions tile_summary tile_static",kind="dense")


def evidence(b):
    if (TABLES/"periodic.csv").exists():
        omit(b)
        periodic(b)
    if (TABLES/"tile_summary.csv").exists():
        reductions(b)
        transitions(b)
    if (TABLES/"parallel_summary.csv").exists():
        tree(b)
        location(b)
    paired(b)


def scan(t):
    if not yes(t,"valid"):
        return "×"
    return fmt(t["ratio"])+("~" if not yes(t,"stable") else "↑" if yes(t,"harm") else
                            "↓" if yes(t,"gain") else "")


def tree(b):
    data = rows("parallel_summary",phase="factor")
    z = {(t["index"],t["base"],t["arm"]):t for t in data}
    selected = sorted((t for t in data if t["base"]=="new" and int(t["pieces"])>1),
                      key=lambda t:(int(t["index"]),int(t["pieces"])))
    table=[]
    assert len(selected)==15
    for t in selected:
        i=t["index"]
        base=z[i,"old","new"]
        line=(i,t["n"],t["pieces"],t["first_grid"],t["first_steps"],t["second_steps"],
              scan(base),scan(t),scan(z[i,"old",t["arm"]]))
        table.append(line)
    b.add("mechanism","any-split","不修改归约函数，换一种拆法能否挽回回归？",f"""
    {link("FG",12859)} 用一次带提前结束的归约计算指定维度是否存在真值。把长度 N 拆成 P 份，两次调用同一个合入函数。先在每份内归约，再归约 P 个结果。输入用视图重排，不做转置、补齐或数据拷贝。两次启动和中间读写都计时。

    {tab("编号|N|P|首网格|首步|次步|新 / 旧|拆 / 新|拆 / 旧",table)}

    0 为开发输入。8、9、11 是首轮研究中的三种回归输入。首网格为拆分后第一步启动的程序数，首步和次步是各阶段每个程序的循环步数上限，按实际分派规则推算。↑ 慢逾 20%，↓ 加速至少 1.10×，空白符号表示未越线，× 数值未过，~ 重复新版波动较大。

    每轮 31 个随机输入，在原有种子和命中率下逐组更换。首十组核对每种拆法。计时前扫 256 MiB，CUDA 图回放。取两轮确认中位比的均值和区间外沿。此处增加并行工作也改变了中间存储和启动次数。所有已选因数都列出，没有把最快一项当成通用修复。
    ""","PARALLEL.md PARALLEL_TAGS.md history_inputs.csv parallel_summary parallel_runs",kind="dense")


def location(b):
    data=rows("parallel_summary",phase="placement")
    arms=("old","new","nobreak","unmasked","split8")
    by={(t["n"],t["outer"],t["prep"],a):t for t in data for a in arms
        if t["base"]=="dispersed_"+a and t["arm"]=="packed_"+a}
    table=[]
    for n,o in sorted({(x,y) for x,y,p,a in by},key=lambda z:tuple(map(int,z))):
        base=by[n,o,"evict","new"]
        share=int(base["packed_steps"])/int(base["dispersed_steps"])
        table.append((f"{int(n):,}",f"{int(o):,}",fmt(share),*(scan(by[n,o,"evict",a]) for a in arms),
                      scan(by[n,o,"repeat","new"])))
    assert len(table)==14
    b.add("mechanism","any-steps","总步数减了，最慢的那组还在",f"""
    仍看 {link("FG",12859)}。输入形状为 O × N × 128，沿 N 判断每列是否有真值。每列恰好一个，八分之一的列要到最后才遇到它。集中和分散时命中位置的多重集、形状与全真输出都一样。集中放置使约八分之一的程序跑到最后，分散则让每个程序都跑到最后。

    {tab("N|O|步数比|旧|新|去早停|再去掩码|拆八份|新重放",table)}

    所有比值均为集中 / 分散。步数比是按新版循环计算的总步数比，最长路径仍为 N / 16。其余列是配对耗时比。“去早停”禁用提前退出。“再去掩码”还去掉针对已完成列的掩码。“拆八份”调用两次合入函数。末列对新版连续重放，其余时间均在冲刷后测。

    ↑ 慢逾 20%，↓ 加速至少 1.10×，× 数值未过，~ 重复新版漂移较大。每次只在同一 O、N 内对照。扩大 O 也增加了元素量。不能由程序数推出实际驻留数或把时间差全部归给一个硬件事件。
    ""","PARALLEL.md DISTRIBUTION.md parallel_summary parallel_runs",kind="dense")


def paired(b):
    """Post-hoc paired interactions and simultaneous sensitivity."""
    from book import figure, one
    from factor_figures import mechanisms,placement
    if not (TABLES/"factor_controls_operators.csv").exists():
        return
    from collections import Counter
    def counts(study,aligned,effect):
        return Counter(x["status"] for x in rows("factor_controls_operators",study=study,aligned=aligned,effect=effect))
    assert counts("divisibility",1,"interaction")=={"higher":40}
    assert counts("divisibility",0,"interaction")=={"inside":88}
    assert counts("divisibility",1,"second")=={"inside":23,"open":17}
    assert counts("tile",1,"interaction")=={"higher":12,"lower":8,"open":12}
    assert counts("tile",0,"interaction")=={"inside":11,"open":5}
    mechanisms()
    b.add("mechanism","matched-facts","同一输入上，忽略整除信息的代价由什么决定？",f"""
    **按计时块配对。** 在同一输入和启动配置下，去掉三个标量的整除信息，用去掉后的时间除以默认时间。再比较同一块内两种启动配置的比值。下图均在扫描 256 MiB 缓冲区后计时。

    {figure("divisibility-effect","A、B 为 Liger #1112 合并版的固定分块对照，C 为 FlagGems #2308 父版。横线包住两轮复测的同时区间。小于标记的区间可能不可见。")}

    **A　固定分块也有周期性。** 每组四个通道，H 每增加 4，组宽就有一次可被 16 整除。固定块宽 16,384，这些位置默认明显更快。忽略信息后差距缩小。虚线右侧每组需要处理额外一块。

    **B　从四个 warp 到八个。** 两种准备、20 个组宽能被 16 整除的输入，40/40 次都确认四个 warp 的相对代价比八个更高，超过 1.20 倍。八个 warp 的代价本身有 23 次在 1/1.10 至 1.10 内，17 次未定。另 44 个输入组宽不能被 16 整除，去除操作未改变二进制，88 个交互比都在上述区间。

    **C　分块加倍。** 每个点是块宽取 2N 与 N 时的代价之比。16 行、列数 16,384 时为 8.35，列数 32,768 时降至 0.51。可整除的 32 个对照有 12 个确认高于 1.20，8 个低于 1/1.20，12 个未定。不可整除的 16 个对照有 11 个在界内，5 个未定。此处改变父版的配置，未比较 PR 新旧。

    这是观察结果后的直接检验。两算子和同次位置复核合计 2,272 个单侧端点。在独立观测与共同中位数假设下，符号法同时误差上界为 0.04746。算子各取 31 块中的第 5 和 27 项。该界不涵盖选择分析方法或计时自相关。
    ""","DIVISIBILITY.md TILE.md FACTOR_CONTROLS.md divisibility factor_controls_operators",kind="dense")

    placement()
    out=[]
    for s in rows("rollout_decisions"):
        def get(e):
            return one("factor_controls_deployments",**{k:s[k] for k in ("model","size","batch")},effect=e)
        gap=get("magnitude")
        assert all(get(v)["status"]=="inside" for v in ("position","residual"))
        assert gap["status"]=="higher" and get("screen")["status"]=="higher"
        assert get("width")["status"] in ("higher","lower")
        label={"bit":"BiT","resnet":"ResNet","unet":"U-Net"}[s["model"]]+" "+s["size"]
        out.append((label,s["batch"],s["fixed_k"],fmt(gap["old_pp"]),fmt(gap["lower"]),fmt(gap["upper"])))
    b.add("models","placement-gap","同样换 K 处，哪一种选择会拉开更大差距？",f"""
    取 Liger #1112 的提取实现。给每个部署选两套各替换 K 处的方案。A 保持每类签名的数量，选最早和最晚出现的位置。B 按组宽选最窄和最宽的 K 处。C 按另一组输入上的单测增时选最有利和最不利的 K 处。

    {figure("gn-placement","每项是同一批输入上两套方案耗时之差，相对全旧版的百分点。横轴范围不同。线条包住两份旧版参照的同时区间，色带为 ±1 个百分点。")}

    **直接比较 B 与 A 的绝对差距。** 先在每批输入内分别取 11 个块的配对变化中位数，再用 B 的绝对值减 A 的绝对值。下表的差和同时区间以百分点计。

    {tab("模型 尺寸|批量|K|差|下界|上界",out)}

    8 个设置中，保持签名计数时差距都在一个百分点内。允许组宽组合变化后，差距都更大。7 个设置是最宽的方案更快，ResNet 224、批量 16 相反。各组的激活、位置和权重也可能变化。

    本页合并 18 批新输入，取第 2 和 17 个有序值。要求不同进程的新批次独立且具有相同中位数，属于额外的同时检验。原分析分别检验三个进程。两者共用原始计时，均涉及同一个 PR。
    ""","ROLLOUT.md FACTOR_CONTROLS.md factor_controls_inputs factor_controls_deployments rollout_decisions",kind="dense")
