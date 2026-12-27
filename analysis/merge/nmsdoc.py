"""How a historical change in suppression or dispatch reaches an object detector."""
from book import EXP, TABLES, figure, fmt, load, one, rows, tab, yes
from figures import BLUE, GBG, GREY, INK, LINE, PALE, PAPER, RBG, RUST, TEAL, Canvas

STATUS = {"loss":"↑", "gain":"↓", "open":"?", "unstable":"~", "inactive":"·",
          "bounded":"≈", "invalid":"×"}
MARKS = "↑ 慢逾 20%，↓ 加速至少 1.10×，? 未定，· 路径没变，~ 重复基线不稳，× 数值未过。"
DESC = {1704:"上三角与乘法", 3426:"引入 1k 分支", 4990:"1k 调至 5k",
        8766:"转至 GPU 筛选", 8925:"5k 调至 25k"}
GEO = {"same":"重叠","groups":"16 组","disjoint":"分离"}


def link(n):
    return f"[#{n}](https://github.com/pytorch/vision/pull/{n})"


def setup(b):
    evidence = load(EXP/"nms_revisions.csv")
    assert [int(t["pr"]) for t in evidence] == list(DESC)
    history = [(link(int(t["pr"])),t["merged"][:10],t["old"][:7],t["new"][:7],
                DESC[int(t["pr"])]) for t in evidence]
    b.add("changes","nms-history","同一段检测代码，五次合入分别改了什么？",f"""
    Torchvision 用非极大值抑制（NMS）去掉重复候选框。先按置信度降序排列。保留最高分框，再跳过与它交并比过高的框，依次处理剩余项。这里的五次改动共用实现，作为一条历史单列，不进入 174 项主样本。

    {tab("PR|合入日期|父提交|合入提交|变化",history,"lllll")}

    **普通 NMS。** {link(1704)} 跳过下三角的线程块，改用乘法比较重叠率。{link(8766)} 保留重叠掩码的计算，把接下来的筛选从 CPU 移到 GPU。前者曾用 20 个没有公开的输入。后者有[审阅者的前后对照]({evidence[3]["evidence"]})。

    **分类别 NMS。** 不同类别的框互不抑制。一种办法给各类坐标加不同偏移，只做一次 NMS。另一种办法逐类调用。{link(3426)} 在框数较多时选择后者。{link(4990)} 和 {link(8925)} 先后提高了切换门槛。源码判断四个坐标的元素总数，折算成框数分别是 1,000、5,000 和 25,000。恰好等于门槛时仍走单次路径。

    **证据边界。** 后三次分派改动涉及内存、时间和[类别数的取舍]({evidence[1]["evidence"]})。#8925 给出强制运行两条路径的时间，只有实际分支变化时才能归给新门槛。固定当前环境编译历史 CUDA 源码，适配旧接口，保留当时的 Python 分支。只看 eager 推理。

    **如何比较。** 公开输入 21 种，普通输入 48 种，分类别输入 168 种。打乱顺序，三进程独立换种子，首轮筛选，后两轮各 31 组配对，两个旧版副本均须通过。整次调用用同步墙钟，保留 CPU 筛选和等待。掩码片段另用设备计时。
    ""","NMS.md nms_revisions.csv nms_public.csv nms_inputs nms_arms",kind="dense")


def number(ratio, label):
    v = float(ratio)
    return fmt(v,3 if v<.1 else 2)+STATUS[label]


def shown(t):
    return number(t["ratio"], t["decision"])


def hist(t):
    return fmt(t["public_ratio"],3)+" / "+fmt(t["history_median"],3)


def pub(b):
    panel = rows("nms_public_comparison")
    assert len(panel)==21
    ordinary = sorted([t for t in panel if t["pr"]=="8766"],key=lambda t:int(t["n"]))
    by = {(int(t["n"]),int(t["classes"])):t for t in panel if t["pr"]=="8925"}
    entries = [(f'{int(t["n"]):,}',t["kept_max"],hist(t),number(t["actual_ratio"],t["decision"])) for t in ordinary]
    paths = []
    for n in sorted({n for n,c in by}):
        pair = []
        for c in (10,80):
            t = by[n,c]
            pair.extend((hist(t),number(t["actual_ratio"],t["decision"])))
        paths.append((f"{n:,}",*pair))
    assert all(yes(t,"active")== (5000 < n <= 25000) for (n,_),t in by.items())
    same = sum(yes(t,"same_faster_arm") for t in panel)
    valid = sum(yes(t,"valid") for t in panel)
    b.add("changes","nms-public","比较两个算法时，PR 真的切换算法了吗？",f"""
    按公开生成器重建 FP32 框，左上落在 [0,1)，右下落在 [10,11)，交并比门槛 0.7。框高度重叠，分数与类别随机。分开看公开表中的两条路径与整次 PR。以下均为分子耗时除以分母耗时，越小越好。

    **{link(8766)}　GPU 筛选 / CPU 筛选。** 中列给每种输入在三轮中最多保留多少框。两条路径就是改动前后。

    {tab("输入框|保留框|公开 / A100 复测|配对测 PR",entries)}

    **{link(8925)}　单次 / 逐类。** 10 和 80 是抽样的类别总数。各列先按公开方法复测，再直接测真实分支的新旧版本。

    {tab("框数|10 类 公开 / 复测|PR|80 类 公开 / 复测|PR",paths)}

    {MARKS} #8925 两档类别数下的实际切换都只在 10,000 与 20,000 框。其余数字说明两种算法的取舍，不能拿来计算这次 PR 的收益。

    复测沿用一次预热和 30 次同步墙钟，三进程取比值中位数。种子未公开，每对共用输入。{same}/21 格三次都选出公开表中更快的一边，{valid}/21 格复测通过精确检查。最后的 PR 列另用打乱次序的配对计时。
    ""","NMS.md nms_replay nms_public_comparison nms_effects",kind="dense")


def ready():
    return (TABLES/"nms_summary.csv").is_file()


def study(b):
    if not ready():
        return
    setup(b)
    pub(b)
    controls(b)
    grid(b)
    edge(b)
    native(b)

# Columns follow actual counts. Equal width is deliberate around the discontinuities.
SIZES = (999,1000,1001,4999,5000,5001,8192,16384,20000,24999,25000,25001)
BINS = ("−1","1k","+1","−1","5k","+1","8k","16k","20k","−1","25k","+1")
LEVELS = ((1,"even"),(2,"even"),(4,"even"),(10,"even"),(80,"even"),(10,"skew"),(80,"skew"))
BATCH = (3426,4990,8766,8925)
PAIRS = (("same","完全重叠"),("disjoint","完全分离"))


def symbol(c,x,y,t,w=24,h=16):
    label = t["decision"]
    bg,fg = {"loss":(RBG,RUST), "gain":(GBG,TEAL), "inactive":(PALE,GREY)}.get(label,(PAPER,INK))
    c.rect(x,y,w-1,h-1,bg)
    c.mid(x+w/2,y+h-3,STATUS[label],h-2,fg,700 if label in ("loss","gain") else 400)


def matrix():
    data = [r for r in rows("nms_effects",panel="batched") if r["name"].startswith("p")]
    lookup = {(int(r["pr"]),r["geometry"],r["distribution"],int(r["n"]),int(r["classes"])):r for r in data}
    assert len(lookup)==len(data)==168*4
    c = Canvas("nms-grid","同一组框跨四次修改的结果，按类别数和框位置分列",630)
    for j,(_,head) in enumerate(PAIRS):
        c.mid(298+j*319,19,head,17,INK,700)
        for i,t in enumerate(BINS):
            c.mid(155+i*26+j*319,45,t,14,BLUE if i in (1,4,10) else GREY,700)
    for k,n in enumerate(BATCH):
        y0=54+k*144
        c.text(2,y0+53,f"#{n}",17,INK,700)
        c.text(2,y0+76,("引入逐类","推至 5k","改筛选","推至 25k")[k],14,GREY)
        for i,(cl,dist) in enumerate(LEVELS):
            y=y0+i*19+(3 if i>4 else 0)
            c.end(133,y+14,str(cl)+" 类"+("偏" if dist=="skew" else ""),14,INK)
            for j,(g,_) in enumerate(PAIRS):
                for ii,size in enumerate(SIZES):
                    symbol(c,142+26*ii+j*319,y,lookup[n,g,dist,size,cl],26,19)
        if k<3:
            c.line(3,y0+139,769,y0+139,LINE)
    return c.finish()


def grid(b):
    data = []
    for n in BATCH:
        q = one("nms_summary",panel="batched",name="p"+str(n))
        data.append((link(n),*(q[k] for k in
                "switches usable loss gain open invalid unstable strict_loss strict_gain".split())))
    b.add("mechanism","nms-grid","相同框数，类别和重叠程度改变优化结果",f"""
    固定分数和输入框数，分别给所有框同一位置或让它们互不相交。每组前五行各类数量近似相等。后两行约 90% 的框属于同一类，其他类别均分剩余。每格比较该 PR 与自己的父提交。

    {figure(matrix(),"−1 和 +1 表示相对所在三列中间门槛少或多一个框。8k、16k 实际为 8,192 和 16,384。")}

    {tab("PR|作用|可判|慢|快|未定|数值|不稳|严慢|严快",data)}

    {MARKS} 每行 168 格。作用指修改了执行路径或底层实现，可判再要求数值和基线通过。严慢与严快用全组比较校正后的相对门槛。
    ""","NMS.md nms_inputs nms_effects nms_summary",kind="dense")


def controls(b):
    classes = {"one":"整次","mask":"掩码","suffix":"筛选"}
    labels = {"p1704":"#1704","triangle":"仅跳块","threshold":"仅乘法","p8766":"#8766"}
    data = []
    for phase,name in (("mask","triangle"),("mask","threshold"),("mask","p1704"),("one","triangle"),
                       ("one","threshold"),("one","p1704"),("suffix","p8766"),("one","p8766")):
        t = one("nms_summary",panel="ordinary",phase=phase,name=name)
        data.append((classes[phase],labels[name],*(t[k] for k in
                 "usable loss gain open unstable strict_loss strict_gain".split())))
    focus = []
    current = rows("nms_effects",panel="ordinary")
    for n in (64,8192,32768):
        for geo in ("same","disjoint"):
            def part(p,w):
                t, = [r for r in current if r["phase"]==p and r["name"]==w and int(r["n"])==n and r["geometry"]==geo]
                return shown(t)
            focus.append((f"{n:,}",GEO[geo],part("mask","p1704"),part("one","p1704"),
                          part("suffix","p8766"),part("one","p8766")))
    b.add("mechanism","nms-components","NMS 分成计算重叠和筛选，分别测一次",f"""
    普通 NMS 没有类别分支。16 种框数分别让所有框相同、按 16 组重复、完全分离，预期保留 1、16 或全部。用独立答案核对输出顺序，再查完整调用和改动所在的片段。

    {tab("范围|修改|可判|慢|快|未定|不稳|严慢|严快",data,"llrrrrrrr")}

    **{link(1704)}。** 掩码片段在 {data[2][4]}/48 个输入上确认加速，完整调用只剩 {data[5][4]}/48。将排序后的框交给原 CUDA 函数，预先分配结果。每个线程块比较两个最多 64 框的分块。单独打开跳过下三角或改用乘法，再同时打开。核对上三角位串和下三角的哨兵值。片段用设备事件，每组 16 次。

    **{link(8766)}。** 对完全相同的重叠掩码和排序结果，调用旧版回传与 CPU 筛选，或新版 GPU 筛选。片段和完整调用都用同步墙钟。下列是新版除以旧版，不同片段的比值不可相加。

    {tab("框数|位置|1704 掩码|整次|8766 筛选|整次",focus)}

    {MARKS} 每种修改共 48 格，严慢和严快再按本组全部比较数校正。片段和完整调用的计时方式与基础开销不同。
    ""","NMS.md nms_runs nms_effects nms_summary nms_linked",kind="dense")


def detailmap():
    return {(v["name"],int(v["n"]),v["geometry"],int(v["classes"]),v["distribution"]):v
            for v in rows("nms_effects",panel="batched")}


def edge(b):
    data = detailmap()
    assert [data["p8925",20000,g,10,"even"]["strict"] for g in ("same","disjoint")]==["gain","loss"]
    pairs = []
    for name,n in (("p3426",1000),("p4990",5000),("p8925",25000)):
        for cl in (1,80):
            lower,upper = [data[name,k,"same",cl,"even"] for k in (n,n+1)]
            line = [name[1:],f"{n:,}",cl]
            for f in ("old_us","new_us"):
                line.extend(fmt(s[f],0) for s in (lower,upper))
            pairs.append((*line,shown(lower),shown(upper)))
    holds = []
    group = rows("nms_contrasts",panel="batched")
    factors = ("geometry","classes","skew","one_more")
    for n in BATCH:
        out = []
        for f in factors:
            subset = [x for x in group if x["factor"]==f and x["name"]=="p"+str(n)]
            eligible = [x for x in subset if all(x["decision_"+k] in ("gain","loss","open") for k in ("a","b"))]
            out.extend((str(sum(yes(x,"reversal") for x in eligible))+" / "+str(len(eligible)),
                        sum(yes(x,"strict_flip") for x in eligible)))
        holds.append((link(n),*out))
    b.add("mechanism","nms-edges","多一个框，旧版和新版谁先换了路径？",f"""
    先看完全重叠、均衡类别的输入。取每次改动引入的新门槛及其后一格。旧和新各列是整次耗时（µs）。右侧两列才是同一输入上的新旧比值。跨门槛比较使用相同分数排列的连续前缀。

    {tab("PR|门槛|类|旧|旧 +1|新|新 +1|比值|比值 +1",pairs)}

    {MARKS} #3426 的父提交一直使用偏移法。后两次提高门槛时，父提交在表中两种框数上都已逐类处理。超过新门槛后，两版重新合流。即使两条路径耗时悬殊，此时也不能归给改动。

    **一次只改一个因素。** 下表先给出从确认加速变成确认回归或反过来的配对数，斜线后为两端都可判的配对数。“严”再要求两端通过校正。位置指重叠与分离。类别只改类别数。偏斜只更改类内框数分布。“多一框”检查三个门槛左右各一对。

    {tab("PR|位置|严|类别|严|偏斜|严|多一框|严",holds)}

    **分配到 10 类的 20,000 个框。** 固定 #8925 的分数和类别，完全重叠时耗时比 {fmt(data["p8925",20000,"same",10,"even"]["ratio"],3)}，全部分离时 {fmt(data["p8925",20000,"disjoint",10,"even"]["ratio"],3)}。两端通过校正。同一分支内的位置变化，比越过门槛更能说明这次反转。

    反转要求同一改动两端都生效。单边切换引起的大跳变和缺少精度的配对没有计作反转。不同配对重复用到同一格，只作机制对照。
    ""","NMS.md nms_contrasts nms_effects nms_inputs",kind="dense")


def native(b):
    data = detailmap()
    view = []
    for n in (8192,20000):
        for geo in ("same","disjoint"):
            for cl in (1,10,80):
                def val(name):
                    return shown(data[name,n,geo,cl,"even"])
                view.append((f"{n:,}",GEO[geo],cl,val("host_path"),val("device_path"),
                             val("earlier"),val("p8925")))
    totals = []
    connected = rows("nms_linked",panel="batched")
    for k,label in (("forced","强制单次 / 逐类"),("dispatch","实际 25k / 5k"),
                    ("native","转至 GPU 的两条路径")):
        comp = [r for r in connected if r["contrast"]==k]
        assert len(comp)==168
        good = [t for t in comp if {t["decision_a"],t["decision_b"]}<={"loss","gain","open"}]
        totals.append((label,len(good),sum(yes(x,"reversal") for x in good),
                       sum(yes(x,"strict_flip") for x in good)))
    b.add("mechanism","nms-cross","筛选移到 GPU，原来的门槛还合适吗？",f"""
    {link(8766)} 修改筛选，接着 {link(8925)} 提高分派门槛。保持框、类别和 Python 分派固定，换回 CPU 筛选。再分别强制单次和逐类路径。每列内只有算法或门槛变动，分母与分子使用相同的筛选实现。

    {tab("框数|位置|类|强制 CPU|强制 GPU|改门槛 CPU|改门槛 GPU",view)}

    这里选两个中间规模的均衡输入，框数均在 (5,000, 25,000]。左两列是单次 / 逐类。右两列是 25k / 5k 门槛，最右是合入版本。CPU 和 GPU 专指最后的筛选。两版均在 GPU 上生成重叠掩码。{MARKS}

    {tab("168 种输入中对应的比较|两边可判|方向反转|校正后仍反转",totals)}

    前两行问换筛选实现后，哪种算法更快是否反转。末行固定算法比较 GPU / CPU 筛选，检查这一结论在单次与逐类路径间是否反转。没有换分支的实际门槛对照不计入可判。
    ""","NMS.md nms_effects nms_linked nms_arms",kind="dense")
