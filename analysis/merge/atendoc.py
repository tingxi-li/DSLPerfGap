"""K. ATen forward changes under a fixed modern runtime."""
from book import EXP,load,rows,one,fmt,pct,tab,yes

REPO="https://github.com/pytorch/pytorch"
TITLES={38557:"Softmax",46170:"GroupNorm",67977:"LayerNorm",70271:"掩码 Softmax",83971:"LayerNorm",
        107287:"LayerNorm",122970:"Softmax",144679:"Softmax"}


def pr(i,label=None):
    return f"[{label or '#'+str(i)}]({REPO}/pull/{i})"


def frame(b):
    flow,=load(EXP/"aten_flow.csv")
    raw=load(EXP/"aten_frame.csv")
    cases=load(EXP/"aten_grid.csv")
    assert len(raw)==198 and sum(x["action"]=="include" for x in raw)==8
    assert len(cases)==1223 and sum(int(x["public"]) for x in cases)==211
    notes={38557:"前一次投稿，计时含多步",46170:"正文，单独前向计时",67977:"给出形状，精度由我们选",
           70271:"只给批量 10，其余由我们选",83971:"移用早期 PR 的形状",107287:"正文，单独前向计时",
           122970:"正文列 10 项，另据链接补全",144679:"取自关联问题的复现代码"}
    entries=[]
    for i in TITLES:
        dev=[s for s in cases if int(s["pr"])==i and yes(s,"panel")]
        q,=[z for z in dev if yes(z,"dev")]
        m,n=int(q["m"]),int(q["n"])
        entries.append((pr(i),TITLES[i],f"{m} × {n}",q["dtype"].upper(),len(dev),notes[i]))
    b.add("changes","aten-frame","PyTorch 的 8 次优化，开发输入能还原到哪一步？",f"""
    K 组沿[固定版本的主线历史]({REPO}/commit/{flow['tip']})回溯 83,673 个提交。2020 年起按标题与 CUDA 文件取交集剩 198 个，涉及 Softmax、GroupNorm 和 LayerNorm 指定文件的有 31 个。选出 8 个进入主线、改动前后都能提取前向实现的优化，涉及 7 个提交作者标签。同一文件的不同改动可能相关。

    {tab("PR|算子|开发输入|精度|测试组|输入依据",entries,"llrcrl")}

    开发输入是我们从每组中指定的一项。GroupNorm 分 8 组。掩码 Softmax 的 640 行来自 10 × 64。测试组列为去重后的输入数。{pr(107287)} 有 102 项，去重后 100 项。{pr(122970)} 的完整菜单通过当时依赖指向的[教程](https://github.com/triton-lang/triton/blob/989adb9a29496c22a36ef82ca69cad5dad536b9c/python/tutorials/02-fused-softmax.py)还原，无法确认作者实际使用的教程版本。

    每个改动另留 16 个计费输入，共 128 个。225 个开发组输入和 870 个机制对照都不计入这 128 个。3 个独立进程各测 1,223 种配置。固定编译环境，核对独立 FP64 参考值、图回放输出、输入边界与实际启动函数。

    **证据限制。** 依据每次落地主线的提交及其第一父提交配对。连接器的合并布尔字段对这些记录均为假。历史提交可以核实代码已进入主线，无法证明当年的 CI 在相同硬件上跑过表中全部输入。
    ""","ATEN.md ATEN_EXEC.md aten_frame.csv aten_revisions.csv aten_evidence.csv aten_grid.csv",kind="dense")

def results(b):
    from book import TABLES
    if not (TABLES/"aten_summary.csv").is_file():
        return
    q=rows("aten_cells")
    assert len(q)==2446 and all(yes(t,"valid") for t in q)
    checks=rows("aten_checks")
    assert len(checks)==16434 and all(t["valid"]=="True" for t in checks)
    g=rows("aten_gates",phase="graph",gate="dev",queries="all")
    panels={t["pr"]:t for t in rows("aten_gates",phase="graph",gate="panel",queries="all")}
    assert len(g)==8 and sum(yes(t,"primary") for t in g)==7
    assert sum(yes(t,"harm") and yes(t,"primary") for t in g)==3
    assert sum(yes(t,"primary") for t in panels.values())==6
    assert sum(yes(t,"harm") and yes(t,"primary") for t in panels.values())==2
    data=[]
    for t in g:
        i=t["pr"]
        p=panels[i]
        passed=lambda x:fmt(x["speed0"],3)+(" ✓" if yes(x,"primary") else "")
        data.append((pr(i),passed(t),passed(p),fmt(p["worst0"]),t["gains"],t["harms"],t["robust_inputs"],fmt(t["worst"])))
    v=one("aten_gates",phase="graph",gate="visible",queries="all")
    assert v["examples"]=="10" and yes(v,"repeated")
    assert not yes(one("aten_gates",phase="graph",gate="weighted",queries="all"),"primary")
    b.add("changes","aten-evidence","PyTorch 的 7 项放行改动中，3 项在其他尺寸回归",f"""
    1,223 种配置全部通过数值与重放检查。下表给出图回放的首轮加速比，✓ 表示放行。整组最差值和留出最差值用新旧耗时比 r 表示。最后四列取每项相同的 16 个额外输入，未放行也展示。加速和回归均须两轮确认。

    {tab("PR|单点加速|整组加速|整组最差|加速数|回归数|严格回归|留出最差",data)}

    单点放行的 7 项中，112 个留出输入有 7 个回归，均通过多重比较、A/A 和 2 µs 限制。改成直接调用，仍有 7 个回归，其中 6 个通过严格判据。只看按落地时间每类首项，4 项放行、1 项回归。只看开发尺寸有公开依据的 4 项，3 项放行，3 项都有回归。两种限制对应不同问题。

    ### 只看正文举例可能错过测试程序覆盖的反例

    {pr(122970)} 的 10 个示例在本机加速 {fmt(v["speed0"],3)}×，最差 r 为 {fmt(v["worst0"])}。按当时教程补到 98 项，几何平均仍达 1.115×。但 4,096 行、宽 1,152 和 1,280 的两项超过回归限制，整组不放行。作者实际执行的测试集无法完全复原。

    整组门槛仍放行 {pr(46170)} 和 {pr(144679)}。它们在留出输入上分别出现 2 个回归。前者每组宽度为 448 和 496，后者为 9,215 和 9,216 列。{pr(107287)} 按 100 个不同输入或 102 次出现重算都未达标，后续只作为地址对照。
    ""","ATEN_EXEC.md aten_checks aten_gates aten_summary aten_cells",kind="dense")


def offsets(b):
    from book import TABLES
    from statistics import median
    if not (TABLES/"aten_offsets.csv").is_file():
        return
    pairs=rows("aten_offsets",phase="graph",stage="panel_offset")
    logs={(t["pr"],t["index"],t["run"]):t for t in rows("aten_records")}
    assert len(pairs)==498
    for t in pairs:
        for r in "012":
            x,y=[logs[t["pr"],t[k],r] for k in ("index","origin")]
            assert all(x[k]==y[k] for k in ("x","w","b","draw"))
    data=[]
    for pid,lay,label in [(107287,"x1","输入 +1"),(107287,"scale1","缩放 +1"),(107287,"bias1","偏置 +1"),
                          (107287,"scale4","缩放 +4"),(122970,"x1","输入 +1")]:
        g=[t for t in pairs if t["pr"]==str(pid) and t["layout"]==lay]
        amount=lambda k:sum(int(t[k]) for t in g)
        change=lambda k:fmt(median(float(t[k+"_change"]) for t in g))
        data.append((pr(pid),label,len(g),change("old"),change("new"),amount("introduced"),amount("flipped"),amount("robust")))
    flips=[t for t in pairs if yes(t,"flipped")]
    assert len(flips)==15 and all(t["pr"]=="122970" for t in flips)
    x,=[v for v in flips if v["n"]=="2176"]
    b.add("mechanism","aten-offset","内容和形状相同，起始地址能让 15 个加速变成回归",f"""
    把完全相同的连续张量放到起点相差若干元素的位置。对齐参照与偏移输入共 498 对，三轮的输入、缩放和偏置逐对核对摘要。旧端和新端两列分别表示各自偏移后相对于偏移前的耗时倍数，取每对比值的中位数。

    {tab("PR|移动对象|输入对|旧端|新端|新增回归|由快变慢|偏移后严格回归",data,"llrrrrrr")}

    ### 相同的损失，可以在相对比较中消失

    {pr(107287)} 的 100 个 LayerNorm 输入中，90 个宽度可被 4 整除。只移动一个仿射参数会让新版失去四元素向量路径，180 次里有 175 次出现回归。移动缩放参数四个元素后保持对齐。只移动输入一个元素，两端都会慢，优化前后的相对变化很小。

    在非恒定参数对照中，交叉测试两种行数、1,023 到 1,025 三种宽度和八种起点。该 PR 在 1,024 列出现 8 次回归。早期 {pr(67977)} 和 {pr(83971)} 在相同的两套 48 项对照中均未出现回归。

    ### 一个同值反转

    {pr(122970)} 的 4,096 × 2,176 FP32 Softmax 从通用到共享内存路径，r 为 {fmt(x["origin_ratio"],3)}。输入移动一个元素后两端都走通用路径。旧端耗时 {pct(x["old_change"])}，新端 {pct(x["new_change"])}，r 为 {fmt(x["ratio"],3)}。路径名称相同仍可能有不同线程数和指令。
    ""","ATEN_EXEC.md aten_offsets aten_nodes aten_records aten_cells",kind="dense")

def budgets(b):
    from book import TABLES
    if not (TABLES/"budget_results.csv").is_file():
        return
    t="budget_results"
    keys=["minimum","maximum","extremes","boundary","path","uniform"]
    names=["最小优先","最大优先","两端交替","边界优先","路径优先","均匀随机"]
    listing=[]
    def count(v):
        return fmt(v,0 if float(v).is_integer() else 3)
    for key,name in zip(keys,names,strict=True):
        records=[one(t,subset="later",budget=k,policy=key) for k in (1,2,3,5)]
        u=records[1]
        assert all(int(v["harm"])==7 and int(v["n"])==26 for v in records)
        listing.append((name,*(count(v["located"]) for v in records),count(u["hit"]),count(u["not_selected"]),
                        fmt(u["seconds"],2)))
    fixed=rows(t,subset="later")
    assert {float(v["adjusted"]) for v in fixed if v["adjusted"]}=={1.0}
    x=one(t,subset="later",budget=2,policy="uniform")
    assert x["lo_count"]=="0" and x["hi_count"]=="4"
    for policy in ("minimum","maximum","extremes","boundary","path"):
        u=one(t,subset="later",budget=2,policy=policy)
        assert float(u["stopped"])==float(u["not_screened"])==0
    b.add("testing","holdout-prs","每项补测两个输入，五个固定顺序最多定位一个回归",f"""
    I–K 的 37 项改动按各自预先指定的单点条件放行 26 项，其中 7 项有回归。每项恰有 16 个留出输入。先用首轮报警，再检查首次报警的输入本身能否确认。前三个项目的计时路径依次为直接调用、图、图。固定规则沿用 A–F，没有再挑边界。

    {tab("顺序|测 1 项|测 2 项|测 3 项|测 5 项|报对 PR|没选到|初筛秒数",listing)}

    前四列为定位的回归 PR 数。后三列固定预算为 2。报对 PR 允许在同一 PR 的其他输入上确认。没选到指即使不中途停止，给定名额里也不含确认回归的输入。初筛秒数合计 26 个 PR 首报即停的实测成本。随机一行是无放回抽样的期望。

    ### 大部分漏检在跑之前就已决定

    预算为 2 时，固定规则漏掉的 6 到 7 项全都没选中。路径优先在 ONNX Runtime #4012 报警，索引 2 的两轮点估计都是 1.286，但一轮区间下界只有 1.125。索引 1 才是确认输入，前两项是索引 2 和 6。

    预算为 2 时，随机定位数的中间 95% 范围是 0 到 4。五种规则、四个预算与随机比较，20 个单侧尾概率校正后都达到 1。这里只能比较这份固定清单上的顺序，证据不支持一般优越性，也不能证明顺序等效。
    ""","BUDGET_PORTABILITY.md budget_replayed budget_results ort_cells budget_subjects",kind="dense")
    lines=[]
    for v in rows("budget_transfer",split="later",target="IJK"):
        lines.append((v["budget"],names[keys.index(v["policy"])],count(v["source_located"]),
                      fmt(v["source_random"],3),count(v["located"]),fmt(v["random"],3),
                      fmt(v["difference"],3,signed=True)))
    extra=[]
    for group,name in (("later_public","公开尺寸"),("later_panel","公开且整组通过"),("later_other","其他依据"),
                       ("later_direct","统一直接调用"),("later_without_I","去掉 llama.cpp"),
                       ("later_without_J","去掉 ONNX Runtime"),("later_without_K","去掉 PyTorch")):
        v=one(t,subset=group,policy="minimum",budget=2)
        extra.append((name,v["n"],v["harm"],count(v["located"]),fmt(v["uniform"],3)))
    b.add("testing","holdout-transfer","在 A–F 上选顺序，迁移到三个新仓库",f"""
    只用去重后的 A–F，按定位数、未确认报警、测试次数和耗时选顺序。A–F 有 86 项放行、8 项回归。I–K 有 26 项放行、7 项回归，新旧仓库无重叠。I 和 J 已有测量时才设计这项综合分析，K 的计时在规则固定之后进行。

    {tab("每项名额|入选规则|早期定位|早期随机|后期定位|后期随机|后期差值",lines)}

    第五个名额对应的规则就是随机。预算 2 时，最小优先在 A–F 超过随机期望约 0.34 项，移到 I–K 后少约 0.88 项。仅看后来计时的 PyTorch，3 项回归均未定位，随机期望为 0.833。

    ### 输入来源和计时路径改变，会扭转这一结果吗？

    {tab("两项预算|放行|回归|最小优先定位|随机定位期望",extra)}

    单项序列可以获益或失利。再把全部 12 个仓库轮流留出，每次只从其他仓库选择一次顺序，预算为 2 时共定位 1.94 项，统一随机期望为 4.53 项。其中 9 次选择了随机。测试规则和独立证据的单位都需要明确。
    ""","BUDGET_PORTABILITY.md budget_transfer budget_outside budget_results",kind="dense")
