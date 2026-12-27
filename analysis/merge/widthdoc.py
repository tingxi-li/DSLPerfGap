"""Equal coverage, different summaries. Fixed I–M test menus."""
from book import TABLES, figure, fmt, one, rows, tab
from figures import BLUE, GREY, INK, LINE, RUST, TEAL, Canvas, pos


def get(k,rule="mean",scope="later",method="ordinary"):
    return one("width_summary",k=k,method=method,scope=scope,rule=rule)


def limit(k,rule="mean_guard",method="ordinary"):
    return one("width_bounds",k=k,rule=rule,method=method)


def bars():
    c=Canvas("width-misses","随机选取 1 到 16 个输入后，按平均加速放行的回归项数",238)
    c.rect(38,11,15,15,BLUE)
    c.text(63,25,"没抽到确认回归的输入",16,BLUE,700)
    c.rect(280,11,15,15,RUST)
    c.text(305,25,"抽到且报警，平均加速仍达标",16,RUST,700)
    c.end(751,25,"漏报 PR 数的期望",15,GREY)
    x=pos(1,16,59,731)
    y=pos(0,5,202,37)
    for t in range(6):
        c.line(36,y(t),755,y(t),LINE,.8 if t else 1.5)
        c.end(27,y(t)+5,str(t),14,GREY)
    for k in range(1,17):
        row=get(k)
        unseen,n=map(float,(row["unselected"],row["missed"]))
        assert not float(row["silent"]) and n<4.5
        c.rect(x(k)-15,y(unseen),30,y(0)-y(unseen),BLUE)
        c.rect(x(k)-15,y(n),30,y(unseen)-y(n),RUST)
        c.mid(x(k),225,str(k),15,GREY)
        if k in (1,2,4,8,12,16):
            c.mid(x(k),y(n)-7,fmt(n),14,INK,700)
    return c.finish()


def main(b):
    if not (TABLES/"width_bounds.csv").is_file():
        return
    data=[]
    for k in (1,2,4,8,12,16):
        x=get(k)
        y=get(k,"mean_guard")
        assert int(x["harm"])==10 and int(x["other"])==29
        data.append([str(k),*(fmt(x[t]) for t in ("unselected","visible","missed","other_blocked")),
                     fmt(y["missed"]),fmt(y["other_blocked"])])
    o=limit(16)
    assert (o["blocked"],o["cap"],o["threshold"],o["upper"])==("10.0","5","6.0","6.8")
    assert float(get(16,scope="public")["missed"])==0
    b.add("testing","width-misses","多测了十四个输入，为什么仍漏掉约四项回归？",f"""
    后批 39 个放行 PR 各有 16 个额外输入。每项均匀无放回抽 k 个，全部测完，只要求第 0 轮几何平均加速 ≥ 1.10×。当 k 从 2 增至 16，**同样约四项漏报，原因从没选到变成已经报警却被平均掉**。

    {figure(bars(),"横轴为每个 PR 补测的输入数。图中只统计有确认回归、按平均加速仍放行的 PR。两种漏报相加为柱高。")}

    {tab("补测数|未选到|已报警|漏报|误拦|加上限后漏报|加上限后误拦",data)}

    漏报以 10 个确认回归的 PR 为分母，误拦以其余 29 项为分母，指未确认回归却被拒的改动。这些改动也可能确实加速不足。每栏是枚举所有等大子集所得的 PR 数期望。加上限指同时要求每个已测输入增时不超过 20%。

    **只调平均加速门槛能否达到同一结果？** 全测时，加上限拦下 10 个回归和另外 5 项。在这 5 项的误拦预算内，事先知道全部确认结果来选一个全局平均加速门槛，最多拦下 6 个回归。允许随机混合门槛，期望上限为 6.8 个。

    这项事后分析沿用相同的首轮计时与独立确认。9 个公开报告和本机重放均达标的 PR 中，3 个回归只看 16 项平均值就能拦下。这批数据没有证明增加覆盖无效。
    ""","WIDTH.md width_summary width_bounds check_width.py",kind="dense")


def details(b):
    if not (TABLES/"width_bounds.csv").is_file():
        return
    table=[]
    for scope,label in (("I","llama.cpp"),("J","ORT"),("K","PyTorch 归一化"),
                        ("L","PyTorch 其他"),("M","LMDeploy"),("later","合计"),("public","双达标子集")):
        line=[get(k,scope=scope) for k in (2,8,16)]
        v=line[-1]
        table.append([label,v["prs"],v["harm"],*(fmt(z["missed"],3) for z in line),
                      *(fmt(z["visible"],3) for z in line)])
    trials=rows("width_pairs",method="ordinary")
    count=len(trials)
    groups=len({t["url"] for t in trials})
    cases=[]
    for v in sorted({r["pr"] for r in trials},key=int):
        subset=[r for r in trials if r["pr"]==v]
        x=max(subset,key=lambda t:float(t["cost"]))
        cases.append([f'[{v}]({x["url"]})',len(subset),x["warning"],x["extra"],fmt(x["cost"],3),
                      fmt(x["extra_cost"],3),fmt(x["pair_speed"])+"×"])
    x=one("width_pairs",method="ordinary",pr=43354,warning=7,extra=1)
    assert int(get(1)["visible_reopen_count"])==count==44
    b.add("testing","width-more","保留已报警的输入，加一项后反而能通过吗？",f"""
    从各自的 16 项中选一项，再加一项。第一个输入已报警且后来确认回归，加入第二个后，几何平均加速却达到 1.10×。**共有 {count} 个这样的有序对，来自 {groups} 个 PR。** 各列一例，先按第一个输入的新旧比从高到低，再按输入原编号取首个。

    {tab("PR|有序对|首项|增补项|首项比|增补项比|平均加速",cases)}

    PyTorch [#43354]({x["url"]}) 的两组输入均匀重复整数，输出长度 1,048,576。原长度也为 1,048,576 时，新版耗时是旧版的 {fmt(x["cost"])} 倍。再加一个原长度仅 32 的输入，比值 {fmt(x["extra_cost"],3)}，两项的几何平均加速便达到 {fmt(x["pair_speed"])}×。第一项依旧慢。

    **按组核对漏报。** 先列 k 为 2、8、16 时漏报的 PR 数期望，再列其中选到了会报警并确认的输入的 PR 数期望。所有组的漏报中，选到了确认输入、却没有任何一个确认输入在第 0 轮报警的期望数为 0。

    {tab("组别|PR|回归|漏 2|漏 8|漏 16|已有 2|已有 8|已有 16",table)}

    有序对的分母为每个 PR 的 16 × 15 种顺序，两个输入构成的集合则有 120 种。44 对除以 240 得到 0.183 项先报警又放行，除以 120 得到 0.367 项在两个测试中已报警仍放行。两个方向不可能都先报警又放行。
    ""","width_pairs width_cases width_summary workload_index WIDTH.md",kind="dense")

    data=[]
    for cut,name in (("mean_guard","均值 + 上限"),("maximum","只看上限")):
        for k in (1,2,4,8,12,16):
            q=limit(k,cut)
            data.append([name,k,*(fmt(q[t]) for t in ("other_blocked","blocked","threshold","upper")),
                         fmt(q["gap"],2,signed=True)])
    checks=[limit(k,"mean_guard","both") for k in (2,8,16)]
    effect="、".join(fmt(z["gap"]) for z in checks)
    assert all(z["harm"]=="9" for z in checks)
    b.add("testing","width-oracle","给均值门槛同样的误拦配额，上限在哪里？",f"""
    各策略看到同样的 k 个输入，逐项上限要求新旧比 ≤ 1.20，均值要求几何平均加速 ≥ 1.10×。按每行的误拦期望作上限，**另选最有利于发现回归的全局均值门槛**，包括低于 1.10× 的选择。每格为 PR 数的期望。

    {tab("判定|k|误拦上限|拦下回归|最优门槛|混合上界|差额",data)}

    差额是拦下的回归数减去混合上界。全测时，单项上限本身就能拦下全部 10 个回归和 1 个无确认的 PR。若还要求平均加速达标，另有 4 项会被拦下。**检验是否有大幅回归与要求平均收益足够，衡量不同目标。**

    将每个 PR 的每个等大子集按加速排序，同分同判。枚举截点，横轴为误拦数，纵轴为拦下的回归数。两门槛之间随机选择可达连线上的点。取所有截点的上凸包。以全测、平均加上限为例，用 1/5 的概率取 (1, 6)，4/5 取 (6, 7)，得到 (5, 6.8)。

    同时校正两轮复测且要求两个旧版基线一致，确认回归变为 9 项。在 k 为 2、8、16 时，均值加上限的差额为 {effect}。所有上界均在看过结果后计算，只约束看同一批平均值的全局门槛。没有把测量费用与只用开发输入的策略拉平。
    ""","WIDTH.md width_bounds width_summary width.py check_width.py",kind="dense")
