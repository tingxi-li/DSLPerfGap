"""Forward cases across row layout, workload size and an activation switch."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import list_figure as fig
from book import Book,ROOT,TABLES,rows,one,fmt,pct,tab,figure
from typeset import render

MD=ROOT/"analysis/merge_sparse_zh.md"
PDF=ROOT/"work/sparse-study.pdf"
ICON={"gain":"↓","loss":"↑","inside":"≈","open":"?","unstable":"*"}
KEY="↑ 确认增时逾 20%，↓ 确认加速逾 1.10 倍，≈ 界内，? 未定，* 旧版对照不稳。"
LAYOUT={"lengths":"算子间对齐的合成输入","lists":"真实邻接表","skew":"等长改为偏斜",
        "histogram":"偏斜只换位置","order":"重排邻接表"}


def pr(p):
    return f"[#{p}](https://github.com/pytorch/FBGEMM/pull/{p})"


def ready():
    return (TABLES/"sparse_transfer_summary.csv").exists()


def ratio(t,tag="",digits=2):
    return fmt(t[tag+"ratio"],digits)+ICON[t[tag+"label"]]


def total(g,k):
    return sum(int(x[k]) for x in g)


def basic(q):
    return tuple(sum(x["label"]==k for x in q) for k in ("loss","gain","inside","open","unstable"))


def focus(b,cover=False):
    if not ready():
        return
    fig.chart()
    bound=one("sparse_transfer_switches",sample="histogram",phase="write",joint=0)
    assert int(bound["n"])==63
    c=one("sparse_transfer_summary",sample="histogram",phase="write",outcome="on",joint=0)
    b.add("mechanism","rows-common","长度直方图相同，空行放在哪里还重要吗？",f"""
    在 FBGEMM 的 {pr(6835)} 和 {pr(6998)} 用相同的行首偏移数组，分别测试索引检查和整数归约。保持非空行、行内顺序和每 1,024 行的长度直方图，只移动空行。合并版自身的时间因位置改变而显著变化的，索引检查有 {int(c["bounds_gain"])+int(c["bounds_loss"])}/63 对，归约有 {int(c["sum_gain"])+int(c["sum_loss"])}/63 对。

    {figure(fig.FIG,"上图每列代表 32 行，色块标记非空行。下图每个长度都测等长、分散、成组。纵轴用对数刻度，分母是该输入自己的父版。图示主网格，正文计数另含较小批量、32 位索引和其他偏斜度。")}

    两个算子比较的是各自的改动。索引检查需开启 V2 和额外选项，作者已讨论偏斜风险。两项同属一个项目，均不加入主样本的回归比例。
    ""","BAGS.md SEGMENTS.md SPARSE_TRANSFER.md sparse_transfer_inputs sparse_transfer_switches sparse_transfer_summary",
          kind="cover" if cover else "dense")


def authors(b):
    desc=[]
    for p in (6835,7021):
        for batch,length in ((131072,1),(131072,20),(131072,100),(15492998,1)):
            x=one("bags_public",pr=p,phase="write",batch=batch,tables=1,length=length)
            desc.append((pr(p),f"{batch:,}",length,fmt(1/float(x["reported_ratio"])),
                         fmt(1/float(x["option_ratio"])),fmt(1/float(x["ratio"]))))
    allcases=rows("bags_public",phase="write")
    assert len(allcases)==21
    a=Counter(t["option_label"] for t in allcases)
    b.add("mechanism","rows-authors","从开发者公开形状开始复测",f"""
    三项 PR 均可由默认分支的提交和源码核验。GitHub 显示关闭且没有平台合并记录，实际改动由上游另行落地。前两项改动共享一套索引检查。{pr(6835)} 在普通警告模式引入每行一个线程，{pr(7021)} 将它扩到允许末尾剩余索引的模式。

    {tab("改动|行数|平均长度|作者 H100|本机同版|本机父版",desc)}

    表中是**加速倍数**。前两列结果均以落地版关闭选项为基线，末列改用直接父提交。这里只列单表的四个形状。两张原表的 21 项在本机同版比较中，{a["gain"]} 项确认加速，{a["loss"]} 项确认变慢，{a["inside"]} 项落在界内，其余 {a["open"]+a["unstable"]} 项未定或对照不稳。

    A100 重建了公开的表数、行数、平均长度和表规模。用等长行及合法随机索引，计时包含清零警告状态。原文分别用跟踪记录和测试脚本，未公开所有原始数组。本机结果不复原 H100 的绝对时间。

    原有 V2 把一个 warp 给一行。新分支让同一个 warp 的 32 个线程分头处理 32 行。作者已经考虑长度不均。后续 {pr(7042)} 增加偏斜测试，78 份首位置集中的输入与该工具逐项一致。它只用于明确输入来源。
    ""","bags_sources.csv bags_examples.csv bags_upstream.csv bags_public bags_build.py",kind="dense")


def positions(b):
    menu=rows("bags_cells",phase="write",shape="main")
    lookup={(int(t["length"]),t["policy"]):t for t in menu}
    lengths=fig.LENGTHS
    def row(n):
        t=lookup[n,"q32g1"]
        def ratio_one(k):
            return ratio(lookup[n,k])
        return (n,"线程" if t["new"]=="thread" else "整束",ratio_one("constant"),
                *(ratio_one("q32g"+str(k)) for k in (1,4,16,32)),ratio_one("random"),ratio_one("mirror"))
    data=[row(n) for n in lengths]
    contrasts=[t for t in rows("bags_pairs",phase="write",category="histogram") if t["pr"]=="6835"]
    assert len(contrasts)==63
    b.add("mechanism","rows-position","只移动空行，优化方向会反转吗？",f"""
    {pr(6835)} 的主网格有 131,072 行，64 位索引。除了等长列，每 1,024 行固定 32 个非空行，长度为均值的 32 倍。g 表示连续几个非空行一组。随机列从每块独立抽 32 行。末列把 g=1 的非空行从每 32 行中的首行移到末行。

    {tab("均值|分派|等长|g=1|g=4|g=16|g=32|随机|移位",data,"rlrrrrrrr")}

    数字为合并版时间除以该输入父版时间。{KEY} 分派只看主机可见的平均长度、行数和对齐条件，同一行的选择保持不变。跨过均值 72 后回到整束处理一行。

    扩到 63 对不同均值、行数、索引宽度和偏斜度的放置比较。从分散到成组，{total(contrasts,"gain_loss")} 对由确认快变慢，{total(contrasts,"loss_gain")} 对由确认慢变快。两端都独立通过判据才计入。

    行间任务不均和地址序列都可能随位置改变。实验固定同一平铺数组和内存地址，没有用性能计数器区分两者。
    ""","bags_grid.csv bags_pairs.csv bags_cells bags_pairs",kind="dense")


def unused(b):
    def overview(mode,switch):
        g=rows("bags_pairs",category="unused",phase=mode,switch=switch)
        assert len(g)==39
        return ("写后" if mode=="write" else "重复","改变" if switch else "保持",len(g),total(g,"direct_loss"),
                total(g,"direct_gain"),total(g,"fixed"),total(g,"resolved"),total(g,"joint_resolved"))
    def show(n):
        t=one("bags_cells",phase="write",pr=7021,bits=64,length=n,boundary=2,policy="constant")
        v=one("bags_pairs",category="unused",phase="write",source=t["index"])
        assert v["switch"]=="1"
        return (n,t["batch"],*(ratio(v,k+"_") for k in ("direct","parent","off","thread","interaction")))
    b.add("mechanism","rows-unused","一个不参与计算的尾元素能改变多少时间？",f"""
    {pr(7021)} 允许最后一个偏移之后留有索引。为两种视图分配同一数组，所有有效索引和偏移不动。一个视图恰好到最后一行，另一个多露出一个故意越界的哨兵。两者均不报警，哨兵保持不变。**主机用数组全长选择分支。**

    {tab("准备|分支|对数|变慢|变快|两固定界内|同时满足|校正后",[overview(s,k) for s in ("write","repeat") for k in (1,0)])}

    时间比的分子是长视图。两固定界内要求固定整束和固定线程的比值区间都在 (1/1.10, 1.10) 内。“同时满足”还需正常分派时确认变快或变慢。最后一列使用更严的同时界限。下面取 64 位、处在低门槛的四种行长。

    {tab("行长|行数|正常分派|父版|固定整束|固定线程|交互",[show(n) for n in (8,16,32,64)])}

    {KEY} 交互为合并版长短比除以父版长短比，在同一个随机块中计算。

    当行长是 64 字节的倍数，令 C 等于 2,048 乘以行长除以所需 32 元素轮次的整数商。短视图在 2C 行触发线程分支，多露一个元素使整除检查失败，门槛降为 C。测试两个门槛各自的前、中、后三点。作者已注明尾元素可能改变路径。
    ""","BAGS.md bags_pairs bags_contrasts bags_effects results/bags_sections.csv",kind="dense")


def reduction(b):
    def display(t):
        return (t["dtype"],t["segments"],t["values"],t["y"],fmt(t["before"]),fmt(t["after"]),
                ratio(t),ratio(t,"alone_") if t["alone_label"] else "—")
    developer=[display(one("segments_cells",phase="write",family="test",dtype=d)) for d in ("i32","i64")]
    series=[display(one("segments_cells",phase="write",family="long",dtype="i32",segments=n,length=l))
            for n in (1,7,32) for l in (16384,262144)]
    def totals(f,s):
        q=rows("segments_cells",phase=s,family=f)
        return ("原用例" if f=="test" else "等长长段",{"write":"写后","repeat":"重复","sync":"主机"}[s],*basic(q))
    b.add("mechanism","rows-sum","独立归约实现如何处理少数长段？",f"""
    FBGEMM {pr(6998)} 报告某次数据整理跟踪中，每步归约核耗时从 1.06 降至 0.14 ms。调用次数和完整输入未公开。首两行复测 PR 的整数正确性用例，均为批量 3、7 段、其中两段空。下六行是自选等长输入。时间为写后单次图回放，单位 µs。

    {tab("数值|段数|元素|Y|父版|合并版|新/旧|固定 1/旧",developer+series)}

    旧代码每 256 个值归约一次。新代码先让线程累加，每个块做一次归约。Y 表示每段分配的块数。Y 大于 1 时输出先清零，各块原子累加。末列只让合并版每段使用一个块。{KEY}

    {tab("集合|计时|慢|快|界内|未定|不稳",[totals(k,s) for k in ("test","long") for s in ("write","repeat","sync")])}

    普通调用的主机时间包括分配、提交和结束同步。这里只测一次调用，没有重放上游整个数据整理步骤。18 项等长长段均纳入下表。
    ""","SEGMENTS.md segments_sources.csv segments_cells segments_counts",kind="dense")


def boundary(b):
    def summary(kind,switch,s):
        q=rows("segments_pairs",category=kind,phase=s,switch=switch)
        name={"cross":"多一个数","empty":"多一空段","earlier":"前一格","later":"后一格","placebo":"空段对照"}[kind]
        return (name,{"write":"写后","repeat":"重复","sync":"主机"}[s],"改" if switch else "同",len(q),
                total(q,"new_loss"),total(q,"new_gain"),total(q,"resolved") if s!="sync" else "—")
    data=[summary(k,u,s) for k in ("cross","empty") for s in ("write","repeat","sync") for u in (1,0)]
    data.extend(summary(k,0,"write") for k in ("earlier","later","placebo"))
    b.add("mechanism","rows-threshold","同一个分派门槛，正反两种干预",f"""
    对 {pr(6998)} 设段数为 S。当总数由 4,097S−1 增为 4,097S 时，只给末段多一个值，平均长度的整数部分由 4,096 升至 4,097。反向实验保持 4,097S 个数不变，再加一个空段。已有输出逐一相同，新增输出为零。

    {tab("干预|准备|分派|对数|慢|快|两固定均界内且变速",data,"lllrrrr")}

    S 不超过 2,048 时整数分支分别由每段 1 块切到 2 块，或由 2 块切回 1 块。另以更大段数或浮点保持原分派。前后两格同样增加一个数，空段对照从 4,097S−1 出发。

    慢和快只比较合并版在操作前后两种输入。末列还要求同样的变动在强制每段 1 块和 2 块时都落在界内。主机计时没有强制分派。该控制不能分离清零、原子写入和并行度的贡献。
    ""","SEGMENTS.md segments_pairs segments_contrasts segments_summary results/segments_sections.csv",kind="dense")


def graphs(b):
    names={"amazon0302":"Amazon","cit-HepTh":"HepTh","web-NotreDame":"Notre Dame"}
    def entry(t):
        p=one("bags_pairs",source=t["index"],phase="write",alternative="sorted")
        v=one("sparse_transfer_inputs",bounds=t["index"],phase="write")
        q=one("segments_cells",index=v["reduction"],phase="write")
        z=one("segments_pairs",source=q["index"],phase="write",category="order",
              target=one("segments_cells",phase="write",group=q["group"],policy="sorted")["index"])
        return (names[t["graph"]],"出" if t["orientation"]=="out" else "入",t["bags"],t["peak"],t["empty"],
                ratio(t),ratio(p,"direct_"),ratio(q),ratio(z,"new_"))
    header="图|方向|行数|最长|空行|查新旧|查排序|和新旧|和排序"
    data=[entry(t) for t in rows("bags_cells",policy="id",phase="write")]
    assert len(data)==6
    def dose(phase,what):
        q=[t for t in rows("bags_cells",phase=phase,module=1) if bool(t["graph"])==what]
        return ("邻接表" if what else "合成",dict(write="索引检查",module8="检查加 8 维",module64="检查加 64 维")[phase],
                len(q),*basic(q))
    b.add("mechanism","rows-graphs","换成真实邻接表，方向是否相同？",f"""
    采用 Stanford SNAP 的 [Amazon 共购](https://snap.stanford.edu/data/amazon0302.html)、[高能物理引文](https://snap.stanford.edu/data/cit-HepTh.html)和 [Notre Dame 网页链接](https://snap.stanford.edu/data/web-NotreDame.html)。每个节点一行，保留空行、重复边和行内顺序。用同一图分别构造入邻居、出邻居。表内均用 64 位索引及写后计时。

    {tab(header,data,"llrrrrrrr")}

    查对应索引检查，和对应整数归约。新旧比在编号顺序下比较落地版和父版。排序比只看落地版，按长度排序后除以编号顺序的时间。{KEY} 这里重排了整行，索引值的内存顺序也会变。

    ### 检查后紧接一次求和池化

    {tab("输入|计时范围|配置|慢|快|界内|未定|不稳",[dose(s,f) for f in (True,False) for s in ("write","module8","module64")],"llrrrrrr")}

    同样的检查后接 FP32 EmbeddingBag，输出逐元素核验。模块的慢和快以 ±1% 为界，计时前恢复输入但不扫缓冲区。这是公开索引表和合成权重，未测整图网络、排序成本或服务延迟。
    ""","bags_graphs.csv bags_cells bags_pairs segments_cells segments_pairs sparse_transfer_inputs",kind="dense")


def transfer(b):
    def row(k,tag,joint):
        t=one("sparse_transfer_summary",sample=k,phase="write",joint=joint,outcome=tag)
        name={"b":"新输入的改动","on":"合并版输入比","int":"新旧输入交互"}[tag]
        return (LAYOUT[k],name,t["n"],t["bounds_loss"],t["sum_loss"],t["both_loss"],t["both_gain"],t["opposite"])
    def body(joint):
        keys=["b","on","int"] if not joint else ["on"]
        return tab("输入对|对比|对数|检查慢|归约慢|同慢|同快|相反",
                   [row(k,z,joint) for k in ("skew","histogram","order") for z in keys],"llrrrrrr")
    b.add("mechanism","rows-transfer","从一个实现迁移结论，需要对齐哪些数据？",f"""
    将两次改动的行偏移逐一核对，每轮 165 份数组均要求字节哈希相同。配对 63 个等长到偏斜、63 个偏斜只换位置和 12 个邻接表变序。一个算子检查索引，另一个累加有符号整数。两边的输入值、执行方式和数据地址不要求相同。

    {body(0)}

    前两列慢例分别按索引检查和整数归约统计。同慢、同快取两者交集。相反要求两边均确认且方向相反。三种对比分别计算新输入上合并版与父版的比值、合并版新输入与原输入的比值、两种实现的输入比值之比。

    ### 更严格的同时界限

    {body(1)}

    上下两表均为每次计时前写 256 MiB。第二表在每组研究内部做同时校正，保留未定及对照不稳的分母。重复输入、多个排列和计时方案都不会增加独立 PR 的数量。
    ""","SPARSE_TRANSFER.md sparse_transfer_pairs sparse_transfer_summary sparse_transfer_switches",kind="dense")


def audit(b):
    def data():
        for name,labels in (("bags",("索引检查",438)),("segments",("归约",459))):
            x=rows(name+"_records")
            observed=[t for t in x if t["run"]!="3"]
            assert all(t["valid"]=="1" for t in x)
            yield (*labels,len(x)//4,total(x,"validations"),total(observed,"samples"),
                   fmt(sum(float(t["timing_s" if name=="bags" else "wall_s"]) for t in observed),1))
    b.add("audit","rows-verify","复核路径、数值和测量范围",f"""
    **一轮无计时预检，另起三个进程实测。** 每个组和计时条件独立生成 31 个完整随机排列。每次调用先恢复共用的显存地址和内容。写后在事件前写入 256 MiB，重复则先调用同一张图。计时不含输入生成、编译、捕获和正确性校验。A100 上固定编译环境，不依赖硬件计数器。

    {tab("研究|输入|分组|输出校验|计时样本|测量段总秒数",data())}

    段总秒数为主机围住成组测量的耗时，含排队和准备。表内每个计时样本是一对事件或一次主机计时。校验包括各实现与多轮复核，不能当成独立样本。

    **防止空操作。** 索引实验额外故意写入三个有效范围内的非法索引，要求逐一清零、警告计数恰好为三，未使用的尾部保持不动。下游求和池化用可精确表示的 FP32 权重，与独立整数前缀和比较。归约用例限制部分和范围，逐项检查输出和输入保护区。

    **保留不确定性。** 先在随机块内取比值和差值。两次确认各取第 11 与 21 顺位，合并两份父版对照的最宽范围。另用第 3 与 29 顺位做同时检验。点估计取确认进程和适用对照的中位数均值。前一轮只作初筛。多重比较界限假定同一进程内各块的符号独立。

    **实现范围。** 直接编译历史函数，保持固定绑定和工具链。同一落地版只改变主机分派时，索引检查 60 个、归约 11 个 SM80 设备代码段逐字节相同。额外的跳过空段对照会改变归约设备代码，另行标注。读者可在证据包中用标准库从原始记录复核。
    ""","BAGS.md SEGMENTS.md bags_records segments_records check_bags.py check_segments.py",kind="dense")


def cases(b,cover=False):
    if ready():
        focus(b,cover)
        for part in (authors,positions,unused,reduction,boundary,graphs,transfer,audit):
            part(b)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--preview",type=Path)
    args=cli.parse_args()
    b=Book()
    cases(b,True)
    assert len(b.pages)>=9
    b.save(args.preview/MD.name if args.preview else MD)
    render(b,args.preview/PDF.name if args.preview else PDF,proof=args.preview)
