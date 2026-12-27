"""The focused RQ2 supplement. Reuse the archived page style, never its data paths."""
from argparse import ArgumentParser
from pathlib import Path

import charts
import verify_text
from charts import NAMES, L, G, KEYS, table, ROOT, EXPERIMENT, PLOTS
import book
from book import Book, tab

TARGET=ROOT/"analysis"/"rq2_transfer_zh.md"
PDF=ROOT/"work"/"rq2-transfer.pdf"
CHAPTERS={
    "start":("01","研究判断","RQ2   /   Transfer"),
    "sample":("02","样本与预测","Design"),
    "lane":("03","线程分工","Row assignment"),
    "blocks":("04","线程块分工","Task splitting"),
    "scope":("05","适用范围","Scope"),
    "audit":("06","证据复核","Audit"),
}
LABELS={"support":"支持","refute":"反驳","unresolved":"未决","invalid":"无效"}
PR=charts.main_panel()
PROV={x["case"]:x for x in table("scope")}
TITLE="When GPU Kernel Optimizations Regress"
SUBTITLE="RQ2    /    Which explanations transfer across implementations?"


def configure():
    book.EXP=EXPERIMENT
    book.TABLES=charts.TABLES
    book.FIGURES=PLOTS
    book.MD=TARGET
    book.TITLE=TITLE
    book.SUBTITLE=SUBTITLE
    book.CHAPTERS=CHAPTERS


def fig(s,desc):
    return f"![{desc}](transfer/figures/transfer-{s}.svg)"


def link(k):
    return f"[{NAMES[k]} #{PROV[k]['pr']}]({PROV[k]['url']})"


def filt(name,**fields):
    return [x for x in table(name) if all(str(t)==x[j] for j,t in fields.items())]


def item(name,**fields):
    hits=filt(name,**fields)
    assert len(hits)==1,(name,fields)
    return hits[0]


def ratio(row,key,places=2):
    return f"{float(row[key]):.{places}f}".replace("-","−")


def ci(row,key,places=2):
    return f"[{ratio(row,key+'_lo',places)}, {ratio(row,key+'_hi',places)}]"


def count(test,group="extra",pair="primary",method="joint",scope="evict",absolute=0):
    v=item("transfer",test=test,group=group,pair=pair,method=method,scope=scope,absolute=absolute)
    return v["support"]+"/"+v["n"]


def step(k,metric,endpoint="B"):
    tag=PR[k][endpoint.lower()] if endpoint in ("A","B") else endpoint
    return item("steps",case=k,key=tag,step=metric,scope="evict")


def linked(k,label):
    row=item("agreement",scope="evict",absolute=0,pattern="both",subset=k,endpoint=label)
    return row["matches"]+"/"+row["n"]


def validate():
    assert len(table("settings"))==342 and len(table("runs"))==44
    assert sum(int(t["samples"]) for t in table("runs"))==250914
    assert set(PR)==set(PROV)==set(NAMES)
    assert {k for k in KEYS if PR[k]["component"]!="support"}=={"ort"}
    assert [k for k in KEYS if PR[k]["reversal"]=="support"]==["ferrum","locus"]
    assert [k for k in KEYS if PR[k]["native_prediction"]=="refute"]==["ggml","ort"]
    assert [k for k in KEYS if PR[k]["native_prediction"]=="unresolved"]==["luminal","scx"]
    assert [count(t) for t in ("component","native_direction","native_prediction","reversal","specificity")]==[
        "8/9","7/9","5/9","2/9","9/9"]
    assert count("component",group="fresh")=="6/6"
    assert PR["goai"]["native_prediction"]==PR["flash"]["component"]=="support"
    assert all(x["valid"]=="1" for x in table("drift"))
    assert all(PR[k]["guard_removed"]=="support" for k in ("scx","ggml"))
    assert {(k,item("grid",case=k,scope="both",absolute=2)["reversal"]) for k in L}=={(k,"1") for k in L}
    assert all("131072" in item("grid",case=k,scope="both",absolute=2)["same_m_reversal"] for k in L)
    assert all(int(item("grid",case=k,scope="evict",absolute=0)["losses"])==0 for k in G)
    assert [linked("all",lab) for lab in ("loss","gain","other")]==["24/26","1/43","19/31"]
    assert all(float(step(k,"pack_minus_narrow_us")["joint_lo"])>0 for k in L)
    assert sum(float(step(k,"pack","primary")["joint_hi"])<1/1.1 for k in L)==2
    assert sum(int(x["checks"]) for x in table("runs"))==17194
    verify_text.check(PR, item, filt, step, linked)


def cover(b):
    lines=tab("事先写下的问题|支持|反驳|未决",[
        (text,*(item("transfer",pair="primary",scope="evict",method="joint",absolute=0,group="extra",test=field)[k]
                 for k in ("support","refute","unresolved")))
        for text,field in [("改动内部的受控分工实验是否满足主判据？","component"),
                           ("原始改动的交互是否越过预测幅度？","native_direction"),
                           ("原始改动连同端点与保护分支是否符合预期？","native_prediction")]])
    b.add("start","overview","哪一层解释能迁移到另一份实现？",f"""
    **9 项新增改动中，8 项重复了预先写下的分工效应，5 项符合对原始改动的完整预测。** 两者对应不同层次的证据。调整每行线程数或每项任务的分块数，可以改变一部分开销。原始版本还要支付归约、数据搬运或合并结果的代价，有时根本不会进入新分支。

    {lines}

    **指定负载与整份清单要分开看。** 主对照只有 FERRUM 与 Locus 两项确认了原始改动从加速到回归。查看全部已冻结负载，5 项短行改动都出现了反转，4 项分块改动都没有确认回归。后者的作用在于检验分工解释能否迁移。

    ### 对论文的建议

    把 RQ2 写成对机制适用条件的检验。先问[哪些历史改动符合预期](#history)，再看[短行的分工代价](#lanes)、[去掉共用代码后能否复现](#paths)和[为什么覆盖更多 SM 仍可能无益](#argmax)。最后回到[证据能支持多强的主张](#claims)。

    > 固定同一输入，先检验分工是否真的改变，再检验目标端是否变快。只要原始实现还有别的改动，就应把原始反转作为独立结果报告。

    本轮限 A100 推理前向。原研究的 18/125 不变。参见[样本更正](#sample)、[同输入核对](#agreement)、[复现说明](#audit)、[离线交互图](../work/rq2-transfer.html)与[英文摘要](rq2_transfer_en.md)。
    ""","PLAN.md PR_OVERLAP.md primary transfer grid",kind="cover")


def sample(b):
    names={
        "ferrum":("Softmax，最后一维","每行从一线程改成一整个线程束"),
        "luminal":("求和，动态末维","动态尺寸用 32 线程，常量另有规则"),
        "locus":("Q8_0 矩阵向量乘","每项含 32 个量化值，同时改变暂存"),
        "scx":("CSR 行归一化","平均每行不超过 8 个非零项沿用旧分工"),
        "ggml":("二维最大池化","窗口元素少于 32 个时沿用旧分工"),
        "sgl":("mHC 后混合","任务数不超过 256 时沿隐藏维拆分"),
        "ort":("末维 ArgMax","串行扫描改为协作归约，可能跨块合并"),
        "tona":("DeltaNet 状态更新","只测单步状态回放，实际最多拆成 4 块"),
        "foundry":("Top-K 候选排序","仅可选路径的排序阶段，候选数为 2,048"),
        "goai":("专家选择，取第一名","负对照。旧版已经为每行保留一个线程束"),
        "flash":("SiLU 与乘法","重测。原研究 C 组已测过同一合并提交")}
    listing=tab("上游修改|此次执行范围|和预测有关的实现选择",[(link(k),*names[k]) for k in KEYS+("goai","flash")],"lll")
    b.add("sample","sample","选了哪些实现，哪些可以算新增证据？",f"""
    从上游合并记录和已有项目历史出发，按线程或线程块分工搜索。检查 22 项后，选出 11 个仓库各一项可配对的修改。可见作者的结果、代码和注释。本轮计时前把预测与 171 个负载写入 Git。没有按本轮快慢替换样本。

    {listing}

    **更正。** 最初计划误写 11 项都未测过。第一轮筛查期间，按 PR 地址与原 174 项交叉检查，核实 FlashInfer 的合并提交重合。在确认轮开始前将它单列，其结果保留。GoAI 是旧版已预留整束的对照。其余 9 项进入迁移主表。

    每项取 Git 合并提交和第一父提交。在同一接口下重放指定前向路径。Luminal 展开上游模板，SGLang 用两版都指定的 TileLang 0.1.12 生成 CUDA。这里没有复原完整框架、应用流量或作者原机的构建选项。

    [返回结论](#overview)　[阅读判据](#rules)
    ""","screen.csv search.csv source_files.csv PR_OVERLAP.md scope",kind="dense")


def rules(b):
    b.add("sample","rules","怎样把一句调优经验变成可推翻的预测？","""
    原研究在 Repeat 与 Tile 提出两种解释，又在同一新仓库的两项 FBGEMM 修改上复核。这里沿用原来的阈值，把条件带到其他算子。先看旧版已经为任务付出什么，再判断新版还有没有可利用的并行机会。

    ### 每项改动有两条证据线

    **历史路径。** 取同一输入上新版与旧版的耗时比 r。由负载 A 变到 B，计算 I = r(B) / r(A)。I 大于 1 表示相对表现变差。即使 I 很大，两端也可能都加速。原始反转另要求一端确认加速、另一端确认回归。

    **受控干预。** 每次固定输入和输出要求，在同一受控内核上改分工。记干预后与干预前的耗时比为 R，Q = R(B) / R(A)。除了 Q 下降，还要求 R(B) 达标。这样 A 变慢就不能单独让干预过关。

    ### 在结果出来以前，先写下哪一端会改变

    | 负载 | A 到 B | 对历史路径的预测 |
    | :--- | :--- | :--- |
    | 5 项短行 | 固定 131,072 行，每行 32 项减至 1 项 | I > 1.20，A 加速。无保护时 B 回归。有保护时 B 等效，强制宽路径相对旧版和实际新版都回归。 |
    | 4 项分块 | 固定每行 8 个工作片，任务从 512 项减至 16 项 | I < 1/1.20，B 加速。SGLang 与 Tona 在 A 等效，ORT 在 A 也加速。Foundry 不要求 A 的方向。 |

    将每个计时块内的配对量先算出来，再取中位数。令 g = 1/1.10，约为 0.909。加速要求区间上界小于 g，回归要求下界大于 1.20。等效要求整段区间在 [g, 1.10] 内。

    全部条件都满足才算支持。任一区间完全落在不满足的一侧，整组即记反驳。其余判为未决。干预未生效或基准不稳则单列无效。未达指定幅度也可能有更小的同向效应。

    [上一页](#sample)　[历史路径结果](#history)　[统计区间与运行环境](#audit)
    ""","PLAN.md DECISIONS.md pairs.csv ../merge/MAPPING.md",kind="dense")


def history(b):
    b.add("sample","history","真实代码改动的表现能预测到哪一步？",f"""
    **7/9 项的交互达到预测幅度。** 其中 5 项还满足所有端点预测。指定端点上，FERRUM 的新旧耗时比由 0.246 升至 5.889，Locus 由 0.484 升至 5.400，均从加速转为回归。

    {fig("native","蓝点为 A，橙点为 B。横轴为对数刻度，越靠左越快。短线为同时区间包络。右列 I 在各计时块内先相除，不能直接用表中取整后的两个数还原。")}

    **两项未决。** Luminal 的 B 慢至 4.56 倍，但 A 区间为 {ci(PR['luminal'],'native_A',3)}，上界略高于 0.909。scx 的短行执行相同代码，耗时比为 1.000，区间 {ci(PR['scx'],'native_B',3)} 仍未完全落入等效范围。两者均保留为未决。

    **两项反证。** llama.cpp 在 32 项时已轻微变慢，A 加速的预测落空。ORT 两端都加速，B 的相对收益反而较小，I 达到 1.78。[分块实验](#argmax)可以解释为什么不能直接从交互推断收益。

    [定义与判据](#rules)　[短行干预](#lanes)　[分块干预](#blocks)
    ""","primary effects launches",kind="dense")


def lanes(b):
    data=tab("实现|B 的 W32/W1|B 的 W4/W32|W32/W1 的 I|W4/W32 的 Q",
             [(NAMES[k],*(ratio(PR[k],x,3) for x in ("wide_B","recover_B","wide_I","Q"))) for k in L])
    b.add("lane","lanes","把一个线程束分给一行，短行会浪费什么？",f"""
    **如果旧版能在同一线程束里处理多行，新版可能为此付出代价。** 控制实验让每个实现都用 512 个块，每块 256 个线程。W4 每行分 4 个线程，同一束能处理 8 行。P4 也只分 4 个线程做归约，但为每行保留整束。

    {fig("lanes","每格代表一个线程。深绿色表示在 B 实际进入工作循环。蓝灰色线程被分到该行但没有对应元素，浅灰色位置留空。Q8_0 数的是点积组，不含协作搬运。")}

    {data}

    **五项均通过原有四条预测。** 表中四列分别要求大于 1.20、小于 0.909、大于 1.20、小于 0.909。独立探针还确认 A 和 B 都有 512 个块工作。在 B 从 W32 改为 W4，进入工作循环的线程比例由 1/32 升到 1/4，W1 则全部进入。

    [同宽度对照](#packing)　[这些效应如何对应历史慢点](#agreement)
    ""","primary probes visits lane.py",kind="dense")


def packing(b):
    rows=[]
    for k in L:
        r=PR[k]
        rows.append((NAMES[k],ratio(step(k,"narrow_us"),"mean",1),ratio(step(k,"pack_us"),"mean",1),
                     ratio(r,"pack4_B",3),ratio(r,"pack1_B",3),ratio(step(k,"pack","primary"),"mean",3)))
    tb=tab("实现|缩窄节省 µs|打包节省 µs|W4/P4|W1/P1|打包的 Q",rows)
    b.add("lane","packing","慢点上省下的时间，能解释两端差异吗？",f"""
    只比较 W4 和 W32，归约步骤与同束内可同时处理的行数都在变化。加入 P4 后，可以在每行仍只用 4 个线程的条件下单独改变预留位置。每种实现都复用自己的工作循环、行地址和固定输入。

    ### 先看每行只有一项的 B

    从 W32 到 P4，先减少每行参与计算的线程数。从 P4 到 W4，才让同一束处理更多行。正数为节省，负数为增时。两步节省与总节省分别取配对中位数，取整后的数值不能直接相加。

    {tb}

    **同宽度对照在 5 项上都成立。** W4/P4 在 0.193–0.289 之间，W1/P1 也都小于 0.24。按上述路径事后拆开，5 项中第二步节省都大于第一步。Locus 仅缩窄反而多花 9.2 µs，随后打包才节省 98.3 µs。

    ### 再问打包收益是否在 B 特别大

    对每行都用 4 个线程，令打包的 Q 为 W4/P4 在 B 与 A 的比值。**只有 Locus 和 scx 的上界低于 g。** FERRUM 与 Luminal 的区间跨 1。llama.cpp 的区间为 [1.049, 1.169]，打包在 A 反而更有利。

    逐计时块有 W4/W32 = (W4/P4) × (P4/W32)。第一步比值 P4/W32 的交互在五项中都低于 0.50。P4 会在长行上串行处理更多元素，因而可能拖慢 A。这个拆分能定位哪一步响应在变化，不能把差异全归于空闲线程。按行打包还会改变同一时刻相邻线程的地址和访存次序。

    [查看分工图](#lanes)　[对齐历史输入](#agreement)
    ""","steps evidence effects visits",kind="dense")


def agreement(b):
    groups=tab("实现|原始回归|原始加速|其余输入",[
        (NAMES.get(k,"合计"),*(linked(k,lab) for lab in ("loss","gain","other"))) for k in (*L,"all")])
    b.add("lane","agreement","受控结果能否对上真正回归的输入？",f"""
    **把清单全部展开，5 项短行改动各自都有确认加速与回归。** 固定 131,072 行就能看到反转。两种计时准备都确认相同的一快一慢，且绝对变化都超过 2 µs。它们不一定出现在预先指定的两个端点上。

    {fig("grid","每列为一种行长。青色为加速，橙色为回归，灰色为其他。黑点表示 W32 比 W1 慢逾 20%，且 W4 对 W32 加速逾 1.10 倍。蓝线表示新版仍用单线程处理一行。")}

    ### 事后把受控结果和历史标签逐项对齐

    下表汇总全部 100 个短行设置。各列为该类输入中带黑点的数量占比。同一 PR 内的输入不能算独立复现。

    {groups}

    各 PR 先求比例再等权平均，回归组为 93.3%，加速组为 3.3%。每次剔除一家仓库，两者分别为 91.7%–100% 和 0%–4.2%。删掉每项的 A、B 后是 21/23 与 1/40。以上属于事后核对，不能据此给新 PR 估计检出率。

    [为什么其余输入也有黑点](#boundaries)　[原始端点预测](#history)
    ""","grid alignment agreement effects",kind="dense")


def boundaries(b):
    b.add("lane","boundaries","同一种分工代价，为何落在不同尺寸上？","""
    **在 31 个未确认加速或回归的设置中，也有 19 个出现了上述双重信号。** 17 个来自保留旧线程路径的输入。若只看受控宽路径，就会把未执行的代价算进原始修改。

    ### 两个真实的保护条件

    | 改动 | 每行 1 项时强制宽路径 / 实际新版 | 历史新版的慢点 | 另一个快点 |
    | :--- | ---: | ---: | ---: |
    | scx | 6.75 | 9 项，2.14 倍 | 32 项，0.39 倍 |
    | llama.cpp | 6.56 | 33 项，1.64 倍 | 64 项，0.68 倍 |

    表中后两列固定 131,072 行，报告新旧耗时比。通过图节点和机器码核对，两项在每行 1 项时均保留了旧版分工和相同的设备指令。强制执行宽路径会让同一输入大幅变慢。原有保护避开了这个输入，其他尺寸依然可能有风险。

    **只看曾经参与的线程数也会误判。** llama.cpp 的窗口从 32 项增到 33 项，两端每个线程都进入过循环。在受控 W32 中，后一端每束有 31 个线程各处理 1 项，仅 1 个线程处理第 2 项。按实际循环访问数计算，两轮可分配的 64 个位置中只有 33 个有数据。该值描述工作分布，不能当成硬件利用率。历史旧版从 55.30 降到 43.01 µs，新版从 60.42 升到 70.66 µs，两边都贡献了差异。

    ### 三个无法由这组信号还原的端点

    - Locus 在 131,072 与 262,144 行、每行 4 组时，历史比值分别为 1.35 与 1.37。W32/W1 却是 0.935 与 0.919。统一分工的循环沿用新版暂存，不能复原旧版标量读法。
    - llama.cpp 在 262,144 行、每行 32 项时，历史比值仅 0.72，W32/W1 却达 1.47。受控内核的循环、分支和网格与历史专用路径不同。两套实现的耗时不能互换。

    [回看清单](#agreement)　[去掉共用控制代码](#paths)
    ""","alignment visits launches results/build/sections.csv",kind="dense")


def paths(b):
    rows=[]
    for k in L:
        p=item("wide_paths",case=k,scope="evict")
        rows.append((NAMES[k],"直接进入" if int(p["b_same_as_landing"]) else "绕过保护",
                     ratio(p,"a",3),ratio(p,"b",3),ratio(p,"I",2),ratio(p,"I_lo",2),LABELS[p["conjunction"]]))
    tb=tab("实现|B 的宽路径|A 比值|B 比值|交互 I|I 下界|三项预测",rows)
    b.add("lane","paths","去掉共用分工代码，短行代价还在吗？",f"""
    五项受控实验共用一段分配行号的循环。为排除结果只出在这段代码上，计划还要求直接运行**各项目自己的宽路径**，分别与各自父版本比较。它们使用上游的归约、访存和启动配置。五个内核的设备代码哈希彼此不同，也不同于对应的 W32。

    {tb}

    **五项各自的宽路径都在 B 回归且交互达标，三项还在 A 加速。** 两种计时准备下，B 的比值下界均超过 4.3，I 的下界均高于 1.20。以主口径看，Luminal 的 A 加速未决，llama.cpp 的 A 加速被反驳。单独捕获的同一宽路径可以有小幅计时差。

    在 B，五个父版本和五个宽路径都访问过全部 108 个 SM。宽路径启动 16,384 或 32,768 个块，进入工作循环的线程占 1/32。即便没有共用的 512 块循环也能看到损失。上游宽路径同时改变了归约等细节，无法仅靠此对照分离各项成本。

    ### 保护条件实际挡住了多大损失？

    事后检查 scx 和 llama.cpp 的 21 个绕开宽路径的输入。[双重信号](#agreement)出现在其中 17 个。固定输入绕过保护，17 个全部相对实际新版确认回归，主口径耗时比为 1.61–31.17。两种准备的配对增时下界都超过 21 µs。去掉两项预定 B，仍是 15/15。

    另外 4 个仅有 4,096 行。主口径均未决，立即复用时其中一个确认回归。五项的其余 79 个输入本就走宽路径，重复捕获在主口径下有 69 个等效、10 个未决。21 个受保护的输入只来自两项改动，这组核对不能给新项目估计覆盖率。

    [对照原始反转](#history)　[转到分块验证](#blocks)
    ""","wide_paths guard_paths launches effects paths.py lane.py",kind="dense")


def blocks(b):
    b.add("blocks","blocks","增加可并行工作的块，能救回小批量吗？",f"""
    分块组每个任务有 8 个工作片。A 有 512 项任务，B 有 16 项。Y1 与 Y8 分别让 1 个或 8 个线程块处理一项任务。空块对照也启动 8 个块，但只让 1 个工作。三者在每个输入上执行同一份已编译的受控内核。

    {fig("controls","左列为固定 B 后的干预耗时比 R，右列为 Q = R(B) / R(A)。短行用 W4/W32，分块用 Y8/Y1。须同时低于虚线，每组还有其他配套要求。ORT 只看右图会得到相反判断。")}

    **目标在四个新增分块实现中都按预测改变。** 在 B，Y1 与空块对照各有 16 个工作块，均访问 16 个不同的 SM。Y8 有 128 个工作块，访问了全部 108 个 SM。A 的 Y1 与 Y8 均已覆盖 108 个 SM。这里计数的是整次执行中到过哪些 SM。

    要支持分块预测，Y8 在 B 还必须比空块对照快逾 1.10 倍。SGLang、Tona 和 Foundry 通过全部要求，相对 Y1 分别节省 4.61、6.14 与 201.73 µs。ORT 的区间排除了预期幅度。[查看反例](#argmax)　[查看完整曲线](#scale)
    ""","primary placement probes steps",kind="dense")


def argmax(b):
    table1=tab("受控实现|先从 1 拆成 2|再从 2 拆成 8|总计节省 µs",[
        (NAMES[k],*(ratio(step(k,x),"mean",2) for x in ("first_us","further_us","total_us"))) for k in G])
    b.add("blocks","argmax","ORT 反例说明，比较交互还少了一步",f"""
    **如果只检验 Q，四项都会通过。** ORT 的 Q 为 0.757，区间为 {ci(PR['ort'],'Q',3)}，相对改善非常明确。把两个端点拆开后，这个结果的来源就不同了。

    | ArgMax | Y1 耗时 | Y8 耗时 | Y8/Y1 的配对区间 | 配对增时 |
    | :--- | ---: | ---: | ---: | ---: |
    | A，512 行 | 27.65 µs | 35.84 µs | [1.259, 1.385] | +8.19 µs |
    | B，16 行 | 14.34 µs | 13.82 µs | [0.929, 1.077] | 0.00 µs |

    每行 8,192 个 FP32 元素。两列绝对时间各自取中位数，配对增时先在块内相减。**A 明显变慢，B 相对 Y1 及空块对照均未达到 1.10 倍加速。** 跨 SM 的覆盖确实扩大了，但小批量没有得到预测的收益。

    ### 事后沿着拆分步骤看 B，正值为节省

    {table1}

    ORT 的首次拆分同时引入暂存、计数清零、跨块同步和最终合并。1 到 2 块的配对节省区间为 [−3.07, −1.02] µs。已经支付这些成本后，2 到 8 块反而节省 [1.02, 3.07] µs。两步的中位数不必加成总中位数。这里不能进一步把损失分到每条指令。

    ### 回到原始 PR，不能把 Y1 当作父提交

    父提交每行用一个线程，改动后使用协作归约。历史 A、B 的新旧耗时比分别为 0.016、0.028，两端都加速。只看新版会漏掉旧版在 A 到 B 之间的降幅。旧版耗时降到 A 的 28.6%，新版降到 50.9%，相对加速随之缩小。

    [返回受控对比](#blocks)　[拆分的有效范围](#scale)
    ""","steps settings effects results/build/sections.csv split.py",kind="dense")


def scale(b):
    b.add("blocks","scale","换一批任务数，空块对照还可靠吗？",f"""
    **必须保留真正的单块基线。** 主检验 B 的 16 项任务上，四项的空块对照与 Y1 耗时比均为 1.000，区间也满足等效要求。但换到中间规模，空块可能让原有工作块落到更少的 SM 上。

    {fig("scale","横轴等距列出 8 种任务数，粗体为主端点。纵轴为相对 Y1 的配对耗时比，采用对数刻度。绿色为 Y8，灰色为空块对照，短线为区间包络。图中只放四项新增改动。")}

    ### 固定 64 项任务，只多启动空块

    Foundry 中，两种设置都有 64 个工作块。Y1 的工作块在两轮探针里均访问 64 个 SM，空块对照只访问 43 和 44 个。后者耗时比为 2.697，区间 [1.841, 2.701]。立即复用时仍为 2.72 左右。若只拿这个变慢的对照算加速，就会高估拆分的收益。

    **覆盖变化也不保证能预测幅度。** Tona 的工作块从 64 个 SM 集中到 32 个，配对比值仅为 1.06，区间为 [1.000, 1.118]。探针和计时分开执行。这两组数据只能表明覆盖和耗时可以同时改变，不能据此认定工作块排布是唯一原因。

    [查看主端点](#blocks)　[检查其他对照](#sensitivity)
    ""","settings placement probes effects",kind="dense")


def sensitivity(b):
    panels=[("短行，固定总项数","equal_work"),("短行，行数翻倍","double_rows"),
            ("短行，从 64 项到 4 项","interior"),("短行，仅 4,096 行","few_rows"),
            ("分块，固定总工作量","fixed_work"),("分块，每行固定 128 片","fixed_steps")]
    rows=[]
    for name,key in panels:
        v=item("transfer",pair=key,scope="evict",method="joint",absolute=0,group="extra",test="component")
        rows.append((name,f"{v['support']}/{v['n']}",v["refute"],v["unresolved"],count("reversal",pair=key)))
    tb=tab("次要负载对|分工预测支持|反驳|未决|历史反转",rows)
    b.add("scope","sensitivity","相同的效应在什么范围内还成立？",f"""
    选择次要负载对时已知代码和测试维度，尚未测量本轮耗时。下表把主对照的计时条件搬到其他规模。每行重复使用同一批实现。原先声称成立的条件发生变化时，表中结果用于描述边界。

    {tb}

    **固定总量与避开极端尺寸。** 短行组将 131,072 行、每行 32 项换成 4,194,304 行、每行 1 项，总项数相同。五项的受控效应都成立。把长度换到 64 与 4，仍有四项成立。Locus 在每行 4 组时 W32/W1 为 0.935，未出现指定的损失。

    **两个约束会相互影响。** 只有 4,096 行时，W1 只有 16 个块进入工作循环，W4 有 64 个，W32 仍有 512 个。减少每行线程数，同时也减少了能独立工作的块数。原先 W1 也有足够多行可打包的条件已改变。此处没有把 4 项未决都记为反例。

    ### 回到早期 Tile 与分段求和的对照

    仅 SGLang 和 ORT 的新增实现还能运行更长的行。固定总工作片数时，A 为 256 项任务、每项 32 片，B 为 4 项任务、每项 2,048 片。固定长度时，每项均为 128 片。两组均从 2 块拆成 32 块，用只有 2 块工作的同规模网格作对照。

    ORT 在 B 的耗时比分别为 0.103 与 0.302，都明显加速。比较主检验时，任务数、行长和拆分范围都变了，且 2 块时已经存在合并成本。不能把结果归结为某个单一尺寸阈值。FlashInfer 的重测也通过这两组要求，单列在明细中。

    [核对剔除结果](#robustness)　[回到开头](#overview)
    ""","transfer evidence pairs.csv visits placement",kind="dense")


def robustness(b):
    groups=[("含重测的原计划","planned"),("仅新增 PR","extra"),("删掉所有旧仓库","fresh"),
            ("删掉 SGLang","without_sgl"),("删掉两个局部阶段","omit_two_stages"),
            ("新仓库且删掉两个局部阶段","fresh_omit_two_stages")]
    tb=tab("筛选口径|受控预测|历史交互|历史完整预测|历史反转",[
        (desc,*(count(name,group=k) for name in ("component","native_direction","native_prediction","reversal")))
        for desc,k in groups])
    b.add("scope","robustness","剔除已有仓库和局部阶段后，还剩多少证据？",f"""
    **跨仓库最强的证据来自短行。** 原 174 项和早期四例涉及的仓库全部剔除后，短行 4 项、分块 2 项都通过受控检验。两项分块分别只覆盖 DeltaNet 状态更新和 Top-K 候选排序。再把这两项拿掉，就只剩 4 项短行。

    {tb}

    主表逐一去掉一个新增仓库，受控支持数在 7/8 到 8/8 之间。短行组单独剔除一家仍为 4/4，分块组为 2/3 至 3/3。只看与稠密标量归约不同的 CSR 归一化和量化矩阵向量乘，两项也都通过短行控制。这些子组没有给研究增加独立样本。

    ### 两项有关特异性的对照

    - **负载轴。** 受控干预的对数交互绝对值在主端点都大于对照。短行对照固定 1 或 32 项，只把行数翻倍。分块对照从 1,024 项减到 512 项，两个网格均已很大。9/9 项都通过，连没有得到预期收益的 ORT 也通过。该检查只回答相对响应有多大。
    - **旧版分工。** GoAI 的旧版把每行放在独立的 32 线程块里，只有一个线程做选择。旧版没有把其他行打包进来。B 的原始比值为 1.017，区间 [1.008, 1.025]，排除了超过 20% 的回归。一个负对照不足以保证所有此类修改都能安全合并。

    旧仓库剔除、逐一剔除与主对照在计划内。去掉两个阶段、单看两项非稠密标量归约和分步比较属于事后敏感性分析。表中历史反转是观测项，分块组并未要求反转。

    [研究主张](#claims)　[测量核对](#audit)
    ""","transfer summary scope PR_OVERLAP.md",kind="dense")


def claims(b):
    b.add("scope","claims","论文可以主张什么，哪些问题仍然开放？","""
    **建议将 RQ2 收在可复验的条件上。** 原样本说明反转存在，干预检验一个候选解释能否重复，模型实验再检验应用实际使用的路径。三个层次采用不同分母，各自承担一个结论。

    > RQ2. Which workload changes reverse the benefit of an optimization, and when do explanations based on work assignment transfer across implementations?

    ### RQ2.1　先分清触发条件与方向反转

    原主样本中，116 项有可比的单参数输入对。73 项出现明显相对变化，6 项在这种对照上确认方向反转。即便没有确认回归的 99 项可配对改动，也有 60 项表现出相对变化。解释时保留旧版和新版在两个端点的四个耗时。

    ### RQ2.2　把可重复的解释写成具体预测

    从 Repeat 和 Tile 的诊断出发，先前两项 FBGEMM 干预来自同一仓库。本轮在新增的 9 项改动中，5 项短行与 3 项分块通过共同判据。最强的证据是，同一宽度下能否把其他行放回线程束，会显著改变短行耗时。缺少独立工作块时，提高工作覆盖也可能有益，收益要扣除拆分付出的额外成本。

    ### RQ2.3　解释失败时，说明失败的是哪一步

    可复验的干预不保证原始改动反转。llama.cpp 在指定端点没有确认旧版到新版的收益，ORT 的覆盖变好也没有带来预定幅度的节省。正文保留这两例，并在同一表中给出受控预测、历史交互、历史完整预测和历史反转。

    ### 交给 RQ3 的问题

    模型究竟执行了哪条路径，哪些调用位置遇到了上述输入，调用次数能否把单点变化累积到整模？沿用原报告的 PyTorch Softmax #144679 串联三个问题。本轮新增修改没有进入模型，不能从这里的加速比推出端到端收益。

    原 18 项回归中，只有 Repeat 和 Tile 进入这两种分工实验。另 16 项缺少同一对照，不能判为机制不存在。根因分布、跨设备与未测请求仍属开放问题。[返回结论](#overview)
    ""","../merge/results/tables/rq2_dimensions.csv ../merge/results/tables/mapping_primary.csv ../merge/results/tables/rq2_inventory.csv transfer",kind="dense")


def audit(b):
    labels=[("主口径，3/29",{}),("另要求超过 2 µs",{"absolute":2}),("立即复用",{"scope":"immediate"}),
            ("10/22 顺位",{"method":"sign"}),("11/21 顺位",{"method":"ordinary"})]
    tb=tab("判据|受控预测|历史完整预测|历史反转",[
        (s,*(count(field,**changes) for field in ("component","native_prediction","reversal"))) for s,changes in labels])
    b.add("audit","audit","如何复核 250,914 次计时？",f"""
    在一台 NVIDIA A100-SXM4-40GB 上运行，108 个 SM。锁定核心频率，显存频率只能读回。66 个计时段首尾的核心与显存均为 1,215 MHz，没有其他计算进程。NVCC 12.8.93，目标 SM80，PyTorch 2.8.0+cu126。未用硬件性能计数器。

    ### 每项修改分别执行四个进程

    单独预检后，第 0 轮筛查，第 1、2 轮确认。每轮每种准备有 31 个计时块，各块包含同一 PR 的所有设置及实现，顺序随机。计一次 CUDA 图回放。主口径先写 256 MiB 无关缓冲，另用立即复用。原地更新在事件外恢复输入，必要的工作区初始化计入算子。

    估计量为两轮确认的配对中位数均值。历史比较各用两份父版本捕获，再等权汇总。区间取各进程和参照的最小下界与最大上界。每轮 31 项的第 3 和 29 顺位提供保守界限。假定同一进程内符号独立，58,840 个单侧界限连同额外分解共 68,520 个，联合错误概率上界约 1.59%。它不描述抽取项目的不确定性。

    {tb}

    1,026 项父版本重复比较中，11 项中位比超出 [1/1.05, 1.05]，配对差均约 1.024 µs，符合预定的绝对差小于 2 µs 条款。若只保留相对条件，主对照中需另去掉 FERRUM，剩下 7/8 项支持分工预测。缩小区间后，Luminal 的加速和 scx 的等效才通过。

    **归档。** 44 份逐次记录包含 17,194 次数值和缓冲区检查。独立脚本复算区间和判定。重新获取 52 份固定源码后，96 段设备代码和 22 段主机代码逐字节一致，完整动态库的哈希不同。[查阅复现说明](../experiments/transfer/README.md)　[返回结论](#overview)
    ""","runs drift tails descriptive_tails results/build/objects.csv crosscheck.py",kind="dense")


def report():
    configure()
    validate()
    charts.make()
    volume=Book()
    for section in (cover,sample,rules,history,lanes,packing,agreement,boundaries,paths,blocks,argmax,scale,
                    sensitivity,robustness,claims,audit):
        section(volume)
    return volume


def build(md=TARGET,pdf=PDF,proof=None):
    volume=report()
    volume.save(md)
    if pdf:
        import typeset
        for page in volume.pages:
            page.refs=tuple(Path(s).name for s in page.refs)
        typeset.render(volume,pdf,proof=proof)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--proof",type=Path)
    cli.add_argument("--markdown",action="store_true")
    opt=cli.parse_args()
    build(pdf=None if opt.markdown else PDF,proof=opt.proof)
