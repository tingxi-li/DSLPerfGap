"""Follow each reproduced loss along a scalar edit. New trials, selected PRs."""
from book import EXP, fmt, link, tab, rows, one, load, figure, yes
import figures

MAPPING=(("A",6818,"token 数"),("A",2752,"批量"),("A",1112,"组数"),("A",13321,"K"),
         ("A",16828,"查询长度"),("A",20331,"需要两项"),("B",952,"列数"),("B",12859,"归约轴或行数"),
         ("E",20331,"精度"),("E",19233,"需要两项"))
FRAMES={"A":"cohort","B":"history","E":"native"}


def grids(b):
    grid=load(EXP/"cross_design.csv")
    assert len(grid)==158 and sum(bool(x["exclusion"]) for x in grid)==6
    cells=rows("cross_cells")
    assert len(cells)==130 and sum(not x["original"] for x in cells)==93 and all(yes(x,"valid") for x in cells)
    pairs=rows("cross_pairs")
    assert len(pairs)==21 and all(yes(x,"replicated") for x in pairs)
    table=[]
    for label,n,field in MAPPING:
        key=dict(study=FRAMES[label],pr=n)
        s=one("cross_effects",**key)
        z=rows("cross_pairs",**key)
        p=[x for x in z if yes(x,"adjusted_replicated")]
        table.append((f"{label}  #{n}",s["cells"],s["novel"],f"{len(p)} / {len(z)}",
                      sum(yes(x,"adjusted_restored") for x in p),field))
    assert [v[4] for v in table]==[3,1,1,1,4,0,2,3,1,0]
    b.add("mechanism","cross","从已知回归出发，只改一个参数能恢复收益吗？",f"""
    为 A、B 放行后的每个回归输入，找同一 PR 中相差字段最少、且确认加速的输入。按固定顺序处理并列。对两端不同的参数取两种值并交叉组合。E 另列两项，包含重复的 #20331 和未放行的 #19233。总计 21 对、9 个不同 PR。这个实验在原先结果已知后设计。

    ### 用新进程重新测两端，并补齐中间组合

    {tab("来源与 PR|实测设置|其中新增|两端重现|改一项即可|改动的参数",table,"lrrrrl")}

    总共 158 个组合。GroupNorm 有 2 个通道不可整分，INT4 有 4 个超出分派范围。合法组合去重后 130 个，其中 93 个为新组合。每个设置三轮，每轮 31 对。全部通过相应数值检查。

    要求三轮在同一侧越过 1.10× 加速线或 1.20 倍耗时线。逐项区间下，21 对的两个端点全部重现。表中用更保守的界限，同时考虑 130 × 3 × 2 个尾部，取每轮第 5 和第 27 顺位。E 有两对共用的加速端未过线，其中一对的回归端也未过线。

    **在 A 和 B 中，16 对都重现，15 对从回归点改一项即可恢复加速。** 涉及 7 个 PR。这里的一项可以是一个维度或一个轴，不要求只差 1。三条请求的历史长度作为一组，始终不算单个标量。

    这是一批针对回归点的干预，不能估计抽样命中率。#6818 的结果只适用于该提取包装。#13321 只覆盖单个投影。
    ""","CROSS.md cross_design.csv cross_cells cross_pairs cross_summary cross_effects",kind="dense")
    effects=[]
    for lab,n,key,idx in (("A",6818,"num_tokens",0),("A",2752,"batch_size",9),("A",1112,"num_groups",8),
                          ("A",13321,"k",0),("A",16828,"query_1",6),("A",16828,"query_2",6),
                          ("B",952,"extent_1",9),("B",12859,"axis",9),("B",12859,"extent_0",11),
                          ("E",20331,"dtype",6)):
        x=one("cross_edges",study=FRAMES[lab],pr=n,loss=idx,from_loss=1,field=key,strict=1)
        name={"num_tokens":"token 数","batch_size":"批量","num_groups":"组数","k":"K","query_1":"第二条查询",
              "query_2":"第三条查询","extent_1":"列数","extent_0":"首维","axis":"归约轴","dtype":"精度"}[key]
        desc=(x["x"]+" → "+x["y"]).replace('"','').replace("f32","FP32").replace("f16","FP16")
        effects.append((f"{lab}  #{n}",name,desc,fmt(x["a_ratio"],3),fmt(x["b_ratio"],3)))
    q=[one("cross_cells",dataset="cohort_116",index=j) for j in range(4)]
    b.add("mechanism","cross-scalar","哪些参数可以单独改变优化方向？",f"""
    下面列出每类单参数变化的一个例子。各端显示三轮耗时比的中位数。除该参数外，其他显式设置保持不变。使用测量前指定的输入生成器，不同形状、精度与归约轴下，数据也可能变化。

    {tab("来源与 PR|参数|从回归点改到|改前 r|改后 r",effects,"lllrr")}

    同一个 #16828 回归点，第二条查询或第三条查询任改一项就能转成明显加速。#12859 在二维张量上可换轴，在三维张量上可保持轴不变，仅将首维大小翻倍。这里只能说明这些取值足以触发反转。

    ### A 中的例外，量化 #20331

    {tab("固定 4096 行|宽度 1024|宽度 4096",[(name,fmt(q[i]["ratio"],3),fmt(q[i+1]["ratio"],3))
         for name,i in (("FP32",0),("FP16",2))])}

    从左上角出发，只加宽仍回归。只换精度回到约 0.912，未达到 1 / 1.10。两项同改才明确加速。先改宽度再改精度，第二步确实形成单参数反转。这与从原点一步就能恢复收益是两个问题。

    在 E 的 Git 版中，固定 4,096 行、宽度 4,096，改变精度也能反转。宽度为 1,024 时，FP16 的 r 约 0.882，但未通过更严的同时界限。版本与重复次数都应一并保留。
    ""","cross_design.csv cross_times cross_pairs cross_edges cross_cells cross_unique",kind="dense")
    unique=rows("cross_unique")
    assert len(unique)==211 and sum(yes(x,"scalar") for x in unique)==187
    assert sum(yes(x,"strict") for x in unique)==48
    details=[]
    for lab,t in FRAMES.items():
        s=rows("cross_effects",study=t)
        column=lambda k:sum(int(r[k]) for r in s)
        details.append((lab,column("scalar"),column("flips"),column("both_original"),column("one_novel"),
                        column("both_novel"),column("faces"),column("interactions")))
    assert [x[2] for x in details]==[35,12,1]
    assert [x[-1] for x in details]==[18,10,0]
    b.add("mechanism","cross-square","为什么单独扫描一个维度会漏掉反转？",f"""
    每个小图有四个输入。横轴是一项设置，颜色表示另一项。纵轴为耗时比 r，按对数刻度绘制。两条线平行时，改变横轴设置对相对性能的影响一致。连线只连接实测端点。

    {figure(figures.interactions(),"左图固定 1,024 行，中图固定 64 个专家与 K = 1024，右图固定批量 16 与 48 个通道。每点为三轮中位数。")}

    **#952。** 首轴归约时，列数由 256 增到 4,096，r 从 1.85 降到 0.46。沿末轴测试，r 一直接近 1。两种轴下“末列 ÷ 首列”的商相差约 3.93 倍。#13321 甚至出现两条线方向相反。#1112 增加长度的代价随组数变化。

    ### 事后检查全部完整的两因素组合

    {tab("组|单项对|反转|均原有|新增一端|两端新增|四点组|有交互",details)}

    同一比较去重。单项对只变一个标量。反转要求一端确认回归，另一端确认加速。A 的 35 对反转中只有 1 对在原输入列表中两端都存在。补测是按已知结果选的，不能把这些比例用于评估策略优劣。

    交互倍数为两组横轴比值之商，等价于 r₁₁ r₀₀ / (r₁₀ r₀₁)。用各端的同时界限作保守推算，要求三轮都在 1.20 以上或都低于 1 / 1.20。89 组中有 28 组满足，其中 4 组在改变某项时向相反方向越过这两条线，涉及 #952 的轴和 #13321 的 M。多组重用同一设置。
    ""","CROSS_EFFECTS.md cross_effects.py cross_unique cross_squares cross_effects",kind="dense")
