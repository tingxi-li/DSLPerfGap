"""Rebuild the decision note and evidence for the three RQs from the A100 archive."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, median

from book import Book, ROOT, rows, one, tab, figure
import rq_figures
from typeset import render

MD = ROOT / "analysis/merge_rq_zh.md"
PDF = ROOT / "work/a100-findings.pdf"


def numbers(name, fields, **where):
    r = one(name, **where)
    return tuple(int(r[k]) for k in fields.split())


def check():
    profiles, points = rows("rq1_profiles"), rows("rq1_points")
    assert (len(profiles), len(points)) == (125, 1533)
    assert len({v["repository"] for v in profiles}) == 13
    assert len(rows("change_index")) == 174
    loss = [p for p in profiles if int(p["losses"])]
    assert len(loss) == 18 and all(int(x["gains"]) > 0 for x in loss)
    assert sum(int(p["screen_mean_pass"]) for p in loss) == 7
    assert sum(x["gains"] == x["held"] for x in profiles) == 34
    assert sum(int(x["resolvable"]) == 0 for x in profiles) == 6
    assert numbers("rq1_robustness", "joint joint_prs plus2 plus2_prs plus10 plus10_prs",
                   omit="none") == (37, 17, 38, 18, 26, 11)
    assert numbers("rq1_ranks", "regressions prs_with_loss prs_with_both", lower_rank=10) == (38, 18, 18)
    assert numbers("rq1_ranks", "alarms detected excluded undetermined", lower_rank=11) == (43,38,1,4)
    assert numbers("rq1_menus", "public held_alarm different loss strict2", pr=77098) == (24,0,179,15,12)
    assert numbers("rq2_dimensions", "matched pairs sensitive_prs both_gain_prs reversal_prs",
                   scope="all", dimension="any") == (116,2143,73,49,6)
    assert numbers("rq2_dimensions", "both_stable_gain_prs stable_reversal_prs",
                   scope="all", dimension="any") == (47,5)
    assert numbers("rq2_dimensions", "matched sensitive_prs", scope="no_confirmed_loss", dimension="any") == (99,60)
    for method, n in (("ordinary", (22,76,5,6,3)), ("joint", (16,71,16,2,1))):
        assert numbers("rq2_counts", "flips excluded open flip_with_control flip_with_control_prs",
                       method=method,sample="all") == n
    main = rows("mapping_primary")
    assert len(main) == 24 and all(q["result"] == q["native_I_pred"] == "support" for q in main)
    assert all(q["b_minus2"] == "1" for q in main)
    for pr, arm, counts in [(4989, "w1", (1,1,13,0,13)), (11053, "fix", (4,4,4,4,0))]:
        assert numbers("intervention_summary", "loss recovered gain retained forfeited",
                       pr=pr, arm=arm, method="joint", panel="held") == counts
    products = rows("mapping_rebuild")
    assert len(products) == 25
    assert [sum(int(x[k]) for x in products) for k in
            ("source", "binary", "host", "sections", "same_names", "same_code")] == [25,0,19,436,25,25]
    assert numbers("hardware", "files n_hw others n_invalid", arm="all") == (2232,478064,0,1027)
    assert len(rows("published_deployments")) == 552


def intro(b):
    b.add("start", "story", "一项已经测出加速的改动，何时会反过来拖慢推理？", """
    **A100 采样到此结束。** 研究对象是一项落地的前向实现改动。本文追问收益在什么条件下反转、哪些实现选择改变了两版对负载的响应，以及这些变化怎样传到模型。判断一项 PR 是否值得合并，还需要实际请求频率、内存目标和可接受的延迟代价。

    **贯穿全文的例子。** PyTorch [#144679](https://github.com/pytorch/pytorch/pull/144679) 改动了 Softmax。开发输入加速 2.84 倍，其他 16 项的首轮几何平均也达标。复测发现 5 项加速、2 项回归。另测 130 个诊断输入，复原两处分支选择后，原有 19 个回归和 49 个加速都不再达到确认标准。合并版接入 Pythia‑70M 的显式注意力后，整段前向耗时下降 22.24%，单词元解码却增加 4.05%。

    ### 三个研究问题

    **RQ1. How often and by how much do measured gains reverse across workloads?** [样本与发生情况](#changes)回答有多少项反转。[逐项分布](#magnitude)回答幅度多大。[筛查判据](#guards)与[覆盖分析](#coverage)说明证据何时会被漏掉。

    **RQ2. What triggers reversals, and which responses to controlled changes recur across implementations?** 先[改变一个负载参数](#mechanism)，再[对照两版耗时](#four-times)。最后用[独立实现](#design)检验两个具体的分工预测，分别判断[干预效果](#response)和[原改动是否反转](#limits)。

    **RQ3. How do request shape, call sites and replacement scope affect model-level latency?** 沿着[同一项 Softmax 修改](#softmax)进入模型，再比较[多个模型和改动](#models)。给出触发路径、单处和全部替换的代价。

    **取舍。** 20% 逐项检查保留作基线。预算与选点排名放附录。两份意见按 39 页简报撰写，这里也核对了后续简报、逐次记录及新增实验。[意见逐条判断](#decisions)和[复核入口](#audit)见文末。
    ""","rq1_profiles rq2_inventory mapping_primary score_path_scenarios",kind="cover")


def sample(b):
    b.add("changes","changes","RQ1.1　有多少项在另一批输入上出现回归？","""
    **先把“通过”限定为本研究中的决定。** 14 个仓库的 174 个不同 PR 有落地证据，159 项有平台合并记录，15 项按 PyTorch 主线提交核实。可比性取决于能否在同一软件栈运行两端前向并通过预定数值检查。计时按实际调用路径分批。留出输入未参与本研究的开发门槛，作者可能测过。

    | 样本 | 登记 | 可比 | 放行 | 确认回归 | 回归输入 / 留出 |
    | :--- | ---: | ---: | ---: | ---: | ---: |
    | A–F 去重 | 122 | 114 | 86 | 8 | 16 / 909 |
    | I–M | 52 | 50 | 39 | 10 | 22 / 624 |
    | 主样本合计 | 174 | 164 | 125 | 18 | 38 / 1,533 |
    | OneFlow 与 Paddle 另列 | 40 | 37 | 22 | 8 | 24 / 352 |

    **18/125 是清单内的观察比例 14.4%。** 125 项来自 13 个仓库，18 项来自其中 9 个。逐次剔除一个有放行项的仓库，比例从 13/112 到 18/106。这是对样本构成的敏感性分析。各批来源、输入数、调用方式不同，不能用两批之差估计多测几项的因果效果。

    ### 输入怎样选，选择时知道什么

    - **A。** 从 SWE-KERNEL-BENCH 固定发行版 160 项中保留 60 个推理改动。完整保留发布清单，优先从有公开依据的输入里选较大工作量，已有试点沿用原选择。原 32 项中 17 项重测，9 项超出推理范围，6 项缺合适对照。两例回归此前已知。
    - **B–F。** 有目的地取 FlagGems 等项目的历史实现。选择时可见上游资料，部分组针对已有线索。每项另测 12 个输入。E 用整组开发样例，额外要求每项增时不超 20%。vLLM #20331 重复，主表取 A。
    - **I–M。** 另一批落地改动，按各组协议固定一个开发输入与 16 个留出输入。I 直接调用，J–M 图回放。作者给过的尺寸、研究者指定的代理、实际 CI 证据各有记录，不能互换。

    后续的代码诊断、FBGEMM 与模型请求各有自己的分母。样本选择和工作负载都非随机，不能外推社区普遍回归率。
    ""","COHORT.md HISTORY.md FRONTIER.md PILOT_OVERLAP.md LATER_LINEAGE.md change_index workload_index rq1_robustness FRAMEWORK_EXEC.md",kind="dense")


def magnitude(b):
    pts = rows("rq1_points",label="loss")
    ps = [x for x in rows("rq1_profiles") if int(x["losses"]) > 0]
    typical = median(float(x["span"]) for x in ps)
    diff = [float(x["delta"]) for x in pts]
    worst = median(float(x["confirmation_worst"]) for x in ps)
    b.add("changes","magnitude","RQ1.2　同一项改动的效果能相差多少？",f"""
    **去掉开发输入，18 项仍在留出清单内同时确认加速与回归。** 另有 34 项在全部留出输入上都确认至少 1.10 倍加速。所有 125 项中，101 项可逐一排除增时逾 20%，6 项没有确认回归但仍有未定输入。

    {figure("rq-reversals","每行一项改动，n 是留出输入数。点为两轮确认的配对比值中位数均值，密集处可重叠。GM 与 Max 用确认估计，Δ 对应相对增时最大的一项。星号标记按首轮几何平均会放行的七项。")}

    用每项最慢比除以最快比，18 项的跨度中位数为 **{typical:.2f} 倍**。各自最差新旧比的中位数为 {worst:.2f}。38 个回归输入的绝对增时从 {min(diff):.2f} 到 {max(diff):.2f} µs，中位数 {median(diff):.2f} µs。相对比值和绝对增时各自在计时块内配对计算。
    ""","rq1_points rq1_profiles retention_summary",kind="dense")


def guards(b):
    rules = [("mean","仅几何平均加速 ≥ 1.10×"),("item_1.10","逐项增时 ≤ 10%"),("item_1.15","逐项增时 ≤ 15%"),
             ("item_1.20","逐项增时 ≤ 20%"),("item_1.25","逐项增时 ≤ 25%"),("both","平均达标且逐项增时 ≤ 20%")]
    table = tab("第 0 轮要求|漏掉 / 18|另拦 / 107|另拦中仍未定",
                [(label, *numbers("rq1_guards","missed blocked_other blocked_unresolved",panel="all",rule=k))
                 for k,label in rules])
    b.add("changes","guards","平均值会漏掉什么，逐项检查又能说明什么？",f"""
    每轮有 31 个随机排序计时块。先取块内新耗时除以旧耗时，再取中位数 r。第 0 轮开发加速比至少 1.10 倍才放行，E 另有逐项要求。两轮新进程复测所有留出输入。两轮区间上界均 ≤ 1/1.10 记加速，下界均 > 1.20 记回归，必须是同一输入。独立的是计时进程，配置和回归定义保持不变。

    {table}

    **给定这份清单，简单的逐项规则很好用。** 筛查用的是第 0 轮中位数，无须在报警前计算区间。20% 线拦下 19 项。按输入算，43 个报警中 38 个确认、4 个未定、1 个能排除超过 20% 的回归。最后一项是 LMDeploy #3465 的输入 3，该 PR 还有别的未定输入。因平均收益不足拒绝合并也可能合理，此处只核对是否有确认回归。

    ### 三种稳健性检查各回答一个问题

    - **计时区间。** 主口径是名义 95% 百分位 bootstrap。31 个样本对应第 11 和 21 顺位。若独立同分布且连续，按符号检验计算其覆盖率约 92.92%。改用第 10 和 22 顺位，覆盖率约 97.06%，仍有 18 项、38 个输入。全计划 2,170 个留出输入采用同时下界时保留 17 项、37 个输入。
    - **绝对代价。** 在原相对下界之外，要求同一输入两轮绝对增时下界均 > 2 µs 时仍有 18 项，改为 > 10 µs 后为 11 项、26 个输入。
    - **历史来源。** A 组六项阳性换回同一对 Git 历史前向后，复现 5/6 项、8/11 个输入。#6818 未复现。若还要求开发和至少一个复现输入逐值对应，只有 3 项。其余 A 组没有全部重建，不能把 18 项写成全由原生 Git 路径确认。
    ""","PRIMARY.md RECHECK.md rq1_guards rq1_ranks SIMULTANEOUS.md TRANSPORT.md transport_prs",kind="dense")


def coverage(b):
    grid = rows("rq1_coverage")
    table = tab("保留 k 个|预期可见 PR 数|占已知 10 项|占后批 39 项",
                [(k, f'{float(grid[k]["expected"]):.3f}',f'{float(grid[k]["known_fraction"]):.2%}',
                  f'{float(grid[k]["all_fraction"]):.2%}') for k in (1,2,4,8,12,16)])
    b.add("changes","coverage","测完一张清单，下一张还需要测吗？",f"""
    **先区分三种问题。** 只调整开发输入上的加速门槛，要拦下后批全部 10 项，至少另拦 25/29 项，A 组为 27/44 项。测满后批 16 项，允许另拦 5 项，事后挑选固定的平均门槛最多拦下 6/10 项，随机混合两个门槛的期望上限为 6.8。平均与逐项联合要求拦下 10/10 项，另拦 5 项。改善汇总方法仍然无法补出未测点。

    ### 在固定的 16 个配置内，只改变数量

    后批 39 项中，29 项没有确认回归，3、3、3、1 项分别有 1、2、3、4 个慢点。固定复测标签，对每项等概率无放回选 k 个。若有 r 个慢点，覆盖概率为 1 − C(16−r,k) / C(16,k)。求和得到下表，另穷举全部 65,536 个子集核对。无提前停止、无测量噪声、无平均筛查。

    {table}

    ORT #4012、#4989 和 LMDeploy #4529 各只有一个慢点。保留 15 项时，16 种等长清单中都有一种漏掉那一个。全测的 100% 只针对这批已知标签。按首报即停、按 PR 拦截、按计时预算计算会得到不同结果。

    ### 在清单之外，逐项检查也需要新输入

    后批 52 项中，16 项能对齐作者公开样例，14 项可比，9 项在原文和 A100 都过整组门槛。其中 3 项在另一组 16 个输入上回归，**这三项用补测组平均值也能拦下**。另列 Paddle 的 8 项中有 5 项回归。

    更强的反例出自 Paddle [#77098](https://github.com/PaddlePaddle/Paddle/pull/77098)。24 个公开尺寸与 16 个留出输入都没有首轮报警。在去重且不与原清单重合的 179 个单整数变化上，15 个确认回归，12 个通过同时校正且多花超过 2 µs。例 103 把 n 从 102,400 改为 2，时间从 9.216 增至 17.408 µs。它是压力输入，未估计部署频率。
    ""","frontier_counts width_bounds rq1_coverage rq1_menus neighbors_edits.csv neighbors_inputs NEIGHBORS.md",kind="dense")


def trigger(b):
    data=[]
    for scope, label in (("all","后批"), ("without_softmax_groupnorm","去两项 Softmax 和一项 GroupNorm")):
        for method,kind in (("ordinary","普通"),("joint","严格")):
            z = one("rq2_counts",method=method,sample=scope)
            data.append((label,kind,f'{z["to_gain"]} / {z["origins"]}',
                         f'{z["to_gain_prs"]} / {z["origins_prs"]}',z["flips"],z["excluded"],z["open"]))
    tb=tab("范围|口径|原点转快|涉及 PR|反转边|排除|未定",data,"llrrrrr")
    b.add("mechanism","mechanism","RQ2.1　改变一个参数，真的足以反转吗？",f"""
    **先看全部 125 项，保留没有回归的对照。** 在原留出清单内，116 项有单标量差异，共 2,143 对。按同时界限，73 项有输入对的相对效果相差超过 1.20 倍。按原端点判据，49 项有明显差异的两端都加速，6 项有一端加速、另一端回归。端点也改用同时界限，分别剩 47 和 5 项。这些集合可以相交。107 项未确认回归中，99 项可配对，60 项仍有明显差异。

    2,143 对中 1,938 对是尺寸，70 对是算子选项，48 对是精度或编码，46 对是分布，41 对是布局。覆盖严重不均。单个参数变化能连带改变张量值、工作量与启动方式。这里的类别描述输入，因果解释另做干预。

    ### 再从已知慢点出发，用独立进程补测组合

    后批 10 项有 22 个慢点。为每个慢点取参数差异较少的受益点，交叉组合，保留数值有效的角点。三个新进程都需确认，两端各自判断。严格行还要求两份旧版对照与同时界限。原点转快只数从原慢点出发走一步，反转边可出现在网格任意位置。

    {tb}

    103 条可比单标量边中有 22 条反转，涉及 9 项。余下 81 条里，76 条能用两端区间排除达到这对门槛的反转，5 条未定。另有 5 条多参数或结构变化未混入。排除反转仍可两端都慢，或两端都快。

    **对照取得多严。** 在完整的四点组合内，固定同一 PR、同一参数和起止值，只换一个背景参数。6 条反转边在另一背景下可排除反转，涉及 3 项。严格行只余 Tile 的 2 条。普通口径另有 9 条根本没有平行对照。这些对照未普遍固定总工作量，下一步需要专门检验分工。
    ""","MATCH.md REVIEW_COORDINATES.md LATER_GRID.md rq2_dimensions rq2_counts rq2_edges rq2_controls",kind="dense")


def four_times(b):
    b.add("mechanism","four-times","RQ2.2　先看新旧两版，再追查改变的是哪一侧","""
    用 r(w) 表示同一负载下的配对新旧时间比。I = r(B) / r(A) 衡量负载从 A 换成 B 后，优化效果改变了多少。I 很大也可能只是收益变小。下表给出各自的绝对时间，单位 µs。前两个案例来自已知回归，第三个只改变固定行数上的计数分配。

    | 改动与输入 A → B | 旧 A | 新 A | 旧 B | 新 B |
    | :--- | ---: | ---: | ---: | ---: |
    | Liger #1112，H 从 2,048 到 2,049 | 29.7 | 23.6 | 34.8 | 229.4 |
    | vLLM #16828，末查询从 2 到 1 | 3,171.33 | 约 369 | 171.52 | 约 369 |
    | PyTorch #43354，首行集中改均分 | 8,100.9 | 279.6 | 28.7 | 154.6 |

    **新版在边界突然变慢。** GroupNorm 每组四个通道，H 多 1 对应每组多 4 个元素。H 为 2,049 时把分块从 16,384 改回 8,192，新版降至 31.7 µs。到 4,097 时缩块只把 435.2 降到 429.1 µs，固定同一工具链并在编译时给定组宽和通道后才降至 32.8 µs。保留这次失效，避免把两个边界归给一个原因。

    **旧版绕过昂贵路径。** 分页注意力固定最终长度和页映射，末查询缩短一个词元，前缀相应增长。乙组 16 个查询头时，旧版省去预填计算。让分支仅空启动，四项条件只多约 3–4 µs。单词元下，保留新算法与新 K，只复原旧 V，r 回到 0.955–0.973。反向换 V，旧算法超过两倍。前一对照定位反转的触发条件，后一对照定位慢端代价。

    **两版都改善，旧版更多。** Repeat 输出 1,048,576 个整数，输入行数不变，均分时每行只写一个。旧版改善约 282 倍，新版约 1.81 倍。单看新版会错过方向改变的来源。分工和地址序列同时变化，四个耗时本身还不能确定原因。

    数值判据约束上述解释。注意力的 BF16 对照按相对 L2 ≤ 0.005 全部通过，收紧至 0.002 后 96 次比较有 86 次超出。不能将机制证据解释为任意精度要求下可替换。
    ""","GROUP.md group_mechanism_summary CACHE.md LAYOUT.md kv_mixed_summary kv_mixed_checks LANES_EXEC.md lanes_cells",kind="dense")


def design(b):
    native=[]
    for pr, label in [(43354,"Repeat"), (6835,"索引检查"), (11053,"Tile"), (6998,"分段求和")]:
        q = one("mapping_primary", pr=pr, method="ordinary", scope="evict")
        row = [f"{label} #{pr}"]
        for tag in ("a","b"):
            parts = [t for t in rows("mapping_times",pr=pr,index=q[tag],scope="evict") if t["run"] in ("1","2")]
            assert len(parts)==2
            fx = one("mapping_effects",pr=pr,index=q[tag],kind="cell",method="ordinary",scope="evict",test="historical")
            row += [f'{mean(float(t[k]) for t in parts):,.2f}' for k in ("old","new")]
            row += [f'{float(fx["ratio"]):.3f}']
        row += [f'{float(q["native_I"]):.3f}']
        native.append(row)
    table=tab("原始改动|旧 A|新 A|r(A)|旧 B|新 B|r(B)|I",native)
    b.add("mechanism","design","RQ2.3　把两个分工预测带到别的实现上",f"""
    Repeat 与 Tile 用来提出假设。首次在本机测 FBGEMM 前已读作者资料，并将两组主端点、方向、实质幅度与失败标准写入本地版本 **73cca9e**。FBGEMM [#6835](https://github.com/pytorch/FBGEMM/pull/6835) 是可选索引检查分支，[#6998](https://github.com/pytorch/FBGEMM/pull/6998) 是独立的整数求和实现。两项在同一个新仓库。上游已讨论短行和分拆。这里检验成对预测能否迁移。

    ### 假设 L　每行分配的线程过多

    固定 131,072 行，A 每行 32 个元素，B 每行 1 个。Repeat 从一线程改成一整个 warp，预期从快转慢。索引检查改动相反，预期从慢转快。控制版固定 512 块、每块 256 线程，只改变每行分配的线程数。预期在 B 上，32 线程比 1 线程慢逾 20%，从 32 减至 4 能加速超过 1.10 倍，且 B 的相对改善比 A 大。

    ### 假设 G　独立工作的块太少

    Tile 与分段求和均取 A 为 256 个任务各 32 步，B 为 4 个任务各 2,048 步。各自固定有效载荷，前者写 8,388,608 个 FP32，后者读 2,097,152 个整数。把每任务执行有效循环的块从 2 增至 32，再与启动 32 块但只有 2 块工作的假干预对比。预期 B 相对两种对照都加速超过 1.10 倍。仅对 Tile 预期原改动反转。

    ### 历史路径的两轮确认结果

    {table}

    绝对时间为 µs，旧列给第一份父版。r 与 I 在块内配对，显示值跨两份父版和两个确认进程汇总，不能直接用表中均值相除。四项 I 都按预期同向越过 1.20 或其倒数。**只有 Repeat 和 Tile 两项确认两端反转。** 这两项是提出假设的案例。
    ""","MAPPING.md mapping_grid.csv mapping_pairs.csv mapping_times mapping_effects mapping_primary",kind="dense")


def response(b):
    b.add("mechanism","response","两个预测都通过了哪些检验？","""
    同一算子的控制组共享一个设备二进制。R 是干预后除以干预前。L 用每行 4 线程对 32 线程，G 用 32 个有效块对 2 个。Q 在同一随机块中计算 R(B)/R(A)。预先要求 Q 上界低于 1/1.10，并逐一核对两端的绝对代价和目标执行行为。

    """+figure("rq-mechanisms","写入 256 MiB 后单次图回放。方形和圆形是两个负载的干预比。线段给同时界限。Δ 为干预后的配对增时。图中基线是同一控制程序的另一种分工，上一页比较的是历史实现。")+"""

    **L。** 两个实现都保持 512 个工作块。每行 32 线程时，执行过元素循环体的线程占比从 100% 降至 1/32，每行 1 线程时两端都为 100%。B 上 32 线程对 1 线程的时间比分别为 3.20、3.96。改为 4 线程分别省 21.50、34.82 µs。相对 1 线程的交互由 17.36 降到 6.66、由 4.07 降到 1.58，仍有差异。

    **G。** B 上有实际工作的块从 8 增到 128，访问过的 SM 从 8 增到 108。假干预只访问 8 个有载荷的 SM，时间比为 1.000、1.002。A 两种有效分工均访问 108 个 SM。分段求和在 B 省约 466 µs，却在 A 多花 3.07 µs。两种准备、两份旧版、同时界限下都保留主干预的方向证据。
    ""","mapping_execution mapping_predictions mapping_primary check_mapping.py",kind="dense")


def limits(b):
    b.add("mechanism","limits","分工的影响能复现，慢点的位置能复用吗？","""
    **保留一项失败的幅度预测。** #6835 在预定 A 上的历史比是 1.121，普通区间外沿为 1.116–1.132，同时界限为 1.101–1.147。方向符合预期，写后单次回放的增时达不到 20%。立即重复的同时界限跨过 1.20。另一网格每行 48 项时约为 1.42，这个事后观察不能替代原定的 32 项。

    **保留一项反向证据。** #6998 的历史改动在两个端点都加速。把干预版本分别与父版相比，增加分拆后交互从 0.564 降到 0.046，离 1 更远。它符合“少任务时拆分改善更多”，不支持“干预总使相对收益更稳定”。额外归约、原子写、Tile 的重复读、各线程的地址序列都可能影响净收益。

    **两组补充控制。** L 固定总索引量，Q 为 0.193 和 0.173。G 固定每个任务 128 步，Q 为 0.593 和 0.339。四项仍满足相应的分工预测。线程计数与 SM 编号来自计时之外的独立插桩。访问过的 SM 数无法说明同时驻留、执行指令的活跃线程比例或访存事务量。

    ### 相同输入和相同假设要分开比较

    | 两份历史改动，各对自己的父版 | 共同输入 | 甲回归 | 乙回归 | 共同回归 |
    | :--- | ---: | ---: | ---: | ---: |
    | GroupNorm，PyTorch #46170 与 Liger #1112 | 96 | 32 | 8 | 0 |
    | Softmax，PyTorch #122970 与 #144679 | 130 | 47 | 19 | 0 |

    两组合成输入逐字节一致，单次与连续调用都没有共同回归。Softmax 甲的 47 个慢点中有 43 个在乙上确认加速。另有 ORT 四次 Tile 改动使用相同的 16 个输入规格，#11053 的 4 个慢点在 #6376 全部加速，#6561、#9648 在这 4 项都可排除大幅回归。此处只匹配参数，未要求字节相同。

    跨历史改动还有中间提交。任一分工假设移去一项实现后都只剩一个算子，没有足够独立家族估计复现比例。

    **修复要同时核对原有收益。** 按同时界限，ORT #4989 改为每线程处理一项，消除 1 个留出回归，却丢掉全部 13 个加速。#11053 的上游修复消除 4 个回归，保留全部 4 个加速。二者各看 16 个留出输入。
    ""","MAPPING.md mapping_effects mapping_predictions RECURRENCE.md joint_shared rq2_tile intervention_summary",kind="dense")


def contrasts(b):
    b.add("mechanism","distribution","长度分布、行的排列和分支选择要分开检验","""
    **一次改一个什么量？** 在 FBGEMM 两项改动间对齐行首偏移，三轮每轮核对 165 份数组的字节摘要。索引检查与整数归约运算语义不同，各自比较历史新旧实现。下表为写入无关缓冲后单次图回放。

    | 输入变化 | 看什么 | 索引检查 | 分段归约 |
    | :--- | :--- | ---: | ---: |
    | 等长改偏斜，63 对 | 新版自身增时超过 20% | 43 | 0 |
    | 同上 | 新旧比的交互超过 1.20 | 28 | 57 |
    | 只移动空行，63 对 | 新版自身确认变快或变慢 | 23 | 0 |
    | 同上 | 新旧比的交互超过 1.20 | 9 | 0 |

    只移动空行时，固定行数、有效值、行内顺序、每 1,024 行的长度直方图和地址。索引检查的 23 对是新版自身确认加速，**0 对从确认收益转成确认回归或反向**。改变偏斜程度则不同。131,072 行、平均每行 4 项时，等长的历史比为 0.30，每 32 行集中在首行时为 1.71。

    ### 不参与计算的一个元素也能改变执行路径

    [#7021](https://github.com/pytorch/FBGEMM/pull/7021) 允许最后一个偏移之后存在未消费的索引。给同一分配多露出一个未读元素，主机的分派却可能改变。39 对切换中有 25 对正常调用的耗时跨过快慢判据，固定任一分支均在 1/1.10 至 1.10 内。另 39 对未切换的对照为 0 对。两份视图的有效输入完全相同。这项变更依赖 #6835，单列为分派证据。

    **未发现的现象也要保留。** 在两个查表改动的 168 次输入分布对照中，137 次交互区间在预定范围内，31 次未定，0 次确认超界。现有数据不支持把索引重复列为普遍的反转原因。以上 FBGEMM 网格、原查表研究和 RQ1 清单均不相加。
    ""","BAGS.md SEGMENTS.md SPARSE_TRANSFER.md sparse_transfer_summary bags_pairs DISTRIBUTION.md lookup_summary",kind="dense")


def softmax(b):
    b.add("models","softmax","同一项 Softmax 优化，怎样从留出清单走到整模？","""
    **RQ1 观察反转。** PyTorch #144679 的开发输入加速 2.84 倍。其余 16 项在首轮的几何平均时间比为 0.887，最差为 1.317。两轮确认后，5 项加速，2 项回归。输入 11 为 1,024 行、9,215 列 FP16，确认点估计从 64.51 增至 83.97 µs。

    **RQ2 检验分支选择。** 另测 130 个诊断输入，按单次回放逐输入匹配，以历史旧版为分母。仅看干预后的总数会掩盖哪些原有收益消失。

    | 同一份新代码上的变体 | 仍确认回归 | 保留原加速 | 新增加速 | 现有加速 |
    | :--- | ---: | ---: | ---: | ---: |
    | 合并版 | 19 | 49 | 0 | 49 |
    | 恢复行内分支的分界 | 15 | 36 | 2 | 38 |
    | 仅关闭寄存器分支 | 4 | 39 | 0 | 39 |
    | 两项都恢复 | 0 | 0 | 0 | 0 |

    **RQ3 把同样的选择接回实际消费者。** Pythia‑70M 的 BF16 显式注意力，9 篇相同文档，已有前缀与本次新增总长固定为 1,025。只计新增部分的前向，旧前缀用原生实现生成。下表为各自相对全旧对应路径的耗时变化，单位 %。最后一列是六层都恢复两处选择。

    | 请求 | 新增 | 裸核 | 含转换 | 首层 | 前三层 | 六层 | 六层复原 |
    | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
    | 整段 | 1,025 | −69.48 | −49.17 | −3.74 | −11.21 | −22.24 | −0.05 |
    | 分块 | 128 | −50.00 | −34.78 | −1.13 | −3.39 | −4.59 | −0.07 |
    | 解码 | 1 | 0.00 | +13.33 | +0.40 | +0.68 | +4.05 | +0.13 |

    该实验使用 2% 界限。整段和单词元解码三轮都超过界限，复原后均在界内。两版与复原版都通过收紧后的数值检查，首选词相同。**解码裸核未见明显增时，含转换的路径却变慢。** 默认融合注意力可能完全绕过这里的 Softmax。三节追踪的是同一改动，输入、精度与分母分别报告。
    ""","rq1_profiles rq1_points SOFT.md recurrence_controls SCORE_PATH.md score_path_scenarios score_path_checks",kind="dense")


def model(b):
    subset = rows("published_models", selected=1)
    assert len(subset) == 8
    assert [sum(int(v[k]) for v in subset) for k in ("settings","eligible","loss","gain","bounded","unresolved","invalid","unstable")] == [552,522,104,130,213,75,23,7]
    b.add("models","models","RQ3　哪些请求和替换范围会改变模型结论？","""
    **RQ3.1　稀释与累积。** 保持同一请求，对照全旧、只换一处和全部替换。Qwen2.5‑3B 共有 36 层。表中前一列测局部变化，后两列均以同一请求下的全旧前向为分母。

    | Qwen2.5‑3B 的调用 | 算子单测 | 整模换一处 | 整模全换 |
    | :--- | ---: | ---: | ---: |
    | SwiGLU，缓存 128 个词元 | −35.71% | +0.06% | −1.90% |
    | 分页注意力，查询 1 个词元 | +112.87% | +1.29% | +47.22% |
    | 分页注意力，查询 2 个词元 | −88.28% | −2.27% | −81.73% |

    SwiGLU 使用提取实现。单处点估计接近零。注意力使用 Git 实现，最终长度 2,048。单词元只换一处的区间为 +0.87% 至 +1.34%，不能确认超过 1%。全换后方向取决于查询长度。单处变化乘以层数无法替代多处实测。

    **RQ3.2　同一网络里，哪些位置触发了慢路径？** ResNet‑50 GN、单张 288 × 288、Liger #1112 历史实现，按执行顺序逐处扩大替换。首处增时 2.85%。前 11 处首次确认快逾 1%，第 12 处回到界内。前 15 处起始终快逾 1%。全 53 处减时 21.28%。这是一组图回放的结果。不能仅用替换数量推算，实际位置的尺寸不同。

    ### 多项改动的下游证据

    公开整组过线的 17 项中，另测 16 项时出现确认回归的 8 项都接入真实权重的消费者。按 1% 界限，6/8 至少一处模型设置变慢，7/8 至少一处变快，5/8 两者都有。552 个实测设置中 522 个可比，104 慢、130 快、213 在界内、75 未定。另有 23 个数值检查未过，7 个父版对照不稳。

    这些设置包括整模前向和明确划定的打分或过滤过程。按局部风险选出的子样本无法估计无报警改动的整模漏报率。余下 9 项没有这组模型测量。长时间运行的服务、并发请求和训练超出此次范围。
    ""","model_baselines MODEL_PAIRS.md GN_PREFIX.md gn_prefix_curves PUBLISHED_MODELS.md published_models published_deployments",kind="dense")


def decisions(b):
    b.add("decisions","decisions","两份意见中，哪些主张可以写进正文？","""
    **采纳 RQ1 的边界，收紧 RQ2 对“复现”的承诺。** 论文回答收益何时会反转，以及这种反转在特定消费者上有多大影响。实践建议来自这些对照。现有证据不足以把一套测试方法当成贡献。

    | 关切 | 判断 | 建议用证据回答 |
    | :--- | ---: | :--- |
    | 逐项检查已经够好 | 有条件 | 在原清单上漏掉 0/18，另拦 1/107。另报 43 个输入报警的去向。 |
    | 调门槛能代替选输入吗 | 有反例 | Tile 的 18 个公开尺寸都加速。RMSNorm #77098 再加 16 个也未报警。 |
    | 多少输入才够，哪种排序最好 | 未回答 | 覆盖曲线以既有标签为条件。210 项策略比较经多重校正后均未达显著，不能据此判定等价。 |
    | 是否仅为两个故障 | 排除 | 主样本有 18 项，另有两个框架的独立样本。剔除两项 Softmax 和一项 GroupNorm 后，后批严格检查仍有 4/7 项可从原慢点一步转快。 |
    | 同一原因能否跨算子预测 | 有限支持 | 两种分工各得到一个独立实现的对照支持。迁移的是干预响应，原改动两端的反转未在新增主端点重复。 |
    | 18 项都已确定根因吗 | 证据不足 | 后批 10 项中 7 项有符合原规格的局部改码对照，其他诊断另列。不能据此推算根因分布。 |
    | 报警等于合并错误吗 | 无法判断 | 局部变慢和全网获益可以并存。修复还可能丢掉其他输入的收益。 |

    **给评审 A。** 同意简单门槛的有效性。保留真实改动与公开重放，撤下新增筛选器的优越性主张。ORT [#11187](https://github.com/microsoft/onnxruntime/pull/11187) 在 #11053 后九天报告了小输入与客户模型的损失。客户输入未公开，本文没有证据说明开发者普遍误用了正确性测试。

    **给评审 B 和 C。** 把预测、目标执行变化、定量判据、反证和未决放在同一张证据表。分清提出假设的已知案例、事后分析和预先指定的新验证。多流吞吐、访存事务及 CPU 提交间隙尚不能由本轮测试识别。对齐或图捕获还可能换算法，不能直接标为缓存或提交成本。

    **给维护者。** 合并说明中并列给出最慢输入、绝对增时和整体收益。回归出现后，逐项复核修复能否保留原来的受益输入。若要部署，再按目标请求实测受影响的调用位置，记录替换范围。这里没有验证一套通用的选点规则。
    ""","CHARGE.md charge_summary INTERVENTIONS.md intervention_ledger rq2_inventory ROLLBACK.md",kind="dense")


def audit(b):
    b.add("audit","audit","A100 收尾与复核入口","""
    **停在能回答三个 RQ 的范围。** 再跑同一卡上的候选队列不能解决样本非随机、缺乏实际部署频率或跨架构外推的问题。已经完成索引检查、分段归约与四份实现的分工验证。原暂停队列剩 13 组 57 条命令，部分运行只保留原记录。没有把未测结果写成零。

    ### 读表时沿用三个分母

    1. [全量交互页](../work/rq-workloads.html)逐一查看 125 项的 1,533 个输入、参数、三轮结果和区间。首轮报警和确认标签分别来自不同进程。主表中入选与排除的依据见 change_index，原始计时路径见 workload_index。
    2. [分工实验](../experiments/merge/MAPPING.md)有 72 个算子与负载组合。每份实现一次预检、三次新进程。第 0 轮仅作筛查，后两轮各 31 个随机块，核对两个父版。第 3 与 29 顺位对照同时界限，预留 200,000 个单侧尾部，实际 16,640 个。检查 1,832 份图配置、968 份插桩记录和 5,064 项效应。不同粒度的计数不能当成独立复现次数。
    3. [模型与原例](../work/merge-review.html)列明 17 项的测量范围。整模表只计本实验定义的实际消费者与请求。回归的相对门槛在算子为 20%，模型的具体研究用 1% 或 2%，分别报告。

    ### 复现条件

    NVIDIA A100‑SXM4‑40GB，驱动 580.105.08，PyTorch 2.8.0+cu126，Triton 3.4.0，NVCC 12.8.93。图形时钟设为 1,215 MHz，显存锁频不受支持。2,232 份日志的 478,064 次采样中两项都为 1,215 MHz。使用图节点和计时外插桩，未用硬件性能计数器。

    新实验的 25 个产物在空缓存重编译，源码和 436 段 SM80 设备代码一致。19 个产物的主机代码段一致，完整二进制均有差异。重编译没有重测 GPU 时间。

    复算表格只需 Python、NumPy 和 PyYAML。独立核查脚本仅需标准库。重跑 GPU 另需固定源码、模型与工具链。按[复核说明](../experiments/merge/RQ_EVIDENCE.md)在新目录操作。GH200 和 RTX 6000 Ada 保留待测。编译器版本回退、反向与训练均未纳入。旧稿的生成工具只作实验背景，按来源归属。
    ""","a100_stages.txt a100_close.csv check_rq.py check_mapping.py inventory hardware mapping_rebuild MAPPING.md RQ_EVIDENCE.md",kind="dense")


def build():
    check()
    rq_figures.reversals()
    rq_figures.mapping()
    b = Book()
    for part in (intro, sample, magnitude, guards, coverage, trigger, four_times, design,
                 response, limits, contrasts, softmax, model, decisions, audit):
        part(b)
    return b


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--preview", type=Path)
    cli.add_argument("--markdown-only", action="store_true")
    opt = cli.parse_args()
    book = build()
    book.save(opt.preview/MD.name if opt.preview else MD)
    if not opt.markdown_only:
        render(book, opt.preview/PDF.name if opt.preview else PDF, proof=opt.preview)
