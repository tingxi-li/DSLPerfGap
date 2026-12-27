"""Keep performance explanations, code interventions and deployments distinct."""
from collections import Counter

from book import TABLES, figure, fmt, rows, tab
from control_figure import chart

L = "intervention_ledger"
X = "intervention_effects"
S = "intervention_summary"
C = "intervention_coverage"

OPS = {
    6818:"路由", 2752:"Top‑P", 1112:"GroupNorm", 13321:"INT4", 16828:"分页注意力", 20331:"INT8",
    952:"Argmax", 12859:"Any", 28713:"Top‑K", 4012:"OneHot", 4989:"GatherElements", 11053:"Tile",
    46170:"GroupNorm", 122970:"Softmax", 144679:"Softmax", 43354:"Repeat", 151917:"Gather", 4529:"专家索引"
}


def available():
    return (TABLES/(L+".csv")).is_file()


def name(t):
    return f'[{OPS[int(t["pr"])]} #{t["pr"]}]({t["url"]})'


def overview(b):
    if not available():
        return
    entries=[]
    ledger=rows(L)
    assert len(ledger)==18
    for t in ledger:
        n=t["models_eligible"]
        prop=t["models_eligible"]+"/"+t["models_tested"] if int(n) else "—"
        row=(name(t),t["losses"],t["git_restored"] or "—",t["one_change"] or "—",
             t["ordinary_union"] or "—",prop,t["model_slower"] or "—",t["model_faster"] or "—")
        entries.append(row)
    total=lambda key:sum(int(x[key] or 0) for x in ledger)
    eligible=sum(int(t["models_eligible"])>0 for t in ledger)
    slower=sum(int(t["model_slower"] or 0)>0 for t in ledger)
    assert (eligible,slower)==(9,7)
    b.add("audit","evidence-chain","18 项回归中，哪些还有整模证据？",f"""
    以 PR 链接连接三类证据。回归列是原清单里的回归输入数。Git 列只对前六项提取实现检查换用历史源码能否复现。换参和改码只在后批统计。前者保持代码，改一个输入参数后确认加速。后者保持输入，改动实现的一部分，检查能否恢复。**各列分母不同，横线表示没有对应分析。**

    {tab("改动|回归|Git|换参|改码|整模有效 / 测量|慢|快",entries)}

    整模列仅用预先定义的两批对比，列出有效部署设置及全换慢、快逾 1% 的个数。{eligible} 项 PR 共 {total("models_eligible")}/{total("models_tested")} 个有效设置，慢 {total("model_slower")}、快 {total("model_faster")}、带内 {total("model_inside")}、未定 {total("model_unresolved")}。{slower} 项至少有一个慢设置。其他补测的前向不在此列。模型输入与原清单可以不同，不能将比例解释为单测回归传递到模型的概率。
    ""","INTERVENTIONS.md intervention_ledger change_index transport_prs model_settings",kind="dense")


def recover(b):
    ledger=[x for x in rows(L) if x["matched"]]
    g=rows(C,source="loss",method="ordinary")
    assert len(g)==22 and sum(int(t["arms"])>0 for t in g)==15
    table=[]
    for k in ledger:
        line=[name(k),k["losses"],k["matched"]]
        for method in ("ordinary","joint"):
            line.extend(k[method+"_"+v] or "—" for v in ("replicated","union"))
        line.append("—" if k["ordinary_tested"]=="0" else "有" if k["ordinary_single"] else "未确认")
        table.append(line)
    keyed={(x["pr"],x["loss"]):x["one_gain"] for x in rows("later_grid_replication",method="ordinary",primary=1)}
    counts=Counter((keyed[x["pr"],x["original"]],bool(x["recovered"])) for x in g)
    assert counts["1",True]==8 and counts["0",True]==6
    strict=rows(C,source="loss",method="joint")
    assert sum(bool(x["saved2"]) for x in g)==14 and sum(bool(x["saved2"]) for x in strict)==12
    b.add("mechanism","code-recovery","保持输入不动，改回一个实现选择能恢复吗？",f"""
    事后汇合后批的 20 种局部代码对照。按原尺寸、类型、布局、参数和调用模式匹配，7 个 PR 的 112 个留出输入能接上 84 个，其中 15 个原来回归。诊断中各版本用同一份输入，跨实验只匹配参数。

    {tab("改动|回归|匹配|复现|恢复|严复现|严恢复|单一设置",table)}

    **复现**要求在干预实验中保持合并版不动，较两份旧版都慢逾 20%。**恢复**还要求改码后相对旧版的区间上界 ≤1.20，且相对合并版确认加速逾 1.10×。普通与严格判定分别恢复 14、12 个，都确认节省逾 2 µs。Top‑K 的第 14 号输入两份旧版计时不稳定。Softmax #122970 的 2,047 列缺少同行数对照。

    恢复列允许各输入使用不同设置。末列要求**同一设置**按普通判据恢复该 PR 的所有原回归，包括缺失项也必须有证据。没有对照的 PR 不评分。后两轮各 31 个配对块，取两份旧版和两轮各区间的外沿。严格判定为 117,640 个单侧比较同时调整，端点取第 3 和第 29 小。

    **两个 14 的交集。** 在另一次改输入的实验中，也有 14 个原回归能靠改一个参数转为加速。两组只有 8 个相同。另有 6 个未找到一步加速邻居，但可以通过改码恢复。这些都是观察到回归后的诊断。
    ""","INTERVENTIONS.md intervention_coverage intervention_summary later_grid_replication",kind="dense")


def tradeoff(b):
    if not available():
        return
    chart()
    arms=rows(X,method="ordinary",pr=4989,source="loss",unique=1,arm="w4")
    a,=arms
    q,=rows(X,method="joint",pr=4989,source="loss",unique=1,arm="w4")
    assert a["alternative"]=="loss" and q["alternative"]=="open"
    def ci(t):
        return f'[{fmt(t["control_lo"])}, {fmt(t["control_hi"])}]'
    grid=[]
    for pr,label,arm in ((4012,"OneHot","dense"),(4989,"GatherElements","w1"),(4989,"GatherElements","w4"),
                         (11053,"Tile","fix")):
        t,=rows(S,method="ordinary",pr=pr,panel="held",arm=arm)
        z,=rows(S,method="joint",pr=pr,panel="held",arm=arm)
        choice={"dense":"密集写入","w1":"每线程 1 个","w4":"每线程 4 个","fix":"上游修复"}[arm]
        grid.append((label+" #"+str(pr),choice,t["original_recovered"]+"/"+t["original_losses"],
                     t["original_retained"]+"/"+t["original_gains"],t["original_forfeited"],
                     z["original_recovered"],z["original_retained"]))
    b.add("mechanism","code-tradeoff","消除回归时，其他输入还能保住收益吗？",f"""
    ONNX Runtime #4989 在合并版令每个线程最多处理 16 个元素。只改这个常数，重测同一批输入。下图纵轴为相对旧版的耗时，点为两轮确认的配对中位数均值，竖线包含两份旧版和两轮的联合区间。

    {figure("gather-controls","GatherElements 的 16 个留出输入，三种每线程工作量相对同一旧版的耗时")}

    **第 2 个输入为 32 × 48。** 改成 1 可消除回归，但 13 个原来加速的输入全部失去 1.10× 收益。改成 4 能保住全部 13 个。此时第 2 项耗时比 1.33，普通区间 {ci(a)}，联合区间 {ci(q)}，严格检查下不能确认仍慢逾 20%。

    {tab("改动|固定改法|恢复 / 慢|保留 / 快|失去|严恢复|严保留",grid,"llrrrrr")}

    这三项各有 16 个留出输入，在诊断实验中按普通判据复现了原清单所有回归和加速。恢复需相对合并版快逾 1.10× 且相对旧版增时不超 20%。失去还要求能排除原加速门槛且比合并版慢逾 10%。末两列使用更保守的联合区间。**同样是恢复一个慢输入，代价可以完全不同。**
    ""","INTERVENTIONS.md GRANULE.md ROLLBACK.md intervention_effects intervention_summary",kind="dense")


DISPLAY = {
    "restore":"阈值 1,024","sort":"行数门槛","dense":"密集","zero_dense":"清零再密集",
    "w1":"每线程 1","w4":"每线程 4","fix":"上游修复","from_input":"按输入","from_output":"按输出",
    "small":"旧块宽","generic":"禁共享","small_generic":"两者","both":"两者",
    "warp1024":"旧分派","no_reg":"禁寄存器",
}


def generalize(b):
    table=[]
    for pr in (28713,4012,4989,11053,46170,122970,144679):
        for t in rows(S, method="ordinary", panel="extra",pr=pr):
            a=t["arm"]
            joint,=rows(S,method="joint",panel="extra",pr=pr,arm=a)
            label=DISPLAY.get(a,a[1:]+" 线程")
            table.append((str(pr),label,t["stable"]+"/"+t["inputs"],t["recovered"]+"/"+t["loss"],
                          t["retained"]+"/"+t["gain"],t["forfeited"],t["created"],joint["created"]))
    assert len(table)==20
    b.add("mechanism","code-extra","把同一改法应用到额外输入，会新增回归吗？",f"""
    在每个诊断实验中去掉匹配的原清单和开发输入，按配置去重。逐行固定一项干预。恢复、保留的分母分别是这个网格上合并版相对旧版确认变慢或加速的输入数。**新增**要求合并版可排除慢逾 20%，干预后既比旧版慢逾 20%，又比合并版慢逾 10%。末列做联合校正。

    {tab("PR|干预|稳定 / 总数|恢复 / 慢|保留 / 快|失去|新增|严新增",table,"llrrrrrr")}

    **PyTorch #46170。** 在原清单中，指定为 256 或 512 线程都能恢复两个回归。到了另外 120 个设置，两种干预都恢复全部 38 个已知回归，但前者引入 19 个回归，后者未见新增。联合检查下，前者仍引入 17 个。输入多次复用，网格为诊断而设计。不同 PR 的计数不相加。
    ""","INTERVENTIONS.md intervention_summary intervention_catalog JOINT.md",kind="dense")


def full(b):
    if available():
        recover(b)
        tradeoff(b)
        generalize(b)
