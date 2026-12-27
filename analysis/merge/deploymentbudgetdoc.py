"""Choosing a deployment, warning on it, and verifying the outcome."""
from book import TABLES, fmt, pct, one, rows, tab
from softdoc import pr

S = "deployment_budget_summary"
RULES = dict(uniform="随机",minimum="最小",maximum="最大",extremes="两端交替",
             frequency="调用最多",exposure="次数 × 大小")
DATA = "DEPLOYMENT_BUDGET.md deployment_budget_inputs deployment_budget_selection deployment_budget_summary"


def view(panel,policy,budget=2,method="local20",rule="primary",gate="admitted"):
    return one(S,panel=panel,policy=policy,budget=budget,method=method,rule=rule,gate=gate)


def headline(b):
    if not (TABLES/f"{S}.csv").exists():
        return
    data=[]
    for policy,label in RULES.items():
        early=view("first",policy)
        late=view("later",policy)
        assert (early["targets"],late["targets"],early["slots"],late["slots"])==("4","4","20","14")
        data.append((label,fmt(early["covered"]),fmt(early["located"]),
                     *(fmt(late[k]) for k in ("covered","miss_signal","located")),
                     fmt(view("later",policy,method="complete")["located"])))
    x=view("later","extremes")
    assert (x["covered"],x["miss_signal"],x["located"])==("3.5","2.0","1.5")
    b.add("decisions","deployment-budget","每项改动只测两个部署，能查出整模回归吗？",f"""
    **选到问题设置和在那里发出警告，是两个步骤。** 保留通过 RQ1 门槛且做过模型实验的 PR，前组 10 项、后组 7 项。两组各 4 项在至少一个设置中确认整模慢逾 1%。在每项 PR 内挑两个不同部署。每个部署测一次预定位置的局部工作负载，沿用首轮的多次配对。局部增时超过 20% 则报警。

    {tab("优先项|前组选中|前组定位|后组选中|选中未报|后组定位|后组整模测",data)}

    单位为 PR 数，满分各 4 项。只要选中一个整模确认变慢的部署就算选中。**定位还要求在同一部署报警。** 末列只改筛查信号，用全位置替换后的整模首轮增时超过 1%，需要运行模型。各行部署数相同，未控制秒数。

    **后组两端交替。** 预期选中 3.50 项，有 2 项在选中的回归设置上没有局部报警，定位 1.50 项。同一批选择改用整模筛查，定位 3.50 项。仅增加输入覆盖无法保证独立算子的门槛足够灵敏。

    排序前排除没有调用的设置，保留数值失败与不稳定项并扣除名额。大小取所测位置的张量元素数或逻辑规模，次数取实际受影响的调用数。同值均匀随机，按组合精确求期望。事后重放已测清单，不能凭四项回归确定普遍有效的排序。
    """,DATA,kind="dense")


def missed(b):
    details=[]
    names={"p70":"Pythia 70M","pythia":"Pythia 410M","qwen":"Qwen2.5 0.5B"}
    for t in rows("deployment_warning_settings",pr=144679,rule="primary",label="slower"):
        fields=dict(v.split("=") for v in t["detail"].split())
        assert t["local20"]=="0"
        details.append((names[t["model"]],fields["dtype"].upper(),fields["query"]+" / "+fields["total"],
                        t["sites"],*(pct(t[k],2,unit=False) for k in ("local","single","full","confirmed"))))
    assert len(details)==7
    a=[]
    for signal,desc in (("local20","局部 >20%"),("local20us","再限增时 >2 µs"),("local_band","局部 >1%"),
                        ("single_site","只换一处 >1%"),("complete","全部换 >1%")):
        t=view("later","uniform","all",signal)
        assert (t["adverse"],t["slots"])==("41","252")
        a.append((desc,*(fmt(t[k],0) for k in ("located","warn_slower","warn_faster","warn_inside",
                                                 "warn_unresolved","warn_invalid","warn_unstable"))))
    b.add("decisions","deployment-blind","测完全部部署，局部筛查还漏掉了什么？",f"""
    后组 7 项改动的 252 个实际调用设置中，4 项改动共 41 个设置确认整模变慢。以同一清单重放 5 种筛查。定位列为 PR 数，其余为触发门槛的设置数，按最终判定拆开。数值失败和基线不稳均不作回归证据。

    {tab("筛查依据|定位|慢|快|界内|未定|数值|不稳",a)}

    ### {pr(144679)} 的七个整模回归

    {tab("模型|精度|新增 / 总长|次数|局部|单处|全换|确认",details,"llrrrrrr")}

    变化均为耗时百分比。局部、单处、全换取进程 0，确认列为两个后续进程的全换点估计。位置取第一个注意力 Softmax，单处和全换均计整个前向。局部 0.00 表示计时点估计与旧版相等，不能证明没有开销。此处均为显式的 eager 注意力。

    **降低局部门槛也有代价。** 从 20% 改到 1%，在确认变慢的设置里多报 6 个，同时多标出 2 个确认加速和 15 个界内设置。这里没有给错报与漏报指定统一代价。
    ""","DEPLOYMENT_BUDGET.md DEPLOYMENT_WARNINGS.md deployment_warning_settings deployment_budget_summary later_transfer_cases",kind="dense")


def extra(b):
    a=[]
    for p,name in (("first","前组"),("later","后组")):
        for policy,desc in RULES.items():
            items=[view(p,policy,k) for k in (1,2,3,5,"all")]
            v=items[1]
            a.append((name,desc,*(fmt(t["located"]) for t in items),v["q025"]+"–"+v["q975"]))
    other=[]
    for panel,name in (("first","前组"),("later","后组")):
        for rule,gkeep in (("double","admitted"),("primary","all")):
            v=[view(panel,p,rule=rule,gate=gkeep) for p in RULES]
            other.append((name,"2% 放行" if rule=="double" else "1% 全部",v[0]["targets"],
                          *(fmt(q["located"]) for q in v)))
    b.add("audit","deployment-counts","预算增到五个设置，哪些缺口仍然存在？",f"""
    每项 PR 分别挑 1、2、3、5 个或全部实际触发的部署，不因报警提前停止。局部慢逾 20%，并且同一设置全换后确认慢逾 1%，才记一次定位。每项 PR 至多一次。前组和后组各有 4 项放行 PR 至少有一个部署变慢。

    {tab("样本|排序|1|2|3|5|全部|两次范围",a,"llrrrrrr")}

    各 PR 内的等分组无放回抽样，对每组用超几何概率计算漏检率。末列为两次预算下定位数量的 2.5% 和 97.5% 分位数，按不同 PR 的随机选择相互独立卷积。仅反映排序的随机性。

    ### 保持两次预算，改动判定界线或放行条件

    {tab("组|界线与样本|有慢|随机|最小|最大|两端|次数|乘积",other,"llrrrrrrr")}

    放行行仅把整模界线提高到 2%，全部行使用 1% 且包括未通过开发门槛的 PR。次数为调用次数，乘积为次数乘所测位置的规模。另直接枚举两两组合，独立复核 4,800 个期望值。
    """,DATA+" deployment_budget_prs deployment_budget_check.py",kind="dense")


def full(b):
    if (TABLES/f"{S}.csv").exists():
        headline(b)
        missed(b)
        extra(b)
