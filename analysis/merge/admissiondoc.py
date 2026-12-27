"""Use a PR as the decision unit. Compare historical claims, thresholds and rechecking."""
from book import TABLES,fmt,one,rows,tab,yes

FRAME={"A":"任务提取","B":"FlagGems","C":"FlashInfer","D":"注意力","E":"CUDA","F":"独立项目",
       "I":"llama.cpp","J":"ONNX Runtime","K":"PyTorch 归一化","L":"PyTorch 其他","M":"LMDeploy"}
POLICY={"minimum":"最小优先","maximum":"最大优先","extremes":"两端交替","boundary":"边界优先",
        "path":"路径优先","uniform":"均匀随机"}


def amount(v):
    return fmt(v,0 if abs(float(v)-round(float(v)))<1e-8 else 2)


def history(b):
    if not (TABLES/"review_panels.csv").is_file():
        return
    panels=rows("review_panels")
    assert len(panels)==16 and len({(z["pr"],z["index"]) for z in rows("review_matched")})==137
    metric={"cycles":"周期","latency":"时间","throughput":"吞吐"}
    cells=[]
    for p in sorted(panels,key=lambda v:(v["frame"],int(v["pr"]))):
        said=fmt(p["reported_min"]) if yes(p,"exact") else "近似"
        if p["reports"]!="1":
            said+="–"+fmt(p["reported_max"])
        label=metric[p["metric"]]+("＊" if yes(p,"alternatives") else "")
        source="是" if p["reported_pass"]=="1" else "否" if p["reported_pass"] else "—"
        local="是" if yes(p,"admitted") else "否" if yes(p,"eligible") else "排除"
        if yes(p,"repeated"):
            local="三轮"
        cell=f'[{p["frame"]} #{p["pr"]}]({p["url"]})'
        cells.append((cell,p["inputs"],label,said,source,fmt(p["speed0"]) if p["speed0"] else "—",
                      local,p["held_harmed"] if yes(p,"admitted") else "—"))
    b.add("changes","review-matched","公开的 16 组算子对比，按原有尺寸重测",f"""
    每个 PR 占一行。逐个尺寸算加速比，再取几何平均。放行要求平均至少 1.10×，且最慢一项的耗时增幅不超过 20%。分别应用于原文数字与本机测量。本机采用首次放行，多轮均放行标为“三轮”。末列只对本机放行的 PR 统计 16 项额外测试中确认的回归输入数。

    {tab("改动|尺寸数|原指标|原文加速|放行|本机加速|放行|回归",cells)}

    ＊ 指明使用发行版或自定义基线。原文数字按报告设备分组，多个设备需全部达到门槛。同一尺寸多次报告先取几何平均。近似值不计算放行结果。因诊断或撤回而排除的比较不参与推断。

    对 #122970 只取印出的十个宽度。尚未确定所有输入的分布、参数地址和宿主调用方式。不能由“本机放行”推出原仓库曾执行相同的测试。
    ""","REVIEW_EVIDENCE.md review_panels review_matched review_devices review_pairs.csv",kind="dense")

    groups=[("anchor","inventory","单点 · 全部记录"),("anchor","numeric","单点 · 有相对或成对数字"),
            ("anchor","operator_pair","单点 · 算子有成对数字"),("anchor","mapped","单点 · 能对应尺寸"),
            ("panel","inventory","整组 · 能对应尺寸"),("panel","exact","整组 · 排除近似值"),
            ("panel","reported_pass","整组 · 原文数字也放行"),
            ("panel","reported_non_alt","整组 · 再去已知不同基线"),
            ("panel","reported_all","整组 · 原文放行且没有变慢项")]
    data=[one("review_counts",gate=g,subset=s) for g,s,_ in groups]
    entries=[]
    for (_,_,label),x in zip(groups,data,strict=True):
        entries.append((label,x["prs"],x["eligible"],x["admitted"],x["confirmed"],x["plus2"],
                        f'{x["confirm_repeat"]} / {x["repeated"]}'))
    detail=data[6]
    affected=[z for z in panels if z["reported_pass"]=="1" and z["confirmed"]=="1"]
    assert len(affected)==int(detail["confirmed"]) and any(t["pr"]=="11053" for t in affected)
    prs="、".join(f'[{z["frame"]} #{z["pr"]}]({z["url"]})' for z in affected)
    b.add("changes","review-strict","开发者列出的测试全部纳入后，回归还在吗？",f"""
    对照两种合并条件。单点只需一个输入的本机加速达到 1.10×。整组对所有可对应的公开尺寸应用上一页的规则。留出测试始终保持不变。同一改动可以在几行重复出现。

    {tab("合并前能核实的条件|尝试|可比|放行|回归|另加 2 µs|三轮均放行时",entries)}

    “另加 2 µs”在两个相对区间都过线的基础上，要求同一个输入的两个绝对区间下界也过线。末列为三轮均通过开发门槛时的回归数和放行数。末两行是对“原文数字也放行”的不同限制。

    **最接近开发场景的证据。** 原文数字达标，且本机整组放行的 {detail['admitted']} 个 PR 中，另有输入确认回归的为 {detail['confirmed']} 个，涉及 {prs}。把这些输入加进测试，可以暴露原尺寸清单没有覆盖的情况。

    **能确认的是公开结果及本次重测。** 维护者还可能测过正文未列的情况。没有把入选推断成实际运行过性能 CI，也没有把全部改动说成承诺过普遍加速。
    ""","review_counts review_panels review_subjects review_claims.csv EVIDENCE.md",kind="dense")


def inventory(b):
    if not (TABLES/"frontier_counts.csv").exists():
        return
    parts=rows("frontier_inventory")
    assert len(parts)==175 and len({z["url"] for z in parts})==174
    assert sum(yes(p,"selected") for p in parts)==174
    t=[]
    labels=[*FRAME,"early","review","inventory"]
    caption={k:k+"　"+v for k,v in FRAME.items()}
    caption.update(early="A–F 去重",review="I–M 合计",inventory="登记总数")
    for s in labels:
        v=one("frontier_counts",subset=s)
        t.append((caption[s],v["attempted"],v["eligible"],v["admitted"],v["harm"],v["plus2"],
                  f'{v["inputs"]} / {v["queries"]}',f'{v["repeated_harm"]} / {v["repeated"]}'))
    a=one("frontier_counts",subset="inventory")
    assert a["attempted"]=="174"
    b.add("changes","pr-inventory","同一个 PR 只算一次，哪些改动进入了分母？",f"""
    所有参与同一类放行决策的记录共有 175 次尝试，覆盖 {a['projects']} 个代码仓库。A 和 E 各自比较过 vLLM #20331。下表保留各组全貌，汇总时保留 A 的首次尝试。未放行、诊断和撤回都没有被计为“未出现回归”。

    {tab("来源|尝试|可比|放行|回归|加 2 µs|回归输入 / 留出|三轮均放行时",t)}

    三轮列为开发输入每轮都通过时的回归数与放行数。绝对门槛列要求两个确认轮都支持额外耗时超过 2 µs。按放行改动记录，涉及回归的仓库有 {a['harm_projects']} 个。

    **分母的边界。** 登记总数用于核查，没有把异质清单当成总体抽样。A 使用公开提取版，E 使用一组输入。I 采用直接计时，J 至 M 以图回放为主。其余实验中不同分派、控制、源码重放与替换范围不再增加该清单的 PR 数。
    ""","FRONTIER.md change_index workload_index RESULT_INDEX.md frontier_inventory frontier_counts BUDGET_PORTABILITY.md",kind="dense")



def frontier(b):
    if not (TABLES/"frontier_decisions.csv").exists():
        return
    base=dict(target="relative",subset="review")
    rec=one("frontier_counts",subset="review")
    values=rows("frontier_decisions",budget=2,**base)
    assert len(values)==6 and len({x["cost_to_avoid_all"] for x in values})==1
    def score(t,label):
        return (label,*(amount(t[k]) for k in ("hit","located","false","deterministic","mixed")),
                fmt(t["excess"],signed=True),fmt(t["seconds"],1))
    table=[score(x,POLICY[x["policy"]]) for x in values]
    data=[]
    for subset,title in [("early","A–F"),("IJK","I–K"),("LM","L、M"),("review","I–M"),
                         ("readmitted","I–M 三轮"),("review","I–M 加 2 µs")]:
        v=one("frontier_decisions",target="plus2" if "µs" in title else "relative",subset=subset,
              transfer=1,budget=2)
        assert v["policy"]=="minimum"
        data.append((title,v["n"],v["harm"],v["cost_to_avoid_all"],v["false"],v["hit"],fmt(v["mixed"])))
    cost=values[0]["cost_to_avoid_all"]
    b.add("testing","frontier","给定同样的误拦上限，只看加速比有多大机会？",f"""
    I 至 M 有 {rec["admitted"]} 项放行。把开发门槛从 1.10× 一步步上调，每次挡住剩余加速比最低的一组。想拦下 {rec["harm"]} 项回归，即便事后知道答案，至少也会挡住 {cost} 项在留出列表中未确认回归的改动。

    ### 每个放行 PR 另测两个输入，首报即停

    {tab("排序|命中|定位|误拦|单门槛|混合上限|超出上限|补测秒",table)}

    单门槛是在该行误拦数以内能命中的最大回归数。混合允许在任意两道门槛间随机选择，限制平均误拦数。按所有相邻或不相邻的截点内插取最大值，给只看加速比的决策最有利的比较。其成本不包含额外测试，也不能展示具体的回归输入。

    ### 固定 A 至 F 选出的最小优先，移到后续列表

    {tab("来源|放行|回归|全拦所需误拦|实测误拦|命中|混合上限",data)}

    命中按 PR 核对。定位还要求触发报警的输入本身复现。随机行取精确期望。以上只比较给定清单上的选择，不能保证新 PR 有同样的误拦代价。
    ""","FRONTIER.md frontier_cutoffs frontier_decisions frontier_counts frontier_alarms",kind="dense")


def expense(b):
    if not (TABLES/"charge_summary.csv").exists():
        return
    def get(policy,limit,rule="resume",target="relative",subset="review"):
        unit="seconds" if isinstance(limit,float) else "queries"
        return one("charge_summary",rule=rule,target=target,budget=limit,policy=policy,
                   subset=subset,unit=unit)
    data=[]
    for cap in (1,2,3,5,.25,1.,5.):
        t=[get("uniform",cap,s) for s in ("alert","verify","resume")]
        m=t[-1]
        label=(str(cap)+" 个") if isinstance(cap,int) else (format(cap,"g")+" 秒")
        data.append((label,*(amount(x["found"]) for x in t),amount(m["repeat_calls"]),amount(m["open"]),
                     amount(m["over"]),fmt(m["seconds"],1)))
    row=get("uniform",.25)
    assert int(row["n"])*16==len(rows("charge_menus"))
    at=get("uniform",1.)
    b.add("testing","charge","把复测算进去，预算内还来得及确认几个？",f"""
    对 I 至 M 的 {row["n"]} 个放行 PR，每个都有 16 个额外输入，{row["harm"]} 个存在确认回归。让每个 PR 独立打乱这 16 项。以下是按实测成本计算的**精确期望**。每行的预算都逐个 PR 使用。

    {tab("限额|仅初筛|复核即停|继续找|复测次|待定|超时|合计秒",data)}

    **前三列比较定位数。** 仅初筛要求第一个报警按时出现，并且输入事后能复现。复核即停还要按时完成两轮复测。继续找在未复现时继续原顺序，直到确认或耗尽预算。后四列按继续找计算。待定指报警后未及时做完两次复核的 PR。

    以 1 秒为例，计入复测会减少 {amount(at['lost_verification'])} 项及时定位。未复现后继续测试又找回 {amount(at['recovered'])} 项，多花 {fmt(at['extra_seconds'])} 秒。输入数限额不限制重复次数。秒数限额计入到点前启动的最后一次测量，超时结果不算，时间照付。

    ### 成本是逐个输入的实测时间

    计入准备、数值检查、预热和两种计时路径。不含进程启动、预构建与开发测试。每个输入三轮各用自己的实耗。既有确认轮用来模拟复核，也用来定义参考标签。这里计算获得已有证据需要付出的成本。不能用它估计再次启动后标签的准确性。
    ""","CHARGE.md charge_menus charge_summary charge_decisions charge.py test_charge.py",kind="dense")
    table=[]
    for policy,label in POLICY.items():
        a=[get(policy,k) for k in (1,2,3,5,.25,1.,5.)]
        table.append((label,*(amount(x["found"]) for x in a)))
    compare=[]
    for p,label in POLICY.items():
        u=get(p,1.)
        compare.append((label,amount(u["found"]),amount(u["over"]),fmt(u["seconds"],1),
                        amount(get(p,1.,target="plus2")["found"]),
                        amount(get(p,1.,subset="repeated")["found"])))
    floor=get("uniform",1.,target="plus2")
    repeat=get("uniform",1.,subset="repeated")
    q=min(float(t["adjusted"]) for t in rows("charge_summary",subset="review") if t["adjusted"])
    statement=("没有达到 0.05" if q>=.05 else "有比较低于 0.05")
    b.add("testing","charge-fix","固定预算，把确认和继续测试都算进来",f"""
    仍按每个 PR 的首次报警决定是否复核。若未复现，继续执行同一份测试顺序。下表每一列的分母均为 {row["harm"]} 个有回归的 PR。只有及时完成验证才算找到。

    {tab("输入排序|1 个|2 个|3 个|5 个|0.25 秒|1 秒|5 秒",table)}

    ### 每个 PR 有一秒，换两个定义重算

    {tab("输入排序|定位|超时|合计秒|加 2 µs|三轮放行",compare)}

    “加 2 µs”要求初筛和确认同时超过相对、绝对门槛，分母为 {floor["harm"]}。“三轮放行”只看开发输入在三轮都放行的 {repeat["n"]} 项，其中 {repeat["harm"]} 项有回归。两个变体各自重算顺序中的停止位置。

    **与随机顺序比较。** 固定每个输入的实测时长和结果，对每个 PR 精确计算无放回排列的定位概率，再卷积得到总定位数的分布。对五种固定顺序、七个预算、三种处理和两种回归定义的 210 项主比较作 Bonferroni 校正，最小上尾概率 {fmt(q,4)}，{statement}。比较只针对这份固定清单。
    ""","charge_summary charge_decisions CHARGE.md charge_report.py",kind="dense")



def accounts(b):
    if not (TABLES/"account_counts.csv").is_file():
        return
    q=rows("account_counts",gate="admitted",target="relative")
    get={z["subset"]:z for z in q}
    assert get["inventory"]["account_attempted"]=="110"
    assert get["early"]["matching"]=="5"
    labels={"early":"A–F","review":"I–M","reported_pass":"公开对比达标","inventory":"合计去重"}
    rep=[]
    for key,name in labels.items():
        t=get[key]
        rep.append((name,t["admitted"],t["harm"],t["account_n"],t["account_max"],
                    t["repository_max"],t["matching"]))
    floors=[]
    for key in ("early","review","inventory"):
        for gate,target,name in (("admitted","relative","主条件"),("repeated","plus2","三轮且加 2 µs")):
            t=one("account_counts",subset=key,target=target,gate=gate)
            floors.append((labels[key]+"　"+name,t["account_n"],t["account_min"],fmt(t["account_average"]),
                           t["account_max"],t["matching"]))
    b.add("changes","pr-clusters","排除提交账号和仓库重叠，还剩几个案例？",f"""
    对 174 项尝试按 GitHub 提交账号分组，覆盖 110 个账号。其中 81 个账号只出现一次，另 29 个合计 93 项。下表“回归账号”与“回归仓库”分别统计至少一项放行后回归的组。公开对比一行使用公开成对数字达标且在本机整组放行的子样本。

    {tab("清单|放行|回归|放行账号|回归账号|回归仓库|互不重复",rep)}

    **同时去掉两种重叠。** 把账号和仓库分别排成两列，一个回归 PR 连一条边。取两端都不重复的最多条边。结果表还给出同样大小、能接触每条边的一组账号与仓库，验证不存在更大的匹配。

    ### 如果每个账号只留一个放行 PR

    {tab("条件|账号|最少回归|均匀取样期望|最多回归|两端不重叠上限",floors)}

    最少回归要求该账号的每个放行 PR 都有回归。最多回归只需有一个。末列还要求仓库不同。“三轮且加 2 µs”同时限制放行和回归幅度。账号可能包含多人协作，跨仓库仍可使用相同的代码。这里只检验两种可观测的重叠，不能保证统计独立。
    ""","ACCOUNTS.md accounts.csv account_counts account_cases account_source.py account_report.py",kind="dense")

def tags(b):
    if not (TABLES/"landing_summary.csv").is_file():
        return
    from statistics import median
    history=rows("landing_prs",kind="release")
    assert len(history)==43 and sum(int(t["tried"])>1 for t in history)==22
    tile=one("landing_prs",pr="11053")
    assert tile["tag"]=="v1.12.0" and yes(tile,"same_fix") and not yes(tile,"same_new")
    counts=[]
    for sym in ("J","K","L","M","releases","I"):
        v,h,c=[one("landing_summary",condition=k,sample=sym) for k in ("attempt","admitted","harm")]
        name="J–M　正式版" if sym=="releases" else sym+"　"+FRAME[sym]
        counts.append((name,v["selected"],v["same_new"],h["n"],h["same_new"],c["n"],c["same_new"]))
    first=one("landing_prs",pr="4012")
    second=one("landing_prs",pr="4989")
    assert yes(first,"same_new") and yes(second,"same_new")
    days=median(float(t["public_days"]) for t in history)
    b.add("changes","first-release","合并时的实现保留到第一个正式版本了吗？",f"""
    在 J–M 的 43 项改动中，逐项按发布时间检查稳定标签，直到通过 Git 祖先关系确认包含该改动。22 项必须跳过至少一个合并后发布的版本。合并到首个符合条件的版本间隔中位数为 {fmt(days,1)} 天。以 2026 年 12 月 25 日取得的公开记录为准。

    {tab("来源|含改动|同文件|放行|放行同文件|回归|回归同文件",counts)}

    “同文件”要求目标路径的整个 Git 文件对象与合并时一致。回归列沿用合并时的 A100 结果。“回归同文件”同时满足文件一致和合并时回归。两列都不能据此断言发行包的性能。

    ### 两种不同的发布历史

    **目标文件保留。** ONNX Runtime 的 [OneHot #4012]({first['url']}) 和 [GatherElements #4989]({second['url']}) 分别在 [{first['tag']}]({first['link']}) 和 [{second['tag']}]({second['link']}) 仍保留相同文件。依赖、构建与上层入口可能已经变化。

    **已有明确修复。** [Tile #11053]({tile['url']}) 的首个符合条件版本 [v1.12.0]({tile['link']}) 已包含 [#11187](https://github.com/microsoft/onnxruntime/pull/11187)，[该文件]({tile['file_url']}) 与修复时逐字节一致。因此用合并代码展示可检测性，用修复代码评估修复效果，不能说正式用户遇到了同样的回归。

    I 单列第一父链上最近的构建标签。9 个文件一致，8 个标签可查到发布记录。b7536 只有 Git 标签证据。构建标签无法与 J–M 的正式版本合并统计。
    ""","LANDING.md landing_summary landing_prs landing_candidates.csv landing_source.py landing.py",kind="dense")


def anchors(b):
    if not (TABLES/"anchors_panels.csv").is_file():
        return
    selected=[z for z in rows("anchors_panels",eligible=1,exact=1,alternatives=0)]
    def count(what,k,**kw):
        return one("anchors_counts",sample="aligned",joint=1,outcome=what,budget=k,cut=1.1,repeat=0,**kw)
    settings=[]
    for k in (1,2,3,5,"all"):
        yes_n=count("admitted",k)
        bad=count("confirmed",k)
        assert int(yes_n["denominator"])==len(selected)
        settings.append(("全部" if k=="all" else k,amount(yes_n["mean"]),
                         f'{yes_n["minimum"]}–{yes_n["maximum"]}',yes_n["varies"],
                         amount(bad["mean"]),f'{bad["minimum"]}–{bad["maximum"]}',amount(count("plus2",k)["mean"])))
    targets=[]
    for pr in (11053,46170,122970):
        p=one("anchors_panels",pr=pr)
        assert p["inside"]=="0" and p["admitted"]=="1"
        opts=[]
        for k in (1,2,3,5):
            z=one("anchors_choices",pr=pr,budget=k,repeat=0,joint=0,cut=1.1)
            opts.append(f'{z["pass_count"]} / {z["count"]}')
        targets.append((f'[#{pr}]({p["url"]})',*opts,p["held"]))
    b.add("changes","anchor-sensitivity","换一组公开输入，放行决定有多稳？",f"""
    保持 16 个额外测试不变，只换用 PR 正文列出的尺寸。穷举每项改动内大小为 k 的不重复组合，尺寸不足就全取。先看有明确数字、没有指明不同基线、可在本机完整重测的 {len(selected)} 个 PR。要求同一组合在原文各设备和本机初测都通过上页的双重条件。

    {tab("选取数|放行均值|范围|选择会改变决定|其中回归均值|范围|再加 2 μs",settings)}

    数值为改动数。均值对同一 PR 内的组合同等赋权，范围允许逐个 PR 任选组合。末列进一步要求至少一个留出回归的绝对差在两轮下界都超过 2 μs。此处估计的是固定数据下换输入的敏感性，不能由均值反推开发者选择某组合的概率。

    ### 三项已知回归，单看 A100 放行多少组合

    {tab("PR|选 1|选 2|选 3|选 5|留出回归",targets)}

    表内为通过组合数与全部组合数。三项都通过正文完整测试集，公开尺寸上未见确认回归，留出输入上仍有 9 例。多个较快的输入可能把几何平均拉过门槛。增加同一来源的测试，可以提高对该组收益的把握，也可能让更多带有其他风险的改动过关。

    同一尺寸沿用原进程里的测量，未改变顺序。统计不涉及作者省略了哪些实验。附表给出多轮同时通过及 1.25×、1.50×、2.00× 门槛的结果。
    ""","ANCHORS.md anchors_panels anchors_inputs anchors_choices anchors_counts anchors_probability")


def pilot_exclusions(b):
    if not (TABLES/"pilot_exclusions.csv").is_file():
        return
    filters=(("all","全部"),("no_example","去掉两个已知 PR"),("no_pilot","去掉原试点 PR"),
             ("no_pilot_repo","去掉试点仓库"),("no_extraction","去掉 A 组"),
             ("git_new_repo","同时去掉 A 和试点仓库"),("git_new_owner","同时去掉 A 和试点所有者"))
    def fields(t):
        return t["admitted"],t["confirmed"],t["joint2"],t["projects"],t["accounts"]
    data=[]
    for scope,label in filters:
        t=one("pilot_exclusions",subset=scope,dropped="")
        data.append((label,t["attempted"],t["eligible"],*fields(t)))
    out=[(t["dropped"],*fields(t)) for t in rows("pilot_exclusions",subset="git_new_repo") if t["dropped"]]
    assert len(out)==7 and min(int(t[2]) for t in out)==7
    b.add("changes","pilot-exclusions","去掉原试点涉及的项目，结论还成立吗？",f"""
    最初的两次回归来自 Liger #1112 和 vLLM #16828。原试点完成的 32 项比较来自 6 个仓库，其中 17 项按本研究的规则重测，另 15 项虽未进入主样本，仍保留它们的仓库用于排除。各行从同一份 174 项清单独立筛选，沿用原先的去重决定。

    {tab("筛选|登记|可比|放行|回归|严格|仓库|账号",data)}

    最后两列只数有回归的仓库和提交账号。严格列要求同一输入相对慢逾 20% 且多花超过 2 µs，沿用全样本同时校正。去掉 A 组就是整批去掉公开任务提取，不补回在 E 组出现的 vLLM #20331。按 GitHub 所有者排除还会从 pytorch/ao 扩至 pytorch/pytorch。

    ### 去掉 A 组与试点仓库之后，再逐个去掉一个项目

    {tab("本次另去掉|放行|回归|严格|仓库|账号",out)}

    **没有单一项目能解释全部观察。** 去掉 A 组和试点仓库后，余下 876 个留出输入中有 27 个回归，分属 12 项 PR。无论再删哪个仓库，仍有至少 7 项回归。这是事后敏感性分析。仓库不同，仍可能共享代码或作者。筛选也改变了算子组成，不能比较各行发生率。
    ""","PILOT_OVERLAP.md original_prs pilot_overlap pilot_exclusions change_index workload_index",kind="dense")
