"""Activation replays, same-shape controls and budgeted testing with fixed representatives."""
from collections import Counter
from statistics import median
from book import TABLES,fmt,one,pct,rows,tab,yes

N={"layer":"LayerNorm","softmax":"Softmax"}
G={"of":"OneFlow","pd":"Paddle","paddle":"Paddle"}
ORDERS={"first":"出现顺序","frequent":"高频","models":"模型最多","minimum":"最小",
        "maximum":"最大","extremes":"小大交替","path":"路径","boundary":"边界","uniform":"均匀随机"}


def count(ts,f):
    return sum(int(t[f]) for t in ts)


def table(phase="cold",menu="all"):
    t=rows("vtrace_changes",input="real",batch=1,dtype="all",menu=menu,phase=phase)
    assert len(t)==17
    return t


def section(b):
    if not (TABLES/"vtrace_changes.csv").exists():
        return
    q=table()
    assert count(q,"n")==11984 and count(q,"gate")==7
    alltests=rows("vtrace_checks")
    s=Counter(t["status"] for t in alltests)
    assert len(alltests)==47184
    u=rows("vtrace_settings")
    assert len(u)==204
    data=[]
    for sel in ("all","fresh","standard"):
        name={"all":"全部","fresh":"新形状","standard":"默认精度"}[sel]
        for p,pname in (("cold","单次"),("repeat","重复")):
            v=table(p,sel)
            data.append((name,pname,count(v,"n"),count(v,"invalid"),count(v,"unstable"),
                         count(v,"loss"),count(v,"confirmations"),count(v,"gain"),sum(yes(t,"gate") and int(t["loss"])>0 for t in v)))
    b.add("models","vtrace","把分类器运行时的中间张量交给历史实现",f"""
    扩样中有 17 个 LayerNorm 或 Softmax 改动。对 27 个有公开权重的分类器做调用清点，18 个存在符合条件的位置。逐次截取原模型的输入，分别送给两个历史版本。下表保留批量 1 的所有位置，逐项合并两种精度与该算子的所有 PR。

    {tab("范围|模式|点数|无效|漂移|回归|同时界|收益|放行慢",data)}

    放行慢为原开发测试达标的 7 项中，在该范围确认回归的改动数。新形状去除该 PR 早先清单中相同行数、列数和数据类型的输入。默认精度去掉两个 ConViT 的 FP16 前向。它们构造位置坐标时需设默认浮点类型，验证扩回 FP32 后坐标相同。

    单次真实输入回放有 498 个回归位置，全部还慢逾 2 µs。原先开发放行的 7 项只占其中 20 处，都来自 Paddle #31821。其余 478 个不能计入原先放行后的回归。

    共 464 个归一化位置、227 个概率计算位置。加入第二个批量和合成输入对照，三轮共 {len(alltests):,} 次尝试，{s["ready"]:,} 次进入计时。其余 75 次均为 FP16 数值检查失败，涉及 42 个不同的配置。每轮使用新图片。原模型只提供激活，**表中没有整模时间**。
    ""","VTRACE.md vtrace_sites.csv vtrace_settings vtrace_checks vtrace_changes",kind="dense")

    history=[]
    for x in sorted(q,key=lambda t:(t["op"],-int(t["gate"]),int(t["pr"]))):
        prior="?" if not yes(x,"prior_complete") else "有" if yes(x,"prior_harm") else "无"
        history.append((G.get(x["project"],x["project"])+" #"+x["pr"],"归一化" if x["op"]=="layer" else "概率",
                        "是" if yes(x,"gate") else "否",prior,x["invalid"],x["loss"],x["confirmations"],
                        x["loss2"],x["gain"]))
    b.add("models","vtrace-pr","同一 PR 在合成清单和模型输入上都回归吗？",f"""
    {tab("项目与 PR|算子|放行|原慢|缺|慢|严|绝对|快",history)}

    原慢为早先 16 个留出输入是否有回归，? 表示比较不完整。其余列用模型激活做单次回放。归一化每项 928 点，概率每项 454 点。缺为无效，严为通过同时界，绝对要求下界还慢逾 2 µs。放行与否仍取原开发判定。

    两个已放行且原清单有回归的改动 #38602 和 #78321，在本批输入均未检出。反方向的例子是开发未达标的 #30217。它在原清单没有确认回归，在这些激活上有 59 处。
    ""","framework_changes vtrace_changes vtrace_transport vtrace_cases",kind="dense")
    cross=[]
    for subset,label in (("gate","开发达标"),("outside","其余")):
        for old,caption in (("positive","有回归"),("negative","未检出"),("unknown","不完整")):
            cells=[one("vtrace_transport",menu="all",phase="cold",prior=old,actual=a,subset=subset)
                   for a in ("positive","negative","unknown")]
            ids="、".join(t["ids"].replace("|","、") for t in cells[:1] if t["ids"])
            cross.append((label,caption,*[t["n"] for t in cells],ids or "—"))
    reps=[]
    for op in N:
        for phase in ("cold","repeat"):
            z=rows("vtrace_repeats",op=op,phase=phase)
            subset=[t for t in z if int(t["loss"])]
            reps.append((N[op],"单次" if phase=="cold" else "重复",len(z),len(subset),
                         sum(t["lead"]=="loss" for t in subset),count(subset,"lead_joint"),
                         sum(int(t["gain"])>0 for t in subset)))
    b.add("testing","vtrace-transfer","每个形状只取第一次出现，会漏掉什么？",f"""
    第一张表按改动计数。按早先合成清单分行，单次模型激活分列。没有确认回归时，仅在全部有效且稳定时记作未检出，否则保留不完整。

    {tab("原状态|原清单|有回归|未检出|不完整|激活回归 PR",cross)}

    第二张表按 PR、精度和形状分组。首慢为代表位置确认回归，首报中还要代表位置在第一轮便报警。反转为同组中既有回归也有确认收益。不同位置还可能改变归一化权重，不能只归因于激活值。

    {tab("算子|模式|组数|任一慢|首慢|首报中|反转",reps)}

    单次回放时，首处覆盖了 54 个有慢点的归一化组中的 49 个，Softmax 则仅覆盖 24 组中的 2 个。组内没有方向完全相反的确认结果，仍然可以有的越过回归阈值，有的没有。
    ""","vtrace_repeats vtrace_transport vtrace_changes",kind="dense")
    compare(b)
    paired(b)
    for scope in ("gate","all"):
        budget(b,scope)


def compare(b):
    data=[]
    labels={"input1":"换值 ×1","input16":"换值 ×16","batch":"换批量"}
    for op in N:
        for phase,m in (("cold","单次"),("repeat","重复")):
            for tag,label in labels.items():
                v=rows("vtrace_matched",op=op,phase=phase,test=tag)
                ok=[t for t in v if yes(t,"valid")]
                switches=[t for t in ok if yes(t,"reversal")]
                strict=sum({t["lstrict"],t["rstrict"]}=={"gain","loss"} for t in ok)
                shape="归一化" if op=="layer" else "概率"
                data.append((shape,m,label,len(v),len(ok),sum(t["left"]=="loss" for t in ok),
                             sum(t["right"]=="loss" for t in ok),len(switches),strict))
    b.add("mechanism","vtrace-controls","固定形状和仿射参数，换成实际激活",f"""
    每种形状只取预定的第一处。换值从合成输入到实际激活，分别固定批量 1 或 16。换批量用同一模型位置的真实输入，从一张图变成含它的 16 张。后者也改变内容。对照中不动归一化权重。

    {tab("算子|模式|比较|计划|可比|左慢|右慢|反转|严",data)}

    慢为可比配对中各自的确认回归。反转要求一侧确认回归、另一侧确认加速。严列要求两侧都通过同时界。未观察到反转也不能排除更小的影响，尤其当两边都未越过确认门槛时。

    单次回放下，换值没有观察到反转。改变批量的 5 对反转都来自 OneFlow #6842，3 对在同时界下仍成立。该改动未通过原开发门槛。
    ""","VTRACE.md vtrace_matched vtrace_cases",kind="dense")


def budget(b,subset):
    title="原先放行的 7 项" if subset=="gate" else "完整 17 项"
    policy=[]
    for k,name in ORDERS.items():
        for p,pm in (("cold","单次"),("repeat","重复")):
            stats=[one("vtrace_policy",subset=subset,phase=p,policy=k,budget=j) for j in (1,2,4,8)]
            t=stats[1]
            policy.append((name,pm,t["positive"],*[fmt(u["joint"],2 if k=="uniform" else 0) for u in stats],
                           fmt(t["represented"],0),fmt(t["unverified"],2 if k=="uniform" else 0)))
    a=one("vtrace_policy",subset=subset,phase="cold",policy="first",budget=1)
    note=("两组风险是同一项 #31821 的两种精度。单次回放下，这些固定顺序即使各取八个代表也都漏掉它们。立即重复时，最大优先取四个便能找到两组。" if subset=="gate" else
          "单次回放时，高频优先测两处能覆盖 3,464 次调用，定位两组风险。最大优先只覆盖 154 次调用，也定位两组。两种策略的测试组合不同。")
    b.add("testing","vtrace-"+subset,f"{title}，同样配额能定位多少风险？",f"""
    每项分别测两种精度。按首次报警与后续复测在同一代表位置都成立计分。风险数来自所有真实位置。末两列为预算 2 时覆盖的调用点和报警却未定位的组数。

    {tab("选法|模式|风险|测 1|测 2|测 4|测 8|覆盖|未定位",policy)}

    单次模式中全部代表位置都测遍，{a["positive"]} 组风险中 {a["reachable"]} 组有代表位置确认回归，{a["screenable"]} 组能同点报警并确认。无效尝试也占配额。随机为无放回精确期望。

    {note}
    ""","vtrace_budget vtrace_policy vtrace_design.py",kind="dense")


def paired(b):
    effects=[]
    for p,mode in (("cold","单次"),("repeat","重复")):
        for target,label in (("old","父版"),("new","合并"),("change","新旧比")):
            base=dict(op="all",batch=0,phase=p,target=target)
            for m in ((5,10,20) if target=="change" else (10,)):
                q,u=[one("vtrace_pair_summary",**base,margin=m,method=a) for a in ("label","strict")]
                assert q["n"]=="2496"
                effects.append((mode,label,f"×{1+m/100:.2f}",q["lower"],q["higher"],q["bounded"],
                                q["unresolved"],int(q["unstable"])+int(q["invalid"]),u["bounded"],
                                int(u["higher"])+int(u["lower"])))
    z=one("vtrace_pair_summary",op="all",batch=0,phase="cold",target="change",margin=10,method="label")
    b.add("mechanism","vtrace-values","未见反转时，能给影响大小划出界限吗？",f"""
    在每个计时块内比较真实激活与合成输入，分别对父版、合并版和新旧耗时比计算。比值为 1 表示没有变化。以 ×1.10 为例，降要求上界低于 1/1.10，升要求下界高于 1.10，界内要求所有区间严格包含在两者之间。

    {tab("模式|目标|倍数|降|升|界内|未定|缺或漂|严界内|严升降",effects)}

    每行 2,496 对，覆盖两种精度和两种批量。用两个复测进程和两份父版分别检查。严列使用每侧第 3 个次序统计量，校正所有配对、两种模式和五种对比。对改动效果的判断取决于第三种比较。

    单次回放时，{int(z["bounded"]):,} 对新旧比的变化在 ×1.10 以内，{z["unresolved"]} 对未定，{z["invalid"]} 对无效。临界值按计时记录精度交叉相乘，恰在界上算未定。这项分析在首轮开始后加入。仅覆盖预选的代表位置。两类输入的权重、形状及启动相同，但各自有单独的对齐缓冲区，不能完全排除地址影响。
    ""","VTRACE_PAIRS.md vtrace_pair_inputs vtrace_pair_estimates vtrace_pair_summary",kind="dense")
