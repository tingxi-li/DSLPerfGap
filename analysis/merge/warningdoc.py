"""Compare warnings for the whole change and warnings on a target workload."""
from book import TABLES,figure,fmt,one,rows,tab
from figures import Canvas,TEAL,BLUE,INK,RUST,GREY,LINE,PALE,pos

PANELS=("first","later")
NAME={"first":"前组","later":"后组"}
LABELS={"review_minimum":"最小优先","review_maximum":"最大优先","review_extremes":"交替极值",
        "review_boundary":"分块边界","review_path":"执行路径","review_uniform":"随机期望",
        "review_all":"全部补测","local20":"调用慢 20%","local20us":"再限 2 µs",
        "local_band":"调用慢 1%","single_site":"只换一处","complete":"全换复测","projected":"单次差 × 次数"}
SUMMARY="deployment_warning_summary"
CHANGES="deployment_warning_prs"


def options(panel,method="never",scope="all",rule="primary",opposed=0,gate="admitted"):
    return dict(panel=panel,method=method,gate=gate,rule=rule,opposed=opposed,subset=scope)


def outcome(*args,**kw):
    return one(SUMMARY,**options(*args,**kw))


def quantity(x):
    x=float(x)
    return str(int(x)) if x.is_integer() else fmt(x,1)


def flags(z):
    return " / ".join(quantity(z[k]) for k in ("caught","warn_gain","warn_inside"))


def spread():
    groups=[]
    for panel in PANELS:
        cases=[t for t in rows(CHANGES,**options(panel)) if int(t["adverse"])]
        groups.extend(sorted(cases,key=lambda r:-int(r["adverse"])))
    assert groups
    height=81+len(groups)*31
    c=Canvas("deployment-conflicts","出现整模回归的改动，同一改动也可能带来整模加速",height)
    c.text(4,18,"通过门槛的 PR",15,INK,700)
    for x,k in ((176,"变快"),(640,"变慢"),(703,"持平"),(771,"未决")):
        c.end(x,18,k,15,TEAL if x==176 else RUST if x==640 else INK,700)
    c.mid(410,18,"同一 PR 的设置数",15,GREY)
    bound=max(max(int(t[k]) for k in ("faster","slower")) for t in groups)
    tick=max(5,((bound+9)//10)*5)
    x=pos(-tick*2,tick*2,197,608)
    c.xaxis(x,[-tick*2,-tick,0,tick,tick*2],32,height-32,labels=[tick*2,tick,0,tick,tick*2])
    prior=None
    for i,r in enumerate(groups):
        center=47+31*i
        s=r["panel"]
        if prior and s!=prior:
            c.line(3,center-15,772,center-15,GREY,1.2)
        prior=s
        c.text(3,center+5,NAME[s],14,GREY)
        c.text(41,center+5,"#"+r["pr"],16,INK,700)
        a,b=int(r["faster"]),int(r["slower"])
        c.rect(x(-a),center-6,x(0)-x(-a),12,TEAL)
        c.rect(x(0),center-6,x(b)-x(0),12,RUST)
        c.end(176,center+5,a,16,TEAL,700)
        c.end(640,center+5,b,16,RUST,700)
        c.end(703,center+5,r["inside"],16,INK)
        c.end(771,center+5,r["unresolved"],16,GREY)
    return c.finish()


def dichotomy(b,details=True):
    if not (TABLES/(SUMMARY+".csv")).exists():
        return
    af,jm=(outcome(p) for p in PANELS)
    assert (af["decided"],af["adverse"],af["inside"],af["faster"],af["floor"])==("168","24","97","47","21")
    a=[]
    for p in PANELS:
        for kind,label in (("primary","±1%"),("double","±2%")):
            t=outcome(p,rule=kind)
            opposite=outcome(p,rule=kind,opposed=1)
            a.append((NAME[p],label,t["decided"],t["conflict_direct"],t["floor"],opposite["floor"],
                      t["gains_if_no_misses"],t["misses_if_no_gains_flagged"]))
    b.add("decisions","warning-limit","一条 PR 结论能否直接用于每个模型设置？",f"""
    维护者要决定是否排查一次改动，部署方要判断它是否会拖慢某个工作负载。这里保留 RQ1 放行的改动，按 RQ3 的全换相对全旧作判断。前组、后组沿用各自的模型样本。未通过数值、重复基线或路径检查的设置不参加计算。

    {figure(spread(),"仅画至少一处确认回归的 PR。绿色和橙色分别为整模变快和变慢的设置数。右侧另列在 ±1% 内和无法判定的设置。")}

    ### 假设已知每个设置的结果

    某 PR 有 H 个设置变慢，另有 B 个设置加速或在阈值内。若整项统一报警，连带标记 B 个。统一不报会漏掉 H 个。两种错误等价时，至少错 min(H, B) 个。每个 PR 单独取较小数再相加。未决项不计为安全。

    {tab("样本|界线|可判|双向 PR|最少错|仅快慢|全检出|留全收益",a,"llrrrrrr")}

    “仅快慢”删去持平项再算下界。末两列分别为不漏回归时至少会标记多少加速设置、保留所有加速设置时至少漏掉多少回归。界线改变时，原可判的设置也可能变为未决。这衡量统一决定的局限，不能据此认定项目不该合并。
    ""","DEPLOYMENT_WARNINGS.md model_settings deployment_warning_prs deployment_warning_summary",kind="dense")
    if details:
        policy(b)
        prediction(b)


def policy(b):
    t=[]
    for method,label in LABELS.items():
        if method=="projected":
            continue
        pair=[outcome(p,method) for p in PANELS]
        t.append((label,*(flags(x) for x in pair),*(quantity(x["warn_unresolved"]) for x in pair)))
    bases=[outcome(p) for p in PANELS]
    other="，".join(f'{NAME[p]} {flags(outcome(p,"always"))}' for p in PANELS)
    assert (outcome("first","review_all")["caught"],outcome("first","review_all")["warn_gain"])==("24.0","19.0")
    b.add("decisions","warning-scope","算子报警会标记哪些最终加速的模型设置？",f"""
    只用进程 0 报警，对照后两轮确认的整模全换结果。每格按 **命中变慢 / 同时标记变快 / 同时标记持平** 计数。分母为{other}。末两列为未决设置中被标记的数量。每个模型设置只计一次，两个样本分列。

    {tab("报警依据|前组|后组|前组未决|后组未决",t)}

    **同一个 PR 的设置共用报警。** 前六行用 RQ1 中两次额外算子测试，有一次报警就标记这项改动的所有设置。随机为各次抽样的期望。第七行遍历该 PR 全部留出输入。公开测试与整模调用未必同形。前组的注意力与 Top‑P 还从公开提取版换回了 Git 实现。

    **为每个设置单独报警。** 后五行使用预选的真实调用，先测单次耗时是否多 20%，再加上 2 µs 条件。其后用同一个 1% 界线，依次测试该调用、只换该处的模型和全换模型。最后一行已观测到目标设置的完整前向。各行所需计时量和准备成本不同，不能据此比较等预算效率。
    ""","DEPLOYMENT_WARNINGS.md frontier_alarms deployment_warning_settings deployment_warning_summary",kind="dense")


def prediction(b):
    a=[]
    for p in PANELS:
        for m in ("local20","projected","single_site","complete"):
            z=outcome(p,m,"clocks")
            rate=lambda k:fmt(100*float(z[k]),1)+"%" if z[k] else "—"
            a.append((NAME[p],LABELS[m],z["decided"],flags(z),quantity(z["missed"]),rate("rate"),rate("equal_rate")))
    bts=[]
    for p in PANELS:
        for gate,label in (("admitted","放行"),("all","全部")):
            z=outcome(p,"projected","clocks",gate=gate)
            bts.append((NAME[p],label,z["prs_n_forecast"],z["n_forecast"],
                        fmt(z["bias"]),fmt(z["mae"]),fmt(z["equal_mae"])))
    b.add("decisions","warning-forecast","一次算子差乘以次数，能帮助筛查吗？",f"""
    固定一个实际调用。以其单次配对差值乘以调用次数，除以进程 0 的整模全旧时间。预测变慢超过 1% 则报警。需要额外知道旧模型基线和调用次数。剔除局部用设备事件而整体用主机时钟的 ONNX Runtime 与 GAT，所有行都重算。

    {tab("样本|依据|可判|慢 / 快 / 持平|漏掉|错占比|按 PR",a,"llrrrrr")}

    前表只看已放行的改动。三数仍为被标记的设置数。错占比把漏掉回归与标记加速、持平等价相加，除以可判总数。末列先对每个 PR 单独计算，再等权平均。只有少数 PR 的模型设置会发生回归。

    ### 不作报警，只检查幅度

    {tab("样本|改动|PR|可估|有符号|绝对|按 PR",bts,"llrrrrr")}

    后表为预测减去确认期全换点估计的平均误差，单位为百分点。保留通过检查但方向未决的输入。绝对列先取绝对值，按 PR 列再对每项改动等权。模型里的其他位置可能具有不同形状、访存次序和调用开销。不能用某个调用的时间代表每一层。
    ""","CHOICE.md DEPLOYMENT_WARNINGS.md deployment_signals.py deployment_warning_prs deployment_warning_summary",kind="dense")
