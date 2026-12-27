"""Show admission and label transport without conflating their denominators."""
from book import TABLES,fmt,one,rows,tab,yes
from frameworkdoc import summary

TITLES={"graph":"原测","cold":"单次复跑","repeat":"紧邻调用","eight":"八连测"}
SHARED={32396,38602,40941,51131,77098,78409}


def ready():
    return (TABLES/"burst_matched.csv").exists()


def source(phase):
    return "framework_" if phase in ("graph","direct") else "burst_"


def main(b):
    if not ready():
        return
    locked=[]
    count=[]
    strict=[]
    for phase,title in TITLES.items():
        x=one("burst_matched",phase=phase,subset="original")
        assert (int(x["valid"]),int(x["primary"]))==(352,22)
        locked.append((title,*(x[k] for k in ("harm","labelled","matched","intersection","floor","robust_pr","gain"))))
        y=summary(phase=phase,src=source(phase))
        count.append((title,*(y[k] for k in ("primary","harm","adjusted","input_n","harmful_inputs","aa_harms"))))
        z=summary("kind=pair",phase,"public","every",source(phase))
        q=rows(source(phase)+"public",phase=phase,kind="pair",every=1)
        assert {int(t["pr"]) for t in q}==SHARED and all(yes(t,"complete") for t in q)
        losses={int(t["pr"]) for t in q if yes(t,"harm")}
        assert losses=={38602,40941,78409}
        strict.append((title,*(z[k] for k in ("primary","harm","harmful_inputs","floor","robust"))))
    b.add("changes","fw-burst","相同的 352 个输入，换计时方式还会回归吗？",f"""
    原测用 256 MiB 写入后的一次图重放。另开三组进程，在相同地址上随机交错测三种条件。单次复跑重复原测安排。紧邻调用先执行同一张图再测一次。八连测先执行一次含八次调用的图，再测同图并除以八。所有条件沿用相同的重测门槛。

    ### 固定原来放行的 22 项

    {tab("方式|回归 PR|回归点|原点仍亏|原 PR 交集|加 2 μs|严判 PR|收益点",locked)}

    原点仍亏只计原来的 24 个回归输入，原 PR 交集只计至少保留一个原点的改动。加 2 μs 是另要求两次确认的配对增量下界均超过 2 μs 的点数。严判 PR 还要两套旧版分母、同时界和 A/A 稳定。**八连测保留全部 24 个回归点，按绝对增量复核时只有 17 个点过线。** 后者分母是八连测发现的全部 31 个点。

    ### 每种方式各自做开发测试

    {tab("方式|放行|回归 PR|同时界 PR|留出点|回归点|A/A 回归",count)}

    从 37 项完整改动重新放行后，分母随测试方式改变。八连测的每次均值同时受重复访问和提交方式影响。这里未测缓存命中率，写入暂存区也不保证清空所有层级的缓存。
    ""","BURST.md burst_summary burst_matched burst_transport framework_summary",kind="dense")

    selected=[]
    for p,i in ((31821,1),(31821,3),(6869,9),(6869,10),(7351,9),(38992,2),(78409,10),(78409,11),
                (38602,16),(40941,4),(40941,13)):
        def flat(phase):
            t=one(source(phase)+"inputs",phase=phase,pr=p,index=i)
            return fmt(t["ratio"],3)+(" *" if yes(t,"harmed") else "")
        selected.append((f"#{p} / {i}",*(flat(phase) for phase in TITLES)))
    b.add("changes","fw-burst-pairs","公开输入全部达标的 6 项，回归始终在同 3 项",f"""
    从 10 个可复测且有作者前后数字的改动出发，各自用首轮本地测量检查每个公开配置均达到 1.10 倍。四种条件选出了完全相同的 6 项，共 47 个公开输入。每次按 96 个补充输入复核，都在 #38602、#40941、#78409 找到至少一处确认回归。

    {tab("方式|全部放行|回归 PR|回归点|加 2 μs 的 PR|严判 PR",strict)}

    ### 对照同一组输入的新旧耗时比

    {tab("PR / 编号|原测|单次复跑|紧邻调用|八连测",selected)}

    星号代表两次确认均超过 1.20 的判据。表中比值是三个进程的中位数，不能仅凭这一列判定。前六行来自更大的单点放行面板，用于展示对调用方式敏感的输入。

    **#78409 的相邻输入** 在同一行取前 16 项。长度 19,999 时重复调用才显现回归，20,000 时进入另一条路径。#38602 与 #40941 列出的损失对调用方式相对稳定。
    ""","BURST.md framework_grid.csv burst_inputs burst_public burst_summary framework_public framework_inputs",kind="dense")


def by_time():
    from figures import Canvas,GREY,INK,LINE,RUST,TEAL,BLUE
    from frameworkdoc import ORDER
    c=Canvas("framework-cost","在不同预算下定位首个确认回归的改动数",276)
    for i,title in enumerate(("两次测试","100 ms","250 ms","500 ms")):
        x=118+162*i
        c.text(x,19,title,15,INK,700)
        for j,(name,label) in enumerate(ORDER.items()):
            y=44+j*32
            if i==0:
                c.text(5,y+5,label,16,INK,700 if name=="observed" else 400)
                t=one("framework_policies",phase="graph",subset="all",policy=name,budget=2)
            else:
                t=one("fw_budget_limits",panel="locked",policy=name,limit=(.1,.25,.5)[i-1])
            value=float(t["located"])
            color={"uniform":GREY,"observed":RUST,"extremes":TEAL}.get(name,BLUE)
            c.line(x,y,x+104,y,LINE,1.6)
            c.rect(x,y-5,13*value,10,color)
            c.text(x+109,y+5,fmt(value,2) if name=="uniform" else str(round(value)),14,color,700)
        c.text(x,271,"0",13,GREY)
        c.end(x+104,271,"8",13,GREY)
    return c.finish()


def budget(b):
    if not (TABLES/"fw_budget_limits.csv").is_file():
        return
    from book import figure
    from frameworkdoc import ORDER
    table=[]
    subset=[]
    for name,label in ORDER.items():
        t=one("fw_budget_limits",panel="locked",policy=name,limit=.1)
        def sn(v):
            return fmt(v,2 if name=="uniform" else 0)
        table.append((label,sn(t["ready"]),sn(t["starts"]),sn(t["over"]),sn(t["unconfirmed"]),
                      fmt(t["within"]),fmt(t["seconds"])))
        def find(phase="graph",panel="locked"):
            return one("fw_budget_inference",phase=phase,panel=panel,budget=2,endpoint="joint",policy=name)
        z=find()
        subset.append((label,*(sn(find(p)["total"]) for p in TITLES),sn(find(panel="every")["total"]),
                       fmt(z["tail"],4) if name!="uniform" else "—",
                       f'{z["extremes_wins"]} / {z["extremes_losses"]}' if name!="uniform" else "—"))
    b.add("testing","fw-seconds","预算按次数还是按秒，影响选点结论",f"""
    锁定两个新项目原先放行的 22 项，8 项在其他输入发生回归。计首个报警点通过独立确认的 PR 数。两次测试与三种时间上限用同一指标。时间来自首轮日志回放，按 PR 单独分配。随机无放回列出精确期望。

    {figure(by_time(),"每行满格为 8 项。按实际启动分组要预先捕获 16 个输入的图，其他策略只准备实际选择的输入。")}

    ### 每个 PR 限 100 ms 时的代价

    {tab("选择顺序|就绪|启动数|超时|未证实|按时 s|实耗 s",table)}

    就绪指尚有时间开始第一项计时的 PR 数，启动数按输入计。超时指最后一个已开始步骤跨过上限的 PR 数。未证实计首个按时报警却未获复测支持。按时列只计限内完成的步骤，实耗还计入最后一步超出的成本。表中时间为 22 项合计，含进程内准备、检查、捕获和计时，不含编译、载入和另两轮确认。

    **实际启动只在 9 项上有时间进入计时。** 两次测试下的领先在 100 ms 时消失。从小到大和两端交替均能定位 5 项，前者总耗时更低。超时的输入不贡献检出数。
    ""","fw_budgets.py framework_policies fw_budget_times fw_budget_limits",kind="dense")
    b.add("testing","fw-probability","八个反例能支持多强的测试建议？",f"""
    这里比较两个候选输入中有没有至少一个同时满足首轮报警和独立确认。允许继续检查第二个点。前四列固定原来的 22 项，回归 PR 分母依次是 8、7、7、10。配对列为公开输入全部达标的 6 项，分母是 3。随机尾概率与胜负均按原测计算。

    {tab("选择顺序|原测|复跑|紧邻|八连|配对|随机尾概率|对两端 胜 / 负",subset)}

    ### 条件随机基线

    每项从 16 点等概率无放回取 2 点。如果有 h 点能报警并确认，漏掉这些点的概率是从余下 16 − h 点选两点的组合数，除以 120。不同 PR 分别抽样，逐项卷积求检出总数的精确分布。按时定位则枚举首个报警前可能完成的无报警集合，按出现概率加权。两者都在已测输入集合内比较。

    **原测检出至少 6 项的随机概率约 1.32%。** 这是一项事后比较，不能把多种预算与策略中挑出的尾概率当作验证新方法的证据。与两端交替直接配对时，实际启动只在一个 PR 上额外检出，反向为零，双侧精确符号检验为 1。更严格的公开子集两者同为 2/3。

    紧邻调用时，实际启动比幂次边界少检出一项。考虑前置成本、样本量和多次比较，证据支持为不同路径留预算，尚不足以认定一种固定排序普遍领先。
    ""","fw_budgets.py fw_budget_inference fw_budget_queries test_fw_budgets.py",kind="dense")


def host(b):
    if not (TABLES/"properties_escapes.csv").is_file():
        return
    tags={"none":"均为零","same":"同为正","fewer":"新版更少","more":"新版更多","all":"合计"}
    main=[]
    held=[]
    probes=[]
    for k,name in tags.items():
        valid=rows("properties_escapes",**({} if k=="all" else dict(change=k)))
        now=[q for q in valid if yes(q,"resolved")]
        strict=[q for q in valid if yes(q,"strict_resolved")]
        assert not any(yes(q,"graph_harmed") for q in now)
        def split(s):
            a=one("properties_groups",change=k,subset=s)
            return [name,*(a[j] for j in ("n","graph_harm","direct_harm","lookup_harm","copy_harm"))]
        main.append((*split("all"),len(now),len(strict)))
        test=[t for t in now if yes(t,"core") and not yes(t,"dev")]
        held.append((*split("held"),len(test)))
    for p in (45312,51131,72225,72623,40941,78409,78321):
        a=one("properties_controls",pr=p,index=0)
        probes.append(("#"+str(p),a["calls_old"]+" → "+a["calls_new"],
                       *(fmt(a[j+"_ratio"],3) for j in ("graph","direct","lookup","copy"))))
    assert len(rows("properties_escapes",resolved=1))==63
    b.add("mechanism","fw-submission","一次普通调用包含多少宿主端开销？",f"""
    在 37 个完整改动的 846 个输入上，用同一编译单元内的开关，控制每次都查询设备属性或使用同一设备的已保存描述。两者都记录显式查询位置经过的次数，不计其他库内部查询。表中计确认回归的输入个数，涵盖放行和未放行的改动。

    {tab("查询数|输入|图|普通|查|存|排除|同时界",main)}

    图与普通来自最初的图重放、直接提交。查与存来自同一新二进制内的六臂交错计时，每种模式都含两份旧版和一份新版。两组运行使用不同的随机种子。**排除**要求逐次查时确认回归，改用保存描述后两次确认的上界都低于 1.20，且新版逐次查相对保存描述的比值下界超过 1.10，增量下界超过 2 μs。要求两份旧版分母和 A/A 稳定，同时界为事后加严。

    ### 只计每项的 16 个留出点

    {tab("查询数|输入|图|普通|查|存|排除",held)}

    新版查询更多时，92 个确认点中 73 个在保存描述后没有再次确认，其中 63 个满足上述双向证据。**这 63 个在原图重放均没有确认回归。** 无查询的输入没有出现符合条件的案例。这里的直接计时反映独立绑定的提交开销，不能据此推断历史框架实际执行时间。
    ""","PROPERTIES.md properties_controls properties_groups properties_escapes properties_report.py",kind="dense")
    b.add("mechanism","fw-lookup","同一组 GPU 启动，测法足以改变方向",f"""
    下表给出七项开发输入。查询数是单次稳定调用的显式属性读取位置经过次数。四列为新旧耗时比，小于一表示新版快。查和存共用二进制，逐项核对图中的完整启动描述。普通和图使用最初的二进制。

    {tab("PR|旧 → 新|图|普通|查|存",probes)}

    **#51131 的 PReLU** 从无查询增加为四次。普通计时中新版耗时约为旧版的 17 倍。改成保存描述后只需约 71%，与图重放接近。#45312 的 TopK 在相同控制下从约 46 倍变为约 0.99 倍。

    **#72623 也从一次增加到四次**，但在这个大输入上，查、存和图的耗时比都在 0.21 附近。不能按每次查询一个固定常数去扣除延迟。反过来，#78409 的新版查询更少，逐次查会放大这个输入上的相对收益。

    ### 这项实验能归因到哪里

    每个时间段从 GPU 起始事件到完成事件，包含等待宿主提交的空档。同步方式、之前排队的任务和实际计算量都会影响结果。每次查询的主机延迟、缓存命中和实际硬件利用率均未单独测量。

    在计时前检查首次初始化和稳定调用。NVCC 重编译可能改写私有命名空间，跨二进制比较只屏蔽该标记。查与存之间比较原始名、线程块、网格、共享内存和出现次数。两次未计时的预检失败及修正一并保存。
    ""","PROPERTIES.md fw_variant.py properties.py properties_runs properties_controls",kind="dense")
