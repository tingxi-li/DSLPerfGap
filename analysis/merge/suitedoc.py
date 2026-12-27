"""Historical CUDA CI, the source tree and independent local measurements."""
from collections import Counter

from book import EXP,fmt,link,load,one,pct,rows,tab,yes

TOP=28713
RMS=33137


def raw(name):
    return load(EXP/f"suite_{name}.csv")


def evidence(b):
    h,r,j,t,x,d,g=[raw(k) for k in ("heads","runs","jobs","logs","inputs","sources","grid")]
    assert [len(h),len(r),len(j),len(t),len(x),len(d),len(g)]==[55,25,64,2,654,11,795]
    assert len({v["pr"] for v in r})==4
    selected=[]
    for w in t:
        p=int(w["pr"])
        job,=[v for v in j if v["job_id"]==w["job_id"]]
        assert job["conclusion"]=="success"
        workflow,=[v for v in r if v["run_id"]==w["run_id"]]
        assert (workflow["conclusion"]=="success")== (p==TOP)
        files=[v for v in d if int(v["pr"])==p]
        cases=[v for v in g if int(v["pr"])==p]
        selected.append((link("ggml",p,f"#{p}"),f"[{w['device']}]({job['url']})","通过" if p==TOP else "失败",
                         w["rows"],sum(int(z["ci_n"]) for z in cases),sum(int(z["ci"]) for z in cases),
                         f"{sum(yes(z,'same') for z in files)} / {len(files)}"))
    keys="n m y z k ties inf dtype".split()
    cases=[v for v in x if int(v["pr"])==TOP]
    for side in ("old","new"):
        for actual,logged in zip(rows("topk_tests",side=side),cases,strict=True):
            assert all(actual[k]==logged[k] for k in keys)
            assert yes(actual,"passed") and yes(logged,"passed")
    top=[q for q in g if int(q["pr"])==TOP]
    panels=[]
    for title,name in (("仓库性能输入","perf"),("I 组另测","held")):
        part=[v for v in top if yes(v,name)]
        panels.append((title,len(part),sum(yes(v,"ci") for v in part),sum(not yes(v,"ci") for v in part)))
    assert panels[0][1:]==(171,4,167) and panels[1][1:]==(16,0,16)
    b.add("changes","suite-jobs","项目的 CUDA 作业实际跑了哪些输入？",f"""
    通过 PR 头提交查找 F 和 I 至 M 的 55 条 GitHub 记录。限定 pull_request 事件，每条最多读取 100 次工作流运行。只有 4 条返回记录，覆盖 25 次运行的 64 个首页任务。无法从空结果推断有无测试。

    {tab("llama.cpp|CUDA 作业|工作流|算子记录|目标精度|去重|文件一致",selected,"llcrrrr")}

    两条 GPU 作业日志的 Test 步骤都成功，且发生在合并前，均调用正确性模式。#33137 的工作流内还有失败任务。单个作业成功不能推出整个工作流通过，更无法说明项目设定过加速门槛。

    **#28713。** 日志给出合并前临时提交的两个父版本。无法直接获取临时提交。根据两端重建文件树，工作流、脚本、测试文件和 4 个 CUDA 文件都与落地版本一致。T4 日志中的 533 条 Top‑K 用例，在本地项目程序的两端逐条匹配，包括顺序、重复值选项和含无穷值的 6 条。PR 正文另报 527 条，三者分开记录。

    ### Top‑K 正确性输入能覆盖多少性能输入

    {tab("比较对象|不同输入|也在正确性清单内|清单外",panels)}

    528 个正确性配置只有 4 个同时在仓库的性能清单中。PR 新加的 40 个性能输入均未重合。I 组的三项确认回归也在正确性清单外。排除其余数据条件、只比较形状与 k，结论相同。

    **#33137。** 仅能关联到头提交，无法确定临时检出版本。所查的 4 个文件与落地版本均有差异。保留 121 条独立 RMS 测试，仅将 60 个 BF16 输入用于本地对照。这里的 T4 与 GB10 都来自公开日志，新增性能测量只使用 A100。
    ""","SUITE_CI.md suite_heads.csv suite_runs.csv suite_jobs.csv suite_logs.csv suite_inputs.csv suite_sources.csv suite_grid.csv topk_tests",kind="dense")


MENUS = {"ci":"正确性", "perf":"仓库性能", "union":"二者并集", "held":"另测 16 个"}
PRNAME = {TOP:"Top‑K", RMS:"RMS"}
TIMERS = {"direct":"直接", "graph":"图"}


def summaries(p,phase,menu):
    return one("suite_panels",pr=p,phase=phase,menu=menu)


def menu_rows():
    for p,title in PRNAME.items():
        for menu,origin in MENUS.items():
            regular=summaries(p,"direct",menu)
            graph=summaries(p,"graph",menu)
            assert regular["n"]==regular["valid"]==graph["n"]==graph["valid"]
            yield (title,origin,regular["n"],fmt(regular["speed0"]),regular["gain"],regular["harmed"],
                   regular["harm2"],regular["adjusted"],graph["harmed"],fmt(regular["seconds0"],1))


def policies(p,phase,menu,scale="relative",budget=2):
    return {r["policy"]:r for r in rows("suite_policies",pr=p,phase=phase,menu=menu,scale=scale,budget=budget)}


def ordered(p,phase,menu):
    d=policies(p,phase,menu)
    return (PRNAME[p],MENUS[menu],d["uniform"]["n"],d["uniform"]["harm"],fmt(d["uniform"]["located"],3),
            *("中" if float(d[k]["located"]) else "误" if d[k]["first"] else "—"
              for k in ("source","minimum","maximum","extremes","boundary","path")))


def switches():
    graph={t["index"]:t for t in rows("suite_cells",pr=TOP,phase="graph",ci=1)}
    original=rows("suite_cells",pr=TOP,phase="direct",ci=1,harmed=1)
    assert len(graph)==528 and len(original)==72
    assert Counter(t["rows"] for t in original)=={"2":52,"6":20}
    original.sort(key=lambda v:(int(v["rows"]),float(v["ratio"]),int(v["index"])))
    result=[]
    for a in original:
        c=graph[a["index"]]
        assert all(yes(a,k) for k in ("harm2","adjusted","stable"))
        assert yes(c,"gain") and yes(c,"stable")
        assert (a["old"],a["stratum"])==("cub","radix")
        result.append((a,c))
    return result


def flip_plot(pairs):
    from figures import Canvas, INK, TEAL, RUST, GREY, RBG, GBG, LINE, pos
    canvas=Canvas("suite-reversal","Top-K 相同输入，直接调用和 GPU 图回放相对父版的耗时",296)
    canvas.text(4,17,"新 / 旧耗时",15,INK,700)
    for x,color,shape,label in ((185,RUST,"diamond","直接调用"),(339,TEAL,"circle","图回放")):
        canvas.point(x,12,color,5,shape)
        canvas.text(x+13,17,label,15,color,700)
    canvas.end(771,17,"每条竖线连接同一配置",14,GREY)
    y=pos(.35,2.24,251,39)
    left=60
    for start,n,cap in ((left,52,"2 行 · 52 项"),(584,20,"6 行 · 20 项")):
        width=9.4*n
        canvas.rect(start,39,width,y(1.20)-39,RBG)
        canvas.rect(start,y(1/1.1),width,251-y(1/1.1),GBG)
        canvas.mid(start+width/2,278,cap,16,INK,700)
        for level in (.5,1,1.2,1.6,2.):
            canvas.line(start,y(level),start+width,y(level),GREY if level==1 else LINE,1.3 if level==1 else .8)
            if start==left:
                canvas.end(48,y(level)+5,fmt(level,1),15,INK)
    for j,(d,g) in enumerate(pairs):
        xc=(left+j*9.4 if j<52 else 584+(j-52)*9.4)+4.7
        yd,yg=y(d["ratio"]),y(g["ratio"])
        assert 39<yd<yg<251
        canvas.line(xc,yd,xc,yg,"#9bb0ba",1.2)
        canvas.point(xc,yd,RUST,4.1,"diamond")
        canvas.point(xc,yg,TEAL,3.4)
    return canvas.finish()


def reversal(b):
    from book import TABLES,figure
    if not (TABLES/"suite_panels.csv").is_file():
        return
    pairs=switches()
    regular=summaries(TOP,"direct","ci")
    graph=summaries(TOP,"graph","ci")
    seen=rows("suite_correctness",pr=TOP,ci=1)
    observed={t["index"]:t for t in seen}
    assert sum(int(observed[a["index"]]["old_difference"])==0 for a,_ in pairs)==21
    assert sum(a["ties"]==a["inf"]=="0" for a,_ in pairs)==45
    assert regular["harmed"]=="72" and graph["harmed"]=="0"
    selected=max(pairs,key=lambda t:float(t[0]["ratio"]))
    assert (selected[0]["rows"],selected[0]["width"],selected[0]["k"])==("2","2059","500")
    summary=[]
    for r,t in zip(selected,(regular,graph)):
        summary.append((TIMERS[r["phase"]],fmt(t["speed0"]),t["gain"],t["harmed"],
                        fmt(r["old_us"]),fmt(r["new_us"]),fmt(r["ratio"],3)))
    b.add("testing","suite-flips","同一份正确性清单，72 个输入的结论为何翻转？",f"""
    {link("ggml",TOP,"llama.cpp #28713")} 合并前，[CUDA 作业的 Test 步骤](https://github.com/ggml-org/llama.cpp/actions/runs/37794678453/job/113406468120)在 T4 通过。按日志重建 533 条 Top‑K 记录，去重为 528 项。保留并列值和无穷值选项，重新生成随机输入。在 A100 上给正确性清单增加性能计时。同一构建、每项同一张量。

    {figure(flip_plot(pairs),"取直接调用确认回归的全部输入，按行数分组，组内按直接调用耗时比排序。标记为三轮配对中位数的中位数。")}

    **直接调用慢的 72 项，图回放全部确认加速。** 72 项也都通过重复旧版检查、2 µs 下限与多重比较检验。去掉并列值及无穷值输入后还有 45 项。若额外要求新旧索引顺序逐次完全相同，仍有 21 项。

    {tab("计时方式|清单加速|确认快|确认慢|示例旧 µs|示例新 µs|示例比",summary)}

    前三列结果覆盖全部 528 项，加速为首轮几何平均。示例取直接调用耗时比最大的一项，2 行，每行 2,059 个值，k = 500。图回放中旧版变慢，新版变快。父版在流捕获时切换多行排序算法，不能把差别全部归给新版或少了一次主机提交。

    **合并前先分清目标环境。** 给正确性输入加上计时可以发现风险，仍需分别覆盖实际使用的调用方式。这里没有把项目作业时间当作内核时间，也没有把这份清单算成 528 个独立 PR。
    ""","SUITE_CI.md SUITE.md SUITE_CHECKS.md suite_cells suite_panels suite_correctness topk_bridge",kind="dense")


def comparison(b):
    from book import TABLES
    if not (TABLES/"suite_panels.csv").is_file():
        return
    pool=rows("suite_correctness")
    assert len(pool)==795 and all(yes(q,"valid") for q in pool)
    n=sum(int(t["checks"]) for t in pool)
    assert n==28620
    correct=rows("suite_dispatch",pr=RMS,ci=1,run=0)
    assert sum(yes(t,"proxy_mismatch") for t in correct)==10
    assert all(yes(t,"view") for t in correct if yes(t,"proxy_mismatch"))
    changes=[t for t in correct if yes(t,"changed")]
    assert sorted(int(t["width"]) for t in changes)==[2816,4096]
    top={n:summaries(TOP,"direct",n) for n in MENUS}
    graph={n:summaries(TOP,"graph",n) for n in MENUS}
    flips=[]
    for k,title in MENUS.items():
        fore={t["index"] for t in rows("suite_cells",pr=TOP,phase="direct",harmed=1) if yes(t,k)}
        back={t["index"] for t in rows("suite_cells",pr=TOP,phase="graph",gain=1) if yes(t,k)}
        flips.append((title,len(fore),len(fore&back),fmt(top[k]["worst"],3),fmt(graph[k]["worst"],3),
                      fmt(graph[k]["speed0"],2),"是" if yes(graph[k],"repeated") else "否"))
    b.add("testing","suite-menus","仓库的性能基准能替代正确性输入吗？",f"""
    直接计时与单次图回放分别预热并采集 31 个随机配对块，分 3 个新进程复测。Top‑K 和 BF16 RMS 共有 795 个不同配置，{n:,} 次逐臂检查全部通过。原项目的两条作业都只测了正确性。

    {tab("算子|输入|项|加速|快|慢|加 2|校正|图慢|秒",menu_rows(),"llrrrrrrrr")}

    加速为首轮几何平均，快与慢分别为确认加速和回归。加 2 与校正列独立加严回归定义。前几列均为直接调用，图慢为回放回归数。秒为第一轮合计，含准备与两种计时。并集共享交叉项，各行不能相加。

    ### Top‑K 在同一输入上更换计时方式

    {tab("输入|直接慢|回放转快|直接最大比|图最大比|图加速|图三轮过",flips)}

    耗时比列给每组最差配置的三轮中位数。图加速仍取首轮。三轮过要求每轮几何平均加速至少 1.10 倍且没有耗时比超过 1.20 的输入。直接调用的 91 个并集回归中，72 个来自正确性清单，19 个来自仓库性能表，交集为零。

    **BF16 RMS 的阴性结果。** 60 个正确性配置中仅两个改变了线程块或展开因子，行宽为 2,816 和 4,096。另有 10 个部分视图，行宽能被 4 整除，底层行距却不行。若只看行宽会把实际标量路径误填成向量路径。未发现回归也未达到整组加速门槛。
    ""","SUITE.md SUITE_CHECKS.md suite_grid.csv suite_panels suite_paths suite_dispatch suite_checks",kind="dense")


def costs(b):
    from book import TABLES
    if not (TABLES/"suite_panels.csv").is_file():
        return
    trials=[ordered(TOP,"direct",menu) for menu in MENUS]
    costs=[]
    for menu,title in MENUS.items():
        d=policies(TOP,"direct",menu,budget=5)
        costs.append((title,fmt(d["uniform"]["located"],3),fmt(d["uniform"]["seconds"]),
                      *(fmt(d[k]["seconds"]) for k in ("source","maximum","boundary","path"))))
        if menu!="held":
            assert all(not item["first"] for key,item in d.items() if key!="uniform")
    a=policies(TOP,"direct","ci")
    selected=[one("suite_cells",pr=TOP,index=i,phase="direct") for i in a["path"]["planned"].split()]
    assert [z["stratum"] for z in selected]==["bitonic","cub"]
    risky=one("suite_cells",pr=TOP,phase="direct",index=16)
    assert yes(risky,"harmed")
    b.add("testing","suite-budget","清单扩到几百项后，只挑两个还能找到回归吗？",f"""
    只看 #28713 的直接提交。先用同一项开发输入，再分别从四组中选取额外测试。若某组已含开发输入，先移除它。第一次报警就停止，在同一输入上复现计为定位。随机列是无放回抽取的精确概率。其余为固定顺序，“中”为定位，“—”为未报警。

    {tab("算子|候选来源|候选|慢|随机|原序|小|大|两端|边界|路径",trials,"llrrrrrrrrr")}

    **同一条路径内差别很大。** 正确性清单中有 339 项走新版基数选择，其中 266 项加速，72 项回归。开发输入已走过这条路径。以覆盖不同路径优先时，前两项分别进入双调排序和 CUB，错过了同一条新路径上的慢例。

    在另测的 16 项中，最大、两端和边界优先都找到同一项。每行 {risky["width"]} 个值，共 {risky["rows"]} 行，k = {risky["k"]}，多花 {fmt(risky["delta"])} µs。换一份候选清单后，这三种规则的结论也变了。

    ### 增至五项，确定顺序在三份项目清单上都未报警

    {tab("输入|随机概率|随机秒|原序秒|最大秒|边界秒|路径秒",costs)}

    原序按日志、仓库测试或另测列表中第一次出现的次序。并集先列日志。秒数含首次筛查的本地配置准备和两种计时，随机列对停止时刻取期望。不同清单时长差异很大。这里比较同一 PR 在固定备选输入上的结果，不能当成独立修改上的方法检出率。
    ""","SUITE.md SUITE_CHECKS.md suite_cells suite_policies suite_paths",kind="dense")


def ties(b):
    from book import TABLES
    if not (TABLES/"suite_effects.csv").is_file():
        return
    labels={"identical":"相同数据","repeated":"确有重复","ambiguous":"截点并列","unique":"截点分开"}
    counts=[]
    for p,method in TIMERS.items():
        for name,label in labels.items():
            x=one("suite_effects",phase=p,subset=name)
            counts.append((method,label,x["n"],fmt(x["median"],3),fmt(x["high"],3),
                           x["point"],x["increased"],x["reduced"],x["regular_harm"],x["requested_harm"]))
    data=rows("suite_interaction",duplicate=1)
    assert len(data)==198 and all(t["regular_harm"]==t["requested_harm"] for t in data)
    extreme=[]
    for p,method in TIMERS.items():
        t=max((r for r in data if r["phase"]==p),key=lambda r:float(r["median"]))
        extreme.append((method,t["width"],t["rows"],t["k"],t["divisor"],fmt(t["regular_ratio"],3),
                        fmt(t["requested_ratio"],3),fmt(t["median"],3)))
    changed=rows("suite_correctness",pr=TOP,ci=1)
    assert sum(int(v["set_difference"])>0 for v in changed)==56
    b.add("mechanism","suite-values","分数相同时，收益大小和回归判断会一起变吗？",f"""
    从 Top‑K 作业配出 156 对维度和 k 相同的配置。每对先生成相同的随机排列，再按仓库规则用不超过 10 的正整数作整除。k 小于 4 时除数为 1，57 对的输入指纹完全不变，作为阴性对照。其余 99 对确实引入并列值。

    {tab("计时|子集|对数|中位|最大|点变|升|降|原慢|后慢",counts,"llrrrrrrrr")}

    对每个输入计算新版 / 旧版时间，再以开启并列选项的比值除以原比值。大于 1 说明收益缩水或损失扩大。点变统计双向超过 1.20 倍的三轮中位数。升降用两个确认进程的次序统计界，同时校正 156 对、两种计时、两侧输入和两个方向。未按时间配对不同输入的计时块。

    ### 耗时比变化最大的两项

    {tab("计时|行宽|行数|k|除数|原比|后比|相对变化",extreme)}

    最后一列先在各轮作除法再取中位数。两个例子的收益都缩小，仍然快于旧版。在全部 99 对中，两种计时下都没有一对改变是否判为回归。

    末位截点有并列时，多个索引集合可满足相同的取值要求。528 个配置中，56 个曾与独立参考的集合不同。所有检查都要求索引在范围内且不重复、取值排序后完全一致。集合不同与索引顺序不同另记。
    ""","SUITE.md SUITE_CHECKS.md suite_effects suite_interaction suite_correctness",kind="dense")
