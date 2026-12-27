"""Additional testing replayed in fresh workers, including observed prefix costs."""
from collections import Counter,defaultdict
from statistics import mean,median
from book import TABLES,one,rows,fmt,tab,yes
from testing import POLICIES, count

ARMS={"cohort":"新增 A","history":"B","dispatch":"C","lineage":"D"}
MODES={"direct":"直接","evict":"图单次","repeat":"图连续"}


def context(b):
    if not (TABLES/"context_prs.csv").exists():
        return
    g=[]
    for key,name in (("cohort","A"),("history","B"),("dispatch","C"),("lineage","D"),("native","E")):
        for mode,label in MODES.items():
            a=rows("context_prs",study=key,mode=mode)
            good=[q for q in a if yes(q,"complete")]
            base=[q for q in good if yes(q,"original_admit")]
            pos=[q for q in base if yes(q,"original_harm")]
            use=[q for q in good if yes(q,"admit")]
            tally=lambda v,k:sum(yes(t,k) for t in v)
            g.append((name,label,len(good),len(a),len(base),len(pos),tally(pos,"same"),tally(pos,"same_aa"),
                     len(use),tally(use,"harm"),tally(use,"floor2")))
    assert len(rows("context_prs"))==3*sum(v[3] for v in g[::3])
    b.add("testing","common-context","换成图回放，原先的回归还能复现吗？",f"""
    对 A–E 原始完整组再测一次直接提交、一次图回放和连续图回放。按需在两次调用之间恢复输入。共用输入、启动器和预热后的缓冲，打乱计时方式。旧版依赖主机逐个读取设备值的 vLLM #3 无法直接捕获，预先排除。E 另含与 A 重复的一项，不能跨行相加。

    {tab("组|计时|完整|登记|原放行|原慢|复现|稳复现|新放行|新慢|加 2",g,"llrrrrrrrrr")}

    任一计时方式有配置无效，整组 PR 均不用于三者比较。固定原放行和回归标签，复现要求同一 PR 至少一处原回归输入再次确认。稳复现还要求该输入的两轮重复旧版比值在 1/1.05 到 1.05 或差值小于 2 µs。末三列在每种计时方式内重新放行和确认。

    新一轮即使直接调用也改变了输入复用、分配和顺序。原记录与图回放的差异不能全部归因于抓图。三种方式都使用 CUDA 事件，直接路径可能包含主机提交间隙。
    ""","CONTEXT.md WORKERS.md context_counts context_prs context_inventory context_report.py",kind="dense")
    cases(b)


def cases(b):
    observations=rows("context_pairs",dev=0)
    grouped=defaultdict(dict)
    for r in observations:
        grouped[r["study"],r["id"],r["index"]][r["mode"]]=r
    inter=[]
    detail=[]
    assert all(set(g)==set(MODES) for g in grouped.values())
    for k,label in ARMS.items():
        selected=[a for (s,i,j),a in grouped.items() if s==k]
        for u,v,title in (("direct","evict","直接 → 图"),("evict","repeat","连续复用")):
            sets=[{j for j,a in enumerate(selected) if yes(a[m],"harm")} for m in (u,v)]
            x,y=sets
            inter.append(("A" if k=="cohort" else label,title,len(selected),len(x),len(y),
                          len(x&y),len(x-y),len(y-x)))
    for row in rows("context_prs",mode="direct",original_admit=1,original_harm=1):
        q=row["study"],row["id"]
        z=[a for (s,i,j),a in grouped.items() if (s,i)==q and yes(a["direct"],"label")]
        if not z:
            detail.append(("#"+row["pr"],"排除",*(["—"]*6)))
            continue
        cell=lambda m:[sum(yes(a[m],"harm") for a in z),sum(yes(a[m],"harm") and yes(a[m],"aa_ok") for a in z)]
        detail.append(("#"+row["pr"],len(z),*(n for mode in MODES for n in cell(mode))))
    b.add("testing","context-inputs","同一输入在三种调用方式下的判定",f"""
    上表纳入 A–D 的全部可配对留出输入，包括未过开发门槛的修改。直接 → 图在相同的计时前准备下改变启动方式。连续复用在图回放下去掉单次调用前的额外缓存操作。两者都显示确认回归输入数。

    {tab("组|干预|输入数|原慢|后慢|共有|消失|新增",inter,"llrrrrrr")}

    下表回到首轮放行且原始留出集确认回归的改动。只追踪原先回归的输入，列出每种方式仍确认回归的数量，以及再要求旧版副本稳定后的数量。

    {tab("PR|原慢|直接|稳|图单次|稳|图连续|稳",detail)}

    输入可能共享代码、进程和参数。表中较大的输入数不代表拥有更多独立的修改。原始回归标签保持不变。
    ""","CONTEXT.md context_prs context_pairs context_runs",kind="dense")


def measured(policy,method="observed",k=2,unit="queries",studies=ARMS):
    a=[one("order_summary",policy=policy,method=method,budget=k,unit=unit,study=s) for s in studies]
    return {key:sum(float(t[key]) for t in a)
            for key in ("n","harmful","hit","false","located","seconds","admitted","cases","late","over","over_s")}


def orders(b):
    if not (TABLES/"order_summary.csv").exists():
        return
    raw=rows("order_cases")
    g=[t for t in raw if t["position"]=="0"]
    assert len(g)==62*6*3
    a=[]
    counts=[]
    for s,label in ARMS.items():
        z=[t for t in g if t["study"]==s]
        eligible=[t for t in z if yes(t,"valid")]
        counts.append((label,len(z)//18,sum(yes(r,"truth") for r in z)//18,len(z),
                      len(eligible),sum(float(t["ratio"])<=1/1.1 for t in eligible),
                      sum(not yes(t,"valid") for t in raw if t["study"]==s)))
    for p,label in POLICIES.items():
        v=measured(p)
        h=measured(p,"replay")
        a.append((label,int(v["n"]),int(v["harmful"]),count(h["located"]),count(measured(p,k=1)["located"]),
                  count(v["located"]),count(v["hit"]),count(v["false"]),fmt(v["seconds"],1)))
    b.add("testing","order-count","按策略的次序真跑一遍，重放结论能否迁移？",f"""
    固定原本放行的 62 个改动、原确认标签及六种策略。每次在新进程先跑开发输入，再执行最多两个补测输入。三轮独立种子，轮内随机打乱 PR 和策略。共 {len(g):,} 个进程。开发重测未通过也保留。上表末列计所有未通过数值验证的执行，包括补测。

    {tab("组|放行|有回归|进程|开发有效|开发仍通过|无效输入",counts)}

    在新一批数据上，仍按第一个报警停止计费。执行时保留完整次序以便审计。每个策略仅纳入三轮均完整的 PR。均值以三轮各自的 PR 数求得。定位要求报警输入确实回归，检出只要求所在 PR 存在回归。误拦指没有确认回归的 PR 报警。

    {tab("策略|完整|有回归|重放 2|实跑 1|实跑 2|检出|误拦|秒",a)}

    重放和实跑列给出首报定位数，数字表示最多补测的输入数。重放对完全相同的测试次序沿用原第 0 轮计时。随机在这里只抽三份次序，完整随机期望仍见原表。最后三列均用实跑两项配额。秒数是六十二项中的纳入部分合计，启动、共同开发输入和后续确认不计。
    ""","ORDER.md WORKERS.md order_cases order_summary order_runs orders.py",kind="dense")
    spending(b)
    allocation(b)


def spending(b):
    summary=[]
    for sec in (.25,1.,5.):
        for p,label in POLICIES.items():
            results=[measured(p,z,sec,"seconds") for z in ("replay","new_cost","observed")]
            z=results[-1]
            summary.append((label,fmt(sec,2 if sec<1 else 0),*(count(y["located"]) for y in results),
                            count(z["false"]),count(z["over"]),count(z["late"]),fmt(z["over_s"],1)))
    b.add("testing","order-cost","限时测试中，变化来自测试开销还是报警结果？",f"""
    各 PR 独立计时，最多补两项。固定同一前缀，重放使用原始报警与成本，换价只更新每个测试的实跑耗时，实跑再更新是否报警。三列都统计平均定位的 PR 数，不按新一轮的开发输入重新放行。

    {tab("策略|秒|重放|换价|实跑|误拦|超时|晚报|超时秒",summary)}

    末四列均用实跑。超时计因最后一项超出上限的 PR 数，晚报计其中超时才报警的 PR 数。超时秒数是所有纳入 PR 的预算外工作时间总和，取三轮均值。耗时长的输入会放大总量。

    每次测试只在预算内启动。已启动的一次测量即使超时也收取完整成本，迟到的报警不能用于拦截。这里的上限是返回决策的时限。没有在 CUDA 活动进行到一半时中断进程。各轮都复用已有编译缓存。
    ""","ORDER.md order_summary order_runs order_cases policies.py",kind="dense")
    pr_detail(b)


def pr_detail(b):
    series=rows("order_cases",position=0,truth=1)
    prs=sorted({(t["study"],t["pr"]) for t in series})
    assert len(prs)==6
    records=rows("order_runs",budget=2,unit="queries",truth=1)
    by=defaultdict(list)
    codes={(v["study"],v["id"]):v["pr"] for v in series}
    for item in records:
        by[codes[item["study"],item["id"]],item["method"],item["policy"]].append(item)
    outcomes=[]
    for s,p in prs:
        for k,label in (("replay","重放"),("observed","实跑")):
            def show(method):
                trials=by[p,k,method]
                if len(trials)<3:
                    return "无效"
                return " / ".join(str(sum(int(float(t[field])) for t in trials)) for field in ("located","hit"))
            outcomes.append((ARMS[s]+" #"+p,label,*(show(policy) for policy in POLICIES)))
    b.add("testing","order-pr","真实次序下，每一项回归能否再次定位？",f"""
    仅列出新增 A 和 B 中原先确认回归的六个 PR。C 和 D 在该批放行的改动中没有确认回归。每次补测最多两个输入。每格为三轮中准确定位的次数 / 检出该 PR 的次数。

    {tab("改动|来源|最小|最大|两端|边界|路径|随机",outcomes,"llrrrrrr")}

    重放和实跑都以原来独立的两轮确认作参照。重放时，五个固定规则在三轮中沿用同一组报警。随机策略重放其对应的三个样本。实跑改变了进程和输入种子，固定策略也可能出现不同结果。

    当分母大于分子时，报警落在同一 PR 的其他输入。维护者可能因此发现需复核的修改，但若仅补测报警的配置，就无法复现当初的回归。测试清单外的风险仍然未知。
    ""","ORDER.md order_cases order_runs",kind="dense")


def allocation(b):
    vals=[]
    cost=[]
    for policy,label in POLICIES.items():
        def g(key,cap,rule="alarm"):
            return sum(float(one("repetitions_observed",study=s,policy=policy,cap=cap,rule=rule)[key]) for s in ARMS)
        assert all(g("invoked_pairs",num)==34*g("prs",num) for num in (1,2))
        vals.append((label,int(g("prs",2)),*(count(g(k,c)) for k in ("located","false") for c in (1,2)),
                    *(count(g("located",c,"plus2")) for c in (1,2))))
        cost.append((label,int(g("two_available",2)),*(fmt(g(k,c),1) for k in ("elapsed","stop_elapsed") for c in (1,2)),
                     *(fmt(g("event_us",c)*1e-6,2) for c in (1,2))))
    b.add("testing","order-34","固定 34 对调用，真实次序会改变投入和产出吗？",f"""
    新进程与上两页相同。每个补测输入先预热 3 对。方案一将 31 对测量留给一项输入。方案二给两项各 14 对，只有一项可选时按方案一处理。每项都做 10 次数值检查。按三轮均值，表内计 PR 数。

    {tab("策略|完整|定位 1|定位 2|误拦 1|误拦 2|加 2 定位 1|加 2 定位 2",vals)}

    加 2 要求报警时中位增量同时超过 2 µs，沿用原相对回归标签。下表均为秒。双项列计可选择两项输入的修改。全程取完整配额，首报取报警即停止的前缀。事件列只加两版 GPU 事件时间，不含预热。

    {tab("策略|双项|全程 1|全程 2|首报 1|首报 2|事件 1|事件 2",cost)}

    墙钟计时从构造事件前到第 14 或 31 对结束，含输入生成、预热和检查。用实测前缀重放短方案。实际运行仍做完第一项剩余的 17 对才开始第二项。真实提前停止时第二项的缓存状态可能不同。
    ""","REPETITIONS.md repetitions_observed repetitions_observed_prs repetitions.py",kind="dense")
