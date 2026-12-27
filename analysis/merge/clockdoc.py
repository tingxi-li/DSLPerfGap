"""Forward latency on the same wall clock and with an event pair on the same calls."""
from collections import Counter
from book import TABLES,one,fmt,pct,rows,tab,figure
import clock_figure

MODELS=clock_figure.MODELS
H=(1,4,16,128)
NAME={"tiny":"Tiny","qwen":"Qwen2.5","q3":"Qwen3","smol17":"Smol"}
STATES={"invalid":"缺","within":"界内","open":"未定","gain":"快","loss":"慢"}


def total(data,k):
    return sum(int(t[k]) for t in data)


def effects(t,key,panel="clock"):
    return one(panel+"_effects",pr=t["pr"],model=t["model"],shape=t["shape"],metric=key)


def point(t,key,panel="clock"):
    q=effects(t,key,panel)
    return "—" if q["status"]=="invalid" else (pct(q["vs_old"],1,unit=False)+
        {"gain":"↓","loss":"↑","within":"≈","open":"?"}[q["status"]])


def data(p,panel="clock"):
    return sorted(rows(panel+"_matched",pr=p),key=lambda v:(int(v["shape"]),tuple(MODELS).index(v["model"])))


def matched(b):
    if not (TABLES/"clock_matched.csv").exists():
        return
    d=data(1949)
    assert len(d)==16
    prior=[t for t in d if t["prior_reversal"]=="1"]
    assert len(prior)==8
    def count(x,k):
        return sum(t[k]=="loss_gain" for t in x)
    clock_figure.chart()
    b.add("models","clock-matched","同一个计时器下，图回放与普通调用还会反转吗？",f"""
    [bitsandbytes #1949](https://github.com/bitsandbytes-foundation/bitsandbytes/pull/1949) 更改 NF4 投影。用真实权重全换 154–196 个位置，重做 16 个设置。两种执行方式都测一次完整前向的同步墙钟时间，排除权重准备、图捕获和缓存填充。输入换成同一批新的 36 篇文档。

    {figure(clock_figure.FIG,"每行是同一模型、同一批输入。圆点指普通调用，菱形指图回放。右列为合并版相对父版的耗时变化，正数表示变慢。")}

    **普通调用变快、图回放变慢的有 {count(d,"wall")} / 16 个设置。** 原有的八项反转中，{count(prior,"wall")} 项在同一墙钟下复现，{count(prior,"event")} 项在同次调用的 CUDA 事件计时下也复现。新旧首选词有 {total(d,"predictions")-total(d,"same")} / {total(d,"predictions"):,} 次不同。若要求每次首选词一致，仍有 {count(d,"wall_matched")} 项确认反转。
    ""","FORWARD_CLOCK.md clock_effects clock_matched clock_validation",kind="dense")


def controls(b):
    if not (TABLES/"clock_matched.csv").exists():
        return
    seg=[]
    for p in (1746,1949):
        sub=data(p)
        for sense,label in (("wall","墙钟"),("event","事件"),("wall_margin2","2%"),("wall_margin5","5%"),
                            ("wall_relaxed","放宽对照"),("wall_matched","同词")):
            counts=Counter(t[sense] for t in sub)
            seg.append((p,label,len(sub),counts["loss_gain"],counts["gain_loss"],counts["gain_within"],
                        counts["same_gain"],counts["same_loss"],counts["open"],counts["invalid"]))
    match=rows("clock_validation")
    assert len(match)==864
    b.add("models","clock-margins","改变判定要求，保留下多少相反方向？",f"""
    同测两个历史改动。各行按图回放在前、普通调用在后。慢快指图回放确认变慢，普通调用确认变快。快平要求普通调用的整段界限落在容许范围内。只列部分组合，缺为任一计时未过检查。

    {tab("PR|判据|设置|慢快|快慢|快平|同快|同慢|未定|缺",seg)}

    三个新进程各 12 篇文档，每篇 5 个配对块。逐文档取中位数，合并两份父版的界限。24 个设置 × 12 种对比 × 2 份父版 × 2 端，在独立、共同中位数假设下用排序第 7 和 30 项控制整体错误率 5%。还要求三轮中位数都在同一判定区内。

    墙钟与事件的主门槛均为 ±1%，两种计时针对同一次调用。其余行从墙钟出发，分别改为 ±2% 或 ±5%，放宽重复父版的漂移门槛至 2%，或要求每次预测同词。表中 {total(match,"n_samples"):,} 次前向中 {total(match,"verified"):,} 次与各自普通调用的分数相同。新旧两版首选词不同 {total(match,"predictions")-total(match,"same")} / {total(match,"predictions"):,}。
    ""","FORWARD_CLOCK.md clock_effects clock_matched clock_validation",kind="dense")
    first=data(1746)
    def line(t):
        return (NAME[t["model"]],t["shape"],*(point(t,k) for k in ("graph_wall","eager_wall",
                        "graph_event","eager_event","eager_submit","between_wall")))
    b.add("models","clock-origin","另一项量化优化，两种调用方式能得到相似收益吗？",f"""
    [bitsandbytes #1746](https://github.com/bitsandbytes-foundation/bitsandbytes/pull/1746) 在同一对投影实现间比较。八种设置分别用同一模型、同一权重、同一文档和调用顺序。换入每层七个位置。1、4、16 为解码批量，128 为预填长度。所有数字是耗时变化百分数。

    {tab("模型|输入|图墙钟|普通墙钟|图事件|普通事件|提交|交互",[line(t) for t in first])}

    交互为同一配对块中普通调用的新旧比除以图回放的新旧比，再换算为百分数。↑ 确认高于 1%，↓ 确认低于 −1%，≈ 确认界内，? 未定，— 为未过门槛。提交列计主机调用开始到返回，不含最后同步，重复对照漂移需小于 3%。

    墙钟包含计时事件和最后同步。事件时间可以包含设备等待。提交时间也可能包括队列阻塞。三种数字都不能直接当作设备上所有内核运行时间之和。
    ""","FORWARD_CLOCK.md clock_requests clock_effects clock_matched",kind="dense")
    for p in (1746,1949):
        d=data(p)
        b.add("models","clock-lead-"+str(p),f"#{p}　预留提交时间后，耗时怎样变化？",f"""
        在起始事件之前加入约 55 ms 的同流设备工作。每格是事件计时的相对增时百分数。普通与图各比较正常执行和预留时间两种情况。末列是普通调用中，记录结束事件后起始事件仍未完成的次数。

        {tab("模型|输入|普通|预留|图|预留|提交|提前完成",
              [(NAME[t["model"]],t["shape"],*(point(t,k) for k in ("eager_event","eager_lead","graph_event","graph_lead","eager_submit")),
                sum(int(t["eager_"+k]) for k in ("old","aa","new"))) for t in d])}

        ↑ 确认慢、↓ 确认快、≈ 确认在 ±1% 内、? 未定，— 不可比。提交是未预留时的主机调用时间。每行按 3 个版本、36 篇文档、5 个块检查 540 次。普通调用 {total(d,"eager_ready")} 行、图回放 {total(d,"graph_ready")} 行全部先于起始事件提交完成。预留时间也可能改变运行状态。
        ""","FORWARD_CLOCK.md clock_effects clock_matched clock_validation",kind="dense")


def module(b):
    if not (TABLES/"mlp_queue_matched.csv").exists():
        return
    for p in (1746,1949):
        d=data(p,"mlp_queue")
        def item(q):
            return (NAME[q["model"]],q["shape"],*(point(q,k,"mlp_queue") for k in
                    ("eager_event","eager_lead","eager_shift","graph_event","graph_lead","graph_shift")),
                    "是" if min(int(q[x+"_ready"]) for x in ("eager","graph")) else "否")
        b.add("models","clock-mlp-"+str(p),f"#{p}　固定中间层输入，提前提交会改变方向吗？",f"""
        在相同的 36 篇新文档上收集中间层 MLP 的真实输入，单独调用完整 MLP。每次写入 256 MiB 暂存区并同步。普通和图各用同一个事件计时方法，在起始事件前加或不加约 8 ms 的同流工作。

        {tab("模型|输入|普通|预留|交互|图|预留|交互|全提前",[item(t) for t in d])}

        交互为预留后的新旧比除以正常新旧比的变化百分数。↑ 慢、↓ 快、≈ 界内、? 未定、— 不可比。每种执行方式各检查 540 次提交。全提前要求两种方式每一次都赶在起始事件前完成提交。

        只计每次都已提前提交的行，普通调用有 {total(d,"eager_confirmed")} 行确认反转，图回放有 {total(d,"graph_confirmed")} 行。延迟还可能影响缓存与调度，上述对照限于单个模块。
        ""","MLP_QUEUE.md mlp_queue_matched mlp_queue_effects mlp_queue_validation",kind="dense")
