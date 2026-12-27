"""Trace-based time and allocation, not an end-to-end MoE forward."""
from statistics import median
from book import TABLES,rows,one,fmt,tab,yes

MODELS={"gptoss":"GPT‑OSS","qwen3moe":"Qwen3","qwen36":"Qwen3.6","dsv2lite":"V2 Lite"}
PHASES={"prefill":"预填","decode":"解码","total":"累计"}


def for_request(table,k,**opts):
    result=rows("dispatch_trace_"+table,model=k,split="holdout",**opts)
    assert len(result)==12
    return result


def summary(k,ph,arm="new"):
    return one("dispatch_trace_summary",model=k,phase=ph,arm=arm,split="holdout")


def main(b):
    if not (TABLES/"dispatch_trace_requests.csv").exists():
        return
    timing=[]
    change=[]
    for k,name in MODELS.items():
        for ph,title in PHASES.items():
            t=summary(k,ph)
            assert t["valid"]==t["n"]=="12"
            timing.append((name,title,fmt(t["ratio"],3),fmt(t["lower"],3),fmt(t["upper"],3),
                           fmt(.001*float(t["delta"]),3,signed=True),t["harm"],t["gain"],
                           fmt(summary(k,ph,"aa")["ratio"],3)))
        z=for_request("requests",k,arm="new")
        a=summary(k,"decode")
        loss=[t for t in z if yes(t,"loss")]
        flips=[int(t["sustained_flip"]) for t in loss if t["sustained_flip"]]
        spread=(str(min(flips))+"–"+str(max(flips))) if flips else "—"
        change.append((name,fmt(100*median(float(t["prefill_old_share"]) for t in z),2),
                       sum(float(t["prefill_ratio"])<1 for t in z),a["all_sweeps"],len(loss),len(flips),spread))
    b.add("mechanism","dispatch-duration","某次预填充的索引开销降低，解码后还能保留吗？",f"""
    LMDeploy #4529。每个模型先留出 12 条提示，模型间复用同一组提示。预填列只计一次预填，解码列累计该提示的实际解码步，最后逐请求相加。**只计给定专家编号后生成区间和排序索引的时间**，没有执行其余模型计算。

    {tab("模型|阶段|新 / 旧|下界|上界|差值 ms|回归|加速|旧 / 旧",timing,"llrrrrrrr")}

    报告 12 个比值的中位数和符号区间。差值也在请求内配对，回归和加速仅按点估计跨过 1.20 和 1/1.10 的请求数统计。每模型仅两轮留出进程，同轮可能有相关性。

    {tab("模型|预填占比 %|预填快|解码全慢|累计转慢|持续转慢|所需步数",change)}

    预填占比取旧版的中位数。预填快只看差值符号，解码全慢要求五遍序列均比旧版慢。累计转慢要求预填快但加上解码后变慢。另按每遍的累计差取中位数，找出首次转慢且之后不再变快的步数，最后一列给出范围。两种中位数的顺序不同，转向数可能不同。
    ""","DISPATCH_TRACE.md dispatch_trace_requests dispatch_trace_summary dispatch_trace_times dispatch_trace_report.py",kind="dense")
    controls(b)


def controls(b):
    mem=[]
    cells=[]
    for k,name in MODELS.items():
        for ph,phase in list(PHASES.items())[:2]:
            t=summary(k,ph)
            kib=lambda key:fmt(float(t[key])/1024,1)
            mem.append((name,phase,kib("allocated_peak_old"),kib("allocated_peak"),fmt(t["allocated_peak_ratio"],3),
                        kib("requested_peak_old"),kib("requested_peak"),fmt(t["requested_peak_ratio"],3)))
            z=for_request("mechanisms",k,phase=ph)
            cnt=for_request("trace",k,arm="narrow",phase=ph)
            cells.append((name,phase,sum(yes(t,"clamped") for t in cnt),
                          *(fmt(summary(k,ph,x)["ratio"],3) for x in ("new","no_sort","narrow","both")),
                          fmt(median(float(t["interaction_us"]) for t in z),1,signed=True)))
    tests=rows("dispatch_trace_checks",split="holdout")
    assert all(yes(t,"valid") for t in tests)
    n=len({(q["request"],q["run"],q["model"],q["phase"]) for q in tests if int(q["different"])})
    b.add("mechanism","dispatch-memory","省下的内存能解释耗时吗？",f"""
    分开记录 LMDeploy #4529 两项目标。首末路由层各直接调用一次，分别记录 PyTorch 已分配和请求字节的峰值增量。每个请求取两层的较大值，再汇总 12 条提示的中位数。解码只测第一步。单位 KiB。比值先逐请求计算。

    {tab("模型|阶段|旧分配|新分配|比值|旧请求|新请求|比值",mem,"llrrrrrr")}

    下一表回到逐层计时。缩块只在分配项较少时压低分块上限，生效列为实际改变块宽的提示数。去排仅拿掉块内排序。每列与相同旧版比较，交互为两项都改减两种单项再加未改的新版，单位 µs。

    {tab("模型|阶段|生效|新版|去排|缩块|两项|交互",cells,"llrrrrrr")}

    96 个模型、提示与阶段组合中，{n} 个至少一次观察到同一专家内部顺序不同。所有分配项、专家区间和计数均通过核对。峰值只覆盖 PyTorch 分配器可见的内存。内存与时间是两种独立观测，不能由其中一项推断另一项的原因。
    ""","DISPATCH_TRACE.md dispatch_trace_memory dispatch_trace_trace dispatch_trace_checks dispatch_trace_mechanisms dispatch_trace_summary",kind="dense")
