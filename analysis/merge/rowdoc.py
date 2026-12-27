"""One difficult probability row, and a document-disjoint check at complete scope."""
from collections import Counter

from book import TABLES, fmt, link, pct, rows, tab, yes

VOCAB = (32000,152064)
LEVEL = (2,4,8,12,16,18)
CITE = link("FI",2752)


def effect(x):
    if not yes(x,"valid"):
        return "×"
    flag="~" if not yes(x,"stable") else "↑" if yes(x,"harm") else "↓" if yes(x,"gain") else ""
    return fmt(x["ratio"])+flag


def difficulty(b):
    items = rows("pivot_summary",prep="evict")
    g = {(int(t["vocab"]),int(t["batch"]),int(t["level"]),t["which"],float(t["p"]),t["base"],t["arm"]):t
         for t in items}
    assert len(g)==len(items)==52*6
    probes=rows("pivot_iterations")
    numerics=rows("pivot_checks")
    table=[]
    for v in VOCAB:
        for k in LEVEL:
            def lookup(base,arm,batch=99,which="first",p=.5):
                return g[v,batch,k,which,p,base,arm]
            one_row=lookup("easy_old","old",1)
            start=lookup("easy_old","old")
            last=lookup("easy_old","old",which="last") if k!=2 else None
            allrows=lookup("easy_old","old",which="all") if k!=2 else None
            table.append((f"{v:,}",k,start["rounds"],effect(one_row),effect(start),
                          effect(last) if last else "—",effect(allrows) if allrows else "—",
                          effect(lookup("easy_new","new")),effect(lookup("old","new"))))
    reference = [effect(g[v,99,18,"first",1.,"easy_old","old"]) for v in VOCAB]
    b.add("mechanism","air-row","整批返回值相同，改第一行的两个概率",f"""
    {CITE} 用基数直方图替换逐行搜索。在 FP32 下构造最大值为 1/2 + ε、次大值为 1/2 − 2⁻ᵏ、第三项为 2⁻ᵏ − 2ε 的概率行。ε = 2⁻²⁰，其余正值合计 ε。保持每轮的排列不变。只要 p = 0.5，重归一化后都应只保留同一个位置。

    {tab("词表|k|轮|单行|首行|末行|全改|新首行|新 / 旧",table)}

    单行用批量 1，其余均为 99 行。前四个耗时比用原实现，比较改变指定行和保留全部 k = 2。新首行在合入版内做相同比较。末列比较同样改动首行后的新版 / 旧版。↑ 慢逾 20%，↓ 加速至少 1.10×，~ 重复旧版不稳，× 数值未过。冲刷后计时，取两轮确认均值。

    轮为一次确认进程中最慢一行的搜索次数。预先推导应为 2、3、6、8、11、12 轮。独立记录循环次数的副本在 {sum(yes(t,"match") for t in probes)}/{len(probes)} 次逐行检查里符合预期，{sum(yes(t,"exact") for t in probes)} 次输出与原函数精确一致。正式计时不含记录逻辑。

    52 格合计 {sum(yes(t,"valid") for t in numerics)}/{len(numerics)} 项数值检查通过。改用 p = 1 不搜索，两个词表下，原实现只改首行到 k = 18 的耗时比分别是 {" 和 ".join(reference)}。此时输出会变。
    ""","PIVOT.md pivot_summary pivot_runs pivot_checks pivot_iterations",kind="dense")


def cross_value(t,name):
    if not yes(t,name+"_valid"):
        return "×"
    tag = "~" if not yes(t,name+"_stable_aa") else {"1":"↑","-1":"↓","0":"","":""}[t[name+"_material"]]
    return pct(t[name+"_ratio"],1,unit=False)+tag


def replication(b):
    cases=rows("qasper_pairing",phase="full")
    assert len(cases)==24
    key={(t["model"],int(t["batch"]),float(t["p"])):t for t in cases}
    table=[]
    for k,name in (("tiny","Tiny"),("qwen","Qwen")):
        for batch in (1,16,99,128):
            table.append((name,batch,*(cross_value(key[k,batch,p],source)
                                 for p in (.5,.8,1.) for source in ("gov","qasper"))))
    totals=[]
    for phase,name in (("op","重归一化"),("post","含 Softmax"),("full","完整前向")):
        subset=rows("qasper_pairing",phase=phase)
        valid=[t for t in subset if yes(t,"both_valid")]
        stable=[t for t in valid if all(yes(t,k+"_stable_aa") for k in ("gov","qasper"))]
        counts=Counter((v["gov_material"],v["qasper_material"]) for v in stable)
        totals.append((name,len(subset),len(valid),len(stable),counts["1","1"],counts["-1","-1"],
                       counts["1","-1"]+counts["-1","1"]))
    b.add("models","air-qasper","换到互不重叠的论文窗口，抽样结果还在吗？",f"""
    {CITE} 的第一次模型实验允许同一篇报告出现在多个请求。改用 LongBench 的 Qasper。按编号对论文去重，取 144 篇，每篇抽 16 个不相交的 129 词元窗口。每个模型 2,304 个窗口，三个进程之间不共享论文。小批量使用同一批次的前缀。不同阈值和模型仍共享样本。

    {tab("模型|批|.5 报|.5 论|.8 报|.8 论|1 报|1 论",table,"lrrrrrrr")}

    报是 GovReport，论是 Qasper。按 p 值分列。TinyLlama 与 Qwen2.5‑0.5B Instruct 单步缓存前向，含 Softmax 和重归一化。表为新版相对父版的耗时变化（%）。↑ 和 ↓ 表示两轮区间都越过 ±1% 相应门槛，~ 代表重复计时不稳，× 数值未过。

    {tab("范围|对照|双有效|双稳定|同慢|同快|反向",totals)}

    每个范围都有 24 组模型、批量和 p 的组合。先要求两种语料的数值和基线都过关，再比较越过同一 1% 门槛的方向。每次仅测一次前向。语料和抽样方式同时变化，不能将差异单独归因于文档重复。
    ""","PIVOT.md qasper.csv qasper_summary qasper_pairing qasper_checks qasper_iterations",kind="dense")


def study(b):
    if (TABLES/"qasper_pairing.csv").exists():
        difficulty(b)
        replication(b)
