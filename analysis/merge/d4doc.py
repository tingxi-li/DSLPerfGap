"""Follow SGLang's review, landing, field report and subsequent fix."""
from collections import Counter

from book import EXP,TABLES,fmt,link,load,one,pct,rows,tab,yes

BASE="https://github.com/sgl-project/sglang/"
TAGS={t["name"]:t["sha"] for t in load(EXP/"decode_history_sources.csv")}
ISSUE=BASE+"issues/56817"
GIST="https://gist.github.com/jwojciechows/993b726afc9cf0df3c053d6f5a6c4a3a/ed6110327f5cfc54e3fc4932d9f0bb5088e56cee"
D="decode_history_"


def url(a):
    sha=TAGS[a]
    return f"[{sha[:7]}]({BASE}commit/{sha})"


def ok(t):
    return all(yes(t,k) for k in ("available","valid","stable"))


def effect(t,k):
    if not yes(t,"available"):
        return "缺测"
    if not ok(t):
        return "排除"
    return fmt(t[k+"_ratio"],3)+("↑" if yes(t,k+"_loss") else "↓" if yes(t,k+"_gain") else "")


def count(z,k):
    return sum(yes(v,k) for v in z)


def trace(b):
    if not (TABLES/(D+"outcomes.csv")).exists():
        return
    data=rows(D+"outcomes",source="history",phase="both")
    assert len(data)==31
    entry=rows(D+"checks")
    phases=rows(D+"outcomes")
    table=[]
    for m,tag in (("normal","常规"),("deterministic","确定")):
        for n in (1024,4096,16384):
            g=[v for v in data if v["mode"]==m and int(v["length"])==n and yes(v,"mla")]
            assert len(g)==5
            q=list(filter(ok,g))
            a=[v for v in q if yes(v,"d2_loss")]
            table.append((tag,f"{n:,}",len(q),count(g,"d2_loss"),count(a,"change_loss"),
                          count(q,"change_loss"),count(q,"recovered"),count(q,"persistent"),count(q,"net_loss")))
    dev,=[t for t in data if not yes(t,"mla")]
    direct=list(filter(ok,data))
    z=[t for t in direct if yes(t,"change_loss")]
    later=[t for t in direct if yes(t,"d2_loss")]
    pages=[t for t in phases if ok(t)]
    b.add("mechanism","decode-history","上线后，修补是否也覆盖评审时的工作负载",f"""
    [用户报告 #56817]({ISSUE}) 描述了分组解码的第一段在默认预算下的损失。{link("SGL",56818)} 随后把只执行一次的循环改用常量边界。这里追踪同一份文件后续每次变动，先返回上一组的 31 项输入。每个版本共用同一调度与调用环境，测两段完整调用。

    {tab("次序|源码|对应的证据",[
        ("旧版",url("parent"),"优化之前，与 v1.0.0 该文件相同"),
        ("合入",url("landed"),link("SGL",47410)),
        ("后续一",url("inkling"),link("SGL",52726)),
        ("后续二",url("orientation"),link("SGL",54696)+"，与用户报告、修补前的文件一致"),
        ("修补",url("fix"),link("SGL",56818)+"，与 v1.0.1 该文件相同")],"lll")}

    {tab("模式|长度|有效|前测慢|复现|合入慢|解除|仍慢|修后慢",table)}

    每行五个批量，按 1、2、3、4、8 取值。前测指独立的评审历史重放。复现只数前测和这次重放都判慢的项。其余三版判断都以同一旧版为参照。另一个开发输入在合入时耗时比为 {effect(dev,"change")}，修补后为 {effect(dev,"net")}。箭头标记确认慢 ↑ 或快 ↓。

    **合计**，前测慢的 {count(data,"d2_loss")} 项在本轮有 {count(later,"change_loss")} 项复现。本轮合入慢 {len(z)} 项中，修补后有 {count(z,"near")} 项回到 1.05 倍内，{count(z,"persistent")} 项仍超过 1.20 倍。{count(entry,"valid"):,} / {len(entry):,} 次层输出检查通过。{len(pages)} 个有效输入与计时口径组合中，{count(pages,"duplicate_alarm")} 个触发了重复基线警报。
    ""","DECODE_HISTORY.md decode_history_sources.csv decode_history_outcomes decode_history_checks decode_history_summary",kind="dense")
    external(b)
    paths(b)


def external(b):
    allq=rows(D+"outcomes",phase="stage1",mode="published")
    results=[]
    for t in sorted(allq,key=lambda v:(v["source"]=="control",v["cache"],int(v["batch"]))):
        if t["source"]=="extra":
            continue
        g=t["source"]=="control"
        results.append((t["cache"].upper(),t["batch"],"36 / 128" if g else "自动 / 8",
                        "—" if g else fmt(float(t["public_prior"])/float(t["public_parent"]),3),
                        fmt(float(t["public_fix"])/float(t["public_prior"]),3),
                        effect(t,"prior"),effect(t,"patch"),effect(t,"net")))
    assert len(results)==14
    probe=rows(D+"probe",cache="fp8")
    assert len(probe)==15
    fp8=(f"本机 FP8 通过支持检查。" if count(probe,"usable")==15 else
         f"三轮五版程序中有 {len(probe)-count(probe,'compiled')} 次未能编译或运行 FP8。按预设规则留空整组。")
    pub=[t for t in allq if t["source"]=="issue" and ok(t)]
    b.add("mechanism","decode-public","用户提供的复现输入在 A100 上怎样表现",f"""
    [复现脚本]({GIST}) 使用 9,000 个缓存词元、8 个查询头、1 个 KV 头、头宽 256。这里重建其输入，轮换八套 KV 缓存并按层取均值。表内只计第一段，每一格均是后者除以前者的耗时比。A100 的比值在同一进程内配对计算。

    {tab("缓存|批|请求 / 上限|G 前 / 旧|G 修 / 前|A 前 / 旧|A 修 / 前|A 修 / 旧",results)}

    G 表示上游在 GB200 的[报告]({ISSUE})和[修补对照]({BASE}pull/56818)，用原始公布值计算。A 是本机独立测量。**前**取修补的直接父版。控制组未报告早期值。{fp8}

    上游报告的 8 项中，本机可比较 {len(pub)} 项，其中修补前慢 {count(pub,"prior_loss")} 项，修补相对父版快 {count(pub,"patch_gain")} 项。箭头沿用双复测区间的判定。设备与采样方式均不同，此表不能据以估计服务吞吐量。
    ""","DECODE_HISTORY.md decode_history_public.csv decode_history_probe decode_history_outcomes",kind="dense")


def paths(b):
    entry=rows(D+"outcomes")
    codes={(v["case"],v["arm"]):v for v in rows(D+"code")}
    table=[]
    for phase,label in (("stage1","第一段"),("both","两段")):
        for included,tag in ((True,"评审"),(False,"复现")):
            for positive,step in ((False,"0"),(True,"正")):
                g=[t for t in entry if t["phase"]==phase and (t["source"]=="history")==included
                   and yes(t,"available") and (int(t["stride"])>0)==positive]
                live=list(filter(ok,g))
                comp=lambda t:[codes[t["case"],a] for a in ("orientation","fix")]
                drop=sum(int(a["first_loops"])>int(d["first_loops"]) for a,d in map(comp,g))
                table.append((label,tag,step,len(g),drop,count(g,"same_cubin_as_prior"),len(live),
                              count(live,"patch_gain"),count(live,"patch_within5"),count(live,"net_loss")))
    pairs=[]
    for k in ("public-bf16-0-64","public-bf16-36-64","normal-16384-1","normal-16384-8","deterministic-16384-8"):
        a,z=[one(D+"outcomes",case=k,phase=p) for p in ("stage1","both")]
        tag="复现" if a["source"]=="issue" else "对照" if a["source"]=="control" else "常规" if a["mode"]=="normal" else "确定"
        pairs.append((tag,a["batch"],a["cap"],a["requested"],a["width"],a["stride"],effect(a,"patch"),
                      effect(z,"patch"),effect(z,"net")))
    b.add("mechanism","decode-stride","后续修补改动了哪条执行路径",f"""
    代码根据分区上限和启动的程序数决定步长。**步长为零**是一个特殊记号。每个程序只负责一个分区。#56818 把这条路径的循环边界改为常数。**步长为正**时，一个程序仍然可以处理多个分区。两类路径分别看待。每行按输入计，重复计时与同一输入的八套缓存不增加样本数。

    {tab("计时|输入|步长|可用|少循环|同码|有效|修后快|持平|净慢",table)}

    少循环指第一段的 Triton 中间表示中循环数下降。同码指二进制文件逐字节相同。两个指标均以修补的父版为参照，不代表动态指令数。有效表示通过数值和重复对照。修后快与持平相对直接父版，持平须区间在 1.05 倍内。净慢相对最初旧版。

    {tab("输入|批|上限|请求|程序|步长|一段修 / 前|两段修 / 前|两段修 / 旧",pairs)}

    具体例子均为 BF16。复现与对照使用同一批 9,000 词元，另三行使用 16,384 词元。第一段另行计时。两段包含后续的归约。只比较末次修补的前后耗时，会漏掉此前已经留下且末次没有触及的差距。
    ""","DECODE_HISTORY.md decode_history_code decode_history_summary decode_history_outcomes",kind="dense")
