"""Expert routing in deployed architectures and under observed ID sequences."""
from statistics import mean
from book import TABLES, fmt, link, one, pct, rows, tab, yes


MODEL={"olmoe":("OLMoE",2,16),"qwenmoe":("Qwen",3,24)}
TRACE={"gptoss":("GPT-OSS",8,36),"qwen3moe":("Qwen3",4,48),
       "qwen36":("Qwen3.6",8,40),"dsv2lite":("DS V2",2,26)}
PATTERN={"distinct":"分开","prefix":"同前缀","repeat":"复制"}
CONTEXT={"prefix":"开头","suffix":"末尾","early":"早解码","late":"晚解码","iid":"随机"}
ORDER={"uniform":"随机","first":"首层","last":"末层","extremes":"首尾","fewest":"最少","most":"最多"}
PRESS={29354:"早",39016:"晚"}


def effect(x):
    status=x["material"]
    mark={"1":"慢","-1":"快","0":"","":"?"}
    return pct(x["ratio"],1,unit=False)+mark[status]


def layer_budget(source,pr,caption):
    table=[]
    for p,label in (("evict","单次"),("repeat","重复")):
        for k,name in ORDER.items():
            at=[one(source+"_efficiency",floor=0,prep=p,pr=pr,strategy=k,budget=j) for j in (1,2,3,5)]
            b=at[1]
            d=2 if k=="uniform" else 0
            table.append((caption+label,name,b["valid"],b["truth"],*[fmt(z["located"],d) for z in at],
                          fmt(b["hit"],d),fmt(b["false"],d)))
    return table


def replay(b):
    if not (TABLES/"trace_totals.csv").exists():
        return
    seq=[]
    for model,(label,m,n) in TRACE.items():
        for pattern,name in CONTEXT.items():
            a,c=[one("trace_totals",model=model,pr=29354,batch=m,pattern=pattern,prep=p)
                 for p in ("evict","repeat")]
            assert a["n"]==c["n"]==str(n)
            def harm(x):
                return x["harms"] if yes(x,"valid") else "?"
            seq.append((f"{label} ×{m}",name,n,fmt(a["active"],1),fmt(a["min_active"],1),
                        harm(a),harm(c),fmt(a["max_ratio"],2),pct(a["ratio"],1),pct(c["ratio"],1)))
    b.add("mechanism","expert-ids","真实路由记录里也有专家集中现象吗？",f"""
    从 [whitebadlabs 的四种模型路由记录](https://huggingface.co/datasets/whitebadlabs/moe-routing-traces/tree/7dd8d9cca234d89d4a39fe714855a04beff48477)中，用同一组请求构造达到直接路径上限的小批量。沿用 {link("vLLM",29354)} 的 BF16 计算。每个模型固定随机权重，每组固定激活和分数，只改变专家编号。开头、末尾取一次预填充的连续片段，早、晚解码分别从多条请求各取一行。随机则按 token 独立抽取专家。

    {tab("几何 ×批|来源|层|均值|最小|慢|复慢|最差 r|合计|复合计",seq,"llrrrrrrrr")}

    均值和最小值针对各层复测时的平均活跃专家数。慢与复慢为单次和立即重复时的回归层数，最差 r 取单次。合计比较各层孤立耗时之和，不能换算成整模延时。
    ""","TRACE.md trace_groups.csv trace_totals trace_positions trace_sums",kind="dense")
    policy=layer_budget("trace",29354,"")
    groups=rows("trace_totals")
    counts=[]
    for p,name in (("evict","单次"),("repeat","重复")):
        g=[t for t in groups if t["prep"]==p]
        assert len(g)==20
        counts.append((name,*[sum(int(x[k]) for x in g) for k in ("n","stable","gains","harms","harms2")],
                       sum(int(x["harms"])>0 for x in g if x["pattern"]!="iid"),
                       sum(int(x["harms"])>0 for x in g if x["pattern"]=="iid")))
    b.add("testing","expert-find","模型每层维度相同，应测哪几层？",f"""
    4 组尺寸 × 5 种路由。形状在同一设置的各层相同。先检查每层的确认结果。稳为父版重复测量在两轮差异都小于 1%。末两列分别给出 16 组记录和 4 组随机输入中至少一层回归的组数。

    {tab("准备|层次|稳|快|慢|加 2 µs|记录|随机",counts)}

    按首轮路由所用的平均专家数排序，按层序打破平局。提前拥有路由记录才可以使用这个顺序。遇首报即停。测 1 至 5 层各列为同层报警且确认的组数。末两列为测两层时，回归组中任意报警和无回归组误报的组数。

    {tab("准备|从哪测|组数|有慢|测 1|测 2|测 3|测 5|报中|误报",policy,"llrrrrrrrr")}

    每轮六组请求，数学、对话和代码各两组，三轮互不重叠。保留四模型都有足够记录的 972 个标识，再按固定规则取样。原数据是单请求记录，上述合批不代表实际流量。原始记录采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，这里只用子集构造批次和统计。
    ""","TRACE.md trace_sources.csv trace_efficiency trace_policy trace_checks",kind="dense")


def panels(model,cutoff):
    for batch in range(1,cutoff+2):
        for k in PATTERN if batch>1 else ("distinct",):
            yield dict(model=model,batch=batch,pattern=k)


def routed(b):
    if not (TABLES/"routed_full.csv").exists():
        return
    headings=[]
    for model,(label,cutoff,n) in MODEL.items():
        for a in panels(model,cutoff):
            effects=[]
            for pr in PRESS:
                g=one("routed_totals",pr=pr,prep="evict",**a)
                assert int(g["n"])==n
                x=one("routed_full",pr=pr,arm="all",**a)
                effects.extend([fmt(g["active"],1),g["harms"] if yes(g,"valid") else "?",
                                pct(g["ratio"],1,unit=False),effect(x)])
            headings.append((label,a["batch"],PATTERN[a["pattern"]],*effects))
    base=rows("routed_baselines")
    obs=rows("routed_full",arm="all")
    assert len(base)==612 and len(obs)==34
    top=sum(int(t["top1"]) for t in base)
    denom=sum(int(t["predictions"]) for t in base)
    b.add("models","expert-step","在真实解码中，路由和批量如何共同影响耗时？",f"""
    {link("vLLM",29354)} 与 {link("vLLM",39016)} 分列为早、晚。带发布权重的 OLMoE 与 Qwen1.5 MoE 分别有 16、24 个专家层，直接路径上限为 2、3。每行使用分开的文档窗口、共享前缀保留各自尾词，或整行复制。固定各版本父版构造的 128 token 缓存，测下一步。

    {tab("模型|批|输入|早 E|慢|Σ%|整模%|晚 E|慢|Σ%|整模%",headings,"lrlrrrrrrrr")}

    E 是层均活跃专家数。慢是单次回放确认回归层数。Σ 汇总各层孤立时间，整模为全部替换。快慢标注要求两轮区间越过 ±1%，? 为无效或 A/A 不稳。父版与原生实现的 top-1 一致 {top}/{denom}，最大相对 L2 为 {fmt(max(float(t["stock"]) for t in base),5)}。新旧实现之间另要求输出完全相同。
    ""","ROUTED_MODELS.md routed_full routed_totals routed_baselines routed_checks",kind="dense")
    changes(b)
    predict(b)


def changes(b):
    at=[]
    wall=[]
    for pr,k in PRESS.items():
        for model,(label,cutoff,n) in MODEL.items():
            for pattern,p in PATTERN.items():
                cfg=dict(pr=pr,model=model,batch=cutoff,pattern=pattern)
                group=[one("routed_full",arm=j,**cfg) for j in ("first","quarter","half","all","grouped","direct")]
                at.append((k,label,p,*[effect(x) for x in group]))
                if pattern=="prefix":
                    continue
                a=one("routed_wall",arm="all",**cfg)
                wall.append((k,label,p,fmt(float(group[3]["old_us"])/1000,2),effect(group[3]),
                             fmt(float(a["old_us"])/1000,2),effect(a),pct(1+float(a["worst_aa"]),1)))
    b.add("models","expert-force","同一批请求，改动覆盖范围或强制分支",f"""
    在两种模型的直接路径上限处比较。沿执行顺序替换第一层、四分之一、一半和全部。最后两列在同一输入、同一新版下强制所有层使用指定路径。每列都与全部使用父版的时间比，单位为百分比。

    {tab("PR|模型|输入|首|¼|½|全|分组|直接",at,"lllrrrrrr")}

    ### 在相同边界对照同步调用

    {tab("PR|模型|输入|旧图 ms|全图 %|旧同步 ms|全同步 %|同步 A/A",wall,"lllrrrrr")}

    同步计时覆盖一次解码的主机执行和设备完成，每个请求打乱顺序测七块。末列为两轮较大的父版复测偏差。两种测量均不含生成前缀、采样和调度。复制输入是一项干预，不能据此推测服务中共享路由的发生频率。
    ""","routed_models.py routed_full routed_scope routed_wall routed_wall_requests",kind="dense")


def predict(b):
    stats=[]
    detect=[]
    for pr,k in PRESS.items():
        for strategy,method in dict(zero="不变",**ORDER,all="全层").items():
            if strategy=='extremes':
                continue
            cols=[]
            for prep in ("evict","repeat"):
                a=rows("routed_predict",pr=pr,prep=prep,strategy=strategy)
                ok=[v for v in a if yes(v,"valid")]
                sign=[float(v["sign"]) for v in ok if v["sign"]]
                cols.extend([len(ok),fmt(mean(float(v["mae"]) for v in ok),2) if ok else "—",
                             str(len(sign)),fmt(sum(sign),2 if strategy=="uniform" else 0)])
            stats.append((k,method,*cols))
        for prep,n in (("evict","单次"),("repeat","重复")):
            q=[one("routed_efficiency",pr=pr,floor=0,budget=2,prep=prep,strategy=o) for o in ORDER]
            detect.append((k,n,q[0]["valid"],q[0]["truth"],*[fmt(v["located"],2 if j==0 else 0) for j,v in enumerate(q)]))
    b.add("testing","expert-predict","用单层时间推算全层替换，误差多大？",f"""
    首轮实测一层的新旧时间差乘以层数，或加总所有层时间差。用两轮复测的整模父版时间作分母。误差是各设置的平均绝对误差，单位为百分点。有变要求整模确认快或慢，同向只在这些设置中计数。随机取每层等概率的精确期望。

    {tab("PR|估计|单次|误差|有变|同向|重复|误差|有变|同向",stats,"llrrrrrrrr")}

    若只找任一局部回归，两层预算时有如下结果。最少与最多按首轮每层平均活跃专家数排序。命中要求首报位置确认回归。

    {tab("PR|准备|设置|有慢|随机|首层|末层|首尾|最少|最多",detect,"llrrrrrrrr")}
    ""","routed_predict routed_policy routed_efficiency routed_positions",kind="dense")
