"""One request over time. Pair correctness, trajectory and elapsed time separately."""
from book import TABLES, fmt, link, one, pct, rows, tab, yes
from kvdoc import MODEL

STEPS=(0,1,2,4,8,16,32)
MODES={"matched":"同词","greedy":"贪心","eager":"即时"}
EAGER=("tiny","q25_3")
ABBR={"tiny":"Tiny","smol17":"Smol","q25_3":"Q2.5","q3":"Q3"}


def value(x,phase,d=1):
    p=phase+"_" if isinstance(phase,str) else f"through{phase}_"
    tag={"1":"慢","-1":"快","0":"","":"?"}
    if not yes(x,"valid"):
        return "缺"
    return pct(x[p+"ratio"],d,unit=False)+tag[x[p+"material"]]


def view(mode):
    for model in EAGER if mode=="eager" else MODEL:
        for n in (512,2048):
            x=one("request_summary",model=model,mode=mode,prompt=n)
            yield model,n,x


def timing(b):
    if not (TABLES/"request_summary.csv").exists():
        return
    accum=[]
    breakdown=[]
    for m,n,x in view("matched"):
        accum.append((ABBR[m],n,*[value(x,j) for j in STEPS]))
        def ms(t):
            return fmt(float(x[t])/1000,2)
        breakdown.append((ABBR[m],n,ms("through0_old_us"),ms("through0_new_us"),
                          ms("decode_old_us"),ms("decode_new_us"),
                          value(x,"decode"),ms("through32_old_us"),value(x,"wall")))
    b.add("models","request-growth","从空缓存开始，一次请求累计多久？",f"""
    用 {link("vLLM",16828)} 的两套实现分别跑完整个请求。FP16、批量 1。先整段预填充，再喂同一文档的后续 32 个词元，逐步更新 KV。每次都计算下一个词的 argmax。横轴是已完成的额外解码次数，0 对应预填充结束。表内为累计耗时相对父版变化的百分比。

    {tab("模型|提示|0|1|2|4|8|16|32",accum)}

    快、慢要求两次复测区间都越过 ±1% 且 A/A 稳定。未判定时只列点估计，? 为 A/A 未过，缺为数值不合格。离散测点只能划出区间。

    ### 预填充和后续 32 步分别计时

    {tab("模型|提示|旧提示|新提示|旧解码|新解码|解码 %|旧全程|墙钟 %",breakdown)}

    时间单位 ms。前四个时间列来自同一组图回放。墙钟从主机开始提交到设备完成，含更新长度和输入，不含加载、分词、调度和初次捕获。每行有 12 份复测文档，汇总后的分段中位数之和可以不同于整段中位数。
    ""","REQUEST.md request.py request_summary request_curves request_effects",kind="dense")
    sensitivity(b)
    numerical(b)
    forecast(b)


def sensitivity(b):
    scenarios=[]
    for mode in ("greedy","eager"):
        for m,n,x in view(mode):
            ref=one("request_summary",model=m,mode="matched",prompt=n)
            scenarios.append(("贪心" if mode=="greedy" else "即时",ABBR[m],n,
                              value(x,0),value(x,"decode"),value(x,32),value(ref,32),
                              value(x,"wall"),fmt(100*float(x["through32_worst_aa"]),2)))
    names="、".join(f"{ABBR[m]} 为 {v}" for m,v in MODEL.items())
    b.add("models","request-modes","允许模型自由选词，计时结论还成立吗？",f"""
    在同一批输入上，把文档指定的词元改为各自选择的下一个词元，固定 32 步，忽略停止符。另在两个模型上保留文档输入，改用即时执行，包含 Python 适配层。每次仅改变一个因素，新旧实现分别从空缓存开始。

    {tab("条件|模型|提示|起点|解码|全程|同词图|墙钟|A/A",scenarios,"llrrrrrrr")}

    各列单位为百分比。同词图重列固定输入的 CUDA 图全程，便于逐行比较。最后一列是当前条件下重复父版全程的较大偏差。解码一列只计后续 32 步。贪心运行一旦分叉，之后的性能差可能混合了输入差异。保持相同词元是主要比较。

    {names}。A100 上显式选用历史 Triton 路径。设备支持其他默认后端，本组只解释这个选择下单请求的结果。
    ""","REQUEST.md request_summary request_checks request_runs",kind="dense")


def numerical(b):
    t=[]
    records=[x for x in rows("request_checks") if x["run"] in ("1","2")]
    for mode in MODES:
        for m,n,x in view(mode):
            z=[r for r in records if r["model"]==m and r["mode"]==mode and r["prompt"]==str(n)]
            assert len(z)==36 and x["choices"]=="396"
            def valid(k):
                return sum(yes(r,"valid") for r in z if r["arm"]==k)
            def peak(k):
                v=[r["reference_max_l2"] for r in z if r["arm"]==k]
                return fmt(max(map(float,v)),5) if all(v) else "缺"
            t.append((ABBR[m],n,MODES[mode],valid("old"),valid("aa"),valid("new"),
                      peak("old"),peak("new"),x["equal_choices"],x["divergent"]))
    b.add("models","request-choices","每个时点分别检查输出和选词",f"""
    每行 12 份复测文档，每份 33 个位置。前三个计数是通过与原生稠密注意力比较的文档数，重复父版还要求更换空槽内容后所有值完全相同。后两列误差为相对 L2 最大值，门槛 0.005。

    {tab("模型|提示|运行|旧|复|新|旧误差|新误差|同选|有异",t,"lrlrrrrrrr")}

    贪心时只比较与参考路径首次选词分歧的时点及此前的数值，仍要求全程有限。同选是新旧 396 次选择中相同的次数，有异是至少一次选择不同的文档数。贪心分歧后的两条路径可能再次选到同一个词，不能将此计数当成生成质量。
    ""","request_checks request_report.py request_summary",kind="dense")


RULES={"prefix":"累计","step":"解码","separate":"分段","prompt":"仅提示","zero":"估零","whole":"全程"}


def forecast(b):
    if not (TABLES/"request_cost.csv").exists():
        return
    t=[]
    rules=["prefix","step","separate"]
    for m,n,x in view("matched"):
        p=[one("request_predictions",method=j,h=1,mode="matched",model=m,prompt=n) for j in rules]
        a=p[0]
        v=[pct(u["estimate"],2,unit=False) for u in p]+[value(x,32,2)]
        t.append((ABBR[m],n,*(v if yes(a,"include") else ["缺"]*4),fmt(100*float(a["fraction"]),1)))
    summary=[]
    for mode in MODES:
        for k in (["prompt","zero"] if mode=="matched" else [])+rules+(["whole"] if mode=="matched" else []):
            f=dict(mode=mode,method=k,h=1 if k in rules else 32 if k=="whole" else 0)
            a,g=[one("request_cost",filter_aa=i,**f) for i in range(2)]
            def err(x):
                return fmt(x["mae"],2) if x["mae"] else "—"
            def hits(m,n):
                return a[m]+"/"+a[n]
            summary.append((MODES[mode],RULES[k],a["covered"],err(a),hits("hit","losses"),
                            hits("gain","gains"),a["false"],a["unclear"],g["covered"],err(g)))
    b.add("testing","request-estimate","只多测一步，能预告后续 32 步的影响吗？",f"""
    用首轮文档和预填充后第一步的计时，推算另一批文档的全程耗时变化。累计、解码分别沿用到这一步的累计比值和单步比值。分段法分别用预填充加 32 倍单步时间，再取新旧比。前三列及实测为百分比。成本为首轮到此的累计 GPU 计时占全程比例。

    {tab("模型|提示|累计|解码|分段|实测|成本 %",t)}

    {tab("模式|预测|项数|误差|找慢|找快|误|疑|稳|稳误差",summary,"llrrrrrrrr")}

    误差是平均绝对百分点。找慢与找快只在相应确认组里计数。假报慢和未决项上报慢分列。稳列另要求预测时父版复测偏差小于 1%。全程也用首轮预测复测。计价为完整实验截点读数，不含准备与验证。
    ""","REQUEST_COST.md request_predictions request_cost",kind="dense")
