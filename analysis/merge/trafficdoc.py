"""Inference lengths in the public Microsoft Azure Code and Conversation samples."""
from itertools import product

from book import EXP, TABLES, figure, fmt, load, one, rows, tab, yes
from figures import BLUE, GREY, INK, TEAL, LINE, PALE, RUST, Canvas, pos

MODELS = {"q3":"Qwen3", "qwen":"Qwen2.5"}
SOURCES = {"code":"代码","conv":"对话"}
WEIGHTS = {"step":"所有步","first":"首步","flat":"长度等权"}
LEGEND = "全体单词元调用记为所有步。首步取每个请求的第一次解码。长度等权给每种出现过的解码长度相同权重。"
URL = "https://github.com/Azure/AzurePublicDataset/blob/77ed9f007086c68a9780a2091a1259523fef508d/AzureLLMInferenceDataset2023.md"
PAPER = "https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/"
CREDIT = f"[Azure 公开长度轨迹]({URL})，CC BY，Patel 等，[Splitwise，ISCA 2024]({PAPER})。"
CHANGE = "[LMDeploy #3510](https://github.com/InternLM/lmdeploy/pull/3510)"
MARK = {"loss":"↑","gain":"↓","bounded":"≈","invalid":"×","unstable":"~","unresolved":"?"}
KEY = "traffic_"


def public():
    table = load(EXP/"traffic_lengths.csv")
    result = []
    cut = (256,512,1024,2048,4096)
    for name,metric in product(SOURCES,WEIGHTS):
        counts = {int(t["n"]):int(t[metric]) for t in table if t["trace"]==name and int(t[metric])}
        total = sum(counts.values())
        assert total==int(one(KEY+"coverage",model="q3",trace=name,measure=metric,region="all")["mass"])
        prefix = [100*sum(v for n,v in counts.items() if n<=k)/total for k in cut]
        mean = sum(n*c for n,c in counts.items())/total
        result.append(dict(trace=name,measure=metric,counts=counts,total=total,avg=mean,cdf=prefix))
    return result


def label(t):
    return SOURCES[t["trace"]]+" · "+WEIGHTS[t["measure"]]


def ci(t):
    if t["classification"]=="invalid":
        return "—"
    return "["+fmt(t["lo"])+", "+fmt(t["hi"])+"]"


def name(model):
    return MODELS[model]


def val(t):
    if t["classification"]=="invalid":
        return "×"
    return fmt(t["pct"],signed=True)+MARK[t["classification"]]


def cell(m,k,w,arm="new"):
    return one(KEY+"impact",model=m,trace=k,measure=w,arm=arm)


def display(k,w):
    return label(dict(trace=k,measure=w))


def length_plot(data):
    c = Canvas("traffic-mass","解码步长在代码与对话样本中的相对频率",294)
    x = pos(0,100,150,739)
    colors = (RUST,BLUE,TEAL,INK)
    for i,(t,col) in enumerate(zip(("≤ 256","257 至 1,024","1,025 至 4,096","超过 4,096"),colors,strict=True)):
        left = [154,287,451,627][i]
        c.rect(left,8,15,13,col)
        c.text(left+21,20,t,14)
    for k in range(0,101,20):
        c.line(x(k),33,x(k),257,LINE,.9)
        c.mid(x(k),277,str(k)+"%",14,GREY)
    for j,t in enumerate(data):
        y = 44+j*33+int(j>=3)*14
        c.end(135,y+17,label(t),15,INK,700 if j%3==0 else 400)
        mass = t["cdf"]
        prior = 0
        for value,color in zip((*mass[::2],100),colors,strict=True):
            c.rect(x(prior),y,x(value)-x(prior),23,color)
            share = value-prior
            if share>7:
                c.mid((x(value)+x(prior))/2,y+16,fmt(share,1),13,"#ffffff",700)
            prior=value
    return c.finish()


def ready():
    return (TABLES/"traffic_impact.csv").is_file()


def impact(b):
    if not ready():
        return
    data = public()
    assert sum(t["total"] for t in data if t["measure"]=="step")==4306376
    tabrows = []
    for t in data:
        m1,m2 = [cell(m,t["trace"],t["measure"]) for m in MODELS]
        tabrows.append((label(t),fmt(t["avg"],0),val(m1),ci(m1),val(m2),ci(m2)))
    b.add("models","traffic-forward","不同长度各测一次，能代表每次解码吗？",f"""
    {CHANGE} 在短前缀和长前缀上方向不同。用 28,185 个公开请求的长度来分配权重。{LEGEND} 解码长度包含正在处理的词元。提示词未公开，这里用其他文档填充。

    {figure(length_plot(data),"颜色标出解码长度范围。条内数字为这种权重下的占比。数据经汇总，未使用原始时间戳。")}

    {tab("权重|均长|Qwen3 %|区间 %|Qwen2.5 %|区间 %",tabrows)}

    单次完整前向，批量 1，FP16，改全部层。每轮每格独立分层抽 13 组，每组 16 个长度。分子为组内配对增时之和，分母为旧版耗时之和。取两轮确认中位数的均值和两份旧版分母下区间外沿。↑ 慢，↓ 快，≈ 在 ±1% 内，? 未定，× 数值未过，~ 重复基线不稳。

    **对话样本。** Qwen2.5 按长度等权减时 12.19%，按所有步减时 3.65%。两者的组内配对差估计为 +8.43 个百分点。4,306,376 是由轨迹推算的步数。实际测的是 7,488 个单步整模样本，含首轮，未还原原服务、排队与批调度。{CREDIT}
    ""","TRAFFIC.md traffic_lengths.csv traffic_draws.csv traffic_impact",kind="dense")


def census(b):
    if not ready():
        return
    composition = []
    for v in public():
        composition.append((label(v),f'{v["total"]:,}',f'{len(v["counts"]):,}',*(fmt(x,1) for x in v["cdf"])))
    evidence = []
    for source,w in product(SOURCES,WEIGHTS):
        paired = []
        for m in MODELS:
            a = one(KEY+"coverage",model=m,trace=source,measure=w,region="all")
            per = lambda name:fmt(100*int(a[name])/int(a["mass"]),2)
            paired.extend((per("usable"),per("loss"),per("joint_plus2"),per("gain")))
        evidence.append((display(source,w),*paired))
    b.add("mechanism","traffic-lengths","从公开长度记录还原 7,919 种解码输入",f"""
    {CHANGE} 为每个头分配更多分区。先前已知它对上下文长度敏感。现在取两套外部工作负载。提示长 C，生成长 G。预填充产生第一个输出，此后每步只输入一个词元，所见总长度依次为 C+1 至 C+G−1。全量统计，无请求被排除。

    {tab("权重|总量|长度数|≤256|≤512|≤1,024|≤2,048|≤4,096",composition)}

    最后五列是累计百分比。{LEGEND} 两份数据有重合长度。对并集中的每个长度，在 Qwen3‑0.6B 和 Qwen2.5‑0.5B 首层分别测一次完整历史操作，含写入与两段注意力。使用真实权重和替代文档的一次因果前向，选择对应位置的旋转后输入与缓存。

    {tab("占比 %|3 有效|慢|严慢|快|2.5 有效|慢|严慢|快",evidence)}

    分母含所有权重。有效要求数值通过和重复旧版稳定。慢要求两轮确认和旧版双分母区间都慢逾 20%。严慢再要求增加逾 2 µs，并对两模型全部长度、确认轮次、分母和检验方向校正。快要求超过 1.10×。每次计时为图回放，31 组交错配对。**同一长度的重复出现只改变权重，不增加证据量。** {CREDIT}
    ""","TRAFFIC.md traffic_census traffic_coverage traffic_local_checks traffic_local_times",kind="dense")


def contrasts(b):
    groups = []
    for m,k in product(MODELS,SOURCES):
        x = cell(m,k,"step_minus_flat")
        y = cell(m,k,"first_minus_step")
        groups.append((name(m),SOURCES[k],val(x),ci(x),val(y),ci(y)))
    inputs = rows(KEY+"launches")
    counts = []
    for phase,m in product(("local","full"),MODELS):
        a = rows(KEY+phase+"_checks",model=m)
        g = [v for v in inputs if v["phase"]==phase and v["model"]==m]
        assert len(g)==12
        counts.append((name(m),"算子" if phase=="local" else "整模",f"{len(a):,}",
                       *(f"{sum(yes(x,k) for x in a):,}" for k in ("valid","repair","new_old_exact")),
                       sum(yes(x,"same_other") for x in g)))
    repair = []
    for m,k in product(MODELS,SOURCES):
        z = cell(m,k,"step","restore")
        t = cell(m,k,"step")
        repair.append((name(m),SOURCES[k],val(t),val(z),ci(z),
                       *(("—",)*2 if t["classification"]=="invalid" else (t["above"],t["below"])),t["total"]))
    b.add("models","traffic-differ","工作负载权重与分区数各自改变多少？",f"""
    用相同模型和同一进程中的分层样本，按组号把两种权重的结果相减。各组独立抽取。单位为百分点。↑ 差大于 1，↓ 差小于 −1，≈ 在界内，? 未定，× 数值未过，~ 旧版不稳。第一列差值为正时，等权长度会高估减时。

    {tab("模型|样本|所有步 − 等权|区间|首步 − 所有步|区间",groups,"llrrrr")}

    ### 在合并代码中把分区数从 64 调回 4

    {tab("模型|样本|合并 %|调回 %|调回区间 %|慢点|快点|总量",repair,"llrrrrrr")}

    只看所有步权重。末三列是确认样本中，新旧组内配对点估计超过 ±1% 的计数。它们没有经过逐点确认，不能据此判定具体长度。上表方向判定使用 13 组的第 3 和第 11 个顺序统计量，条件是同一进程和同一篇文档。

    {tab("模型|范围|输入|主对照有效|恢复有效|原改精确|其余启动同",counts,"llrrrrr")}

    输入数含三轮。原改精确指合并版与父版。其余启动同比较每模型每范围的 12 张图中非目标节点摘要与同进程父版。另核对目标调用、缓存写回和捕获前后结果。未用原轨迹文本。
    ""","TRAFFIC.md traffic_runs traffic_full_checks traffic_launches traffic_impact",kind="dense")


def forecast(b):
    t = []
    for m,k,w in product(MODELS,SOURCES,WEIGHTS):
        z = cell(m,k,w)
        q = [one(KEY+"weighted",run=r,arm="new",model=m,trace=k,measure=w,base="old") for r in (1,2)]
        def prediction(y):
            return (fmt(z[y+"_pct"],signed=True),fmt(z[y+"_absolute"])) if yes(z,y+"_valid") else ("×","×")
        t.append((name(m),display(k,w),fmt(sum(float(a["pct"]) for a in q)/2,1,signed=True),
                  val(z),*prediction("sample"),*prediction("hist")))
    b.add("models","traffic-estimate","只测第一层就能预估整模节省多少吗？",f"""
    首轮枚举了每个长度在第一层的配对增时。确认轮另测全部位置都用旧版的完整前向时长。将每个长度的单层增时乘实际层数（28、24），按实测抽样或完整直方图分别加权。归一化用对应确认组内旧版耗时。估计依赖目标机器、频率分布和完整旧版测量。

    {tab("模型|样本|首层|整模|抽样估|误差|全量估|误差",t,"llrrrrrr")}

    首层列为按全量权重汇总的两个确认进程耗时变化的均值。后面的整模与两组估计列按 16 个长度一组汇总，使用百分比。每组内先把微秒差相加，再除以旧版总时间。误差为各组绝对误差中位数的两轮均值，单位是百分点。× 表示相关数值检查失败。

    抽样估和整模共用长度。全量估还利用了未进入整模测试的位置，因此差距包含抽样波动。单层输入来自整段文档，单词元推理的输出与缓存来源另作核对。没有把这些差距全部归因于调用次数。
    ""","TRAFFIC.md traffic_weighted traffic_panels traffic_runs traffic_impact",kind="dense")


def full(b):
    if ready():
        census(b)
        impact(b)
        contrasts(b)
        agreement(b)
        forecast(b)


def agreement(b):
    head, cross, failed = [], [], []
    for m in MODELS:
        full = rows(KEY+"full_checks",model=m)
        changed = [t for t in full if not yes(t,"new_old_top")]
        assert all(yes(t,"restore_old_exact") and yes(t,"aa_old_exact") for t in full)
        assert all(float(t["new_old_rel"])<=.005 for t in full)
        head.append((name(m), len(full), len({(t["run"],t["n"]) for t in full}),
                     sum(yes(t,"new_old_exact") for t in full),fmt(max(float(t["new_old_rel"]) for t in full),6),
                     len(changed),len({(t["run"],t["n"]) for t in changed})))
        top = [sum(yes(t,"old_stock_top")==o and yes(t,"new_stock_top")==n for t in changed)
               for o,n in ((True,False),(False,True),(False,False))]
        cross.append((name(m),len(changed),*top,sum(not yes(t,"new_old_top") and yes(t,"valid") for t in full)))
        for z in full:
            if not yes(z,"valid"):
                failed.append((name(m),label(z),z["n"],*(fmt(z[a+"_rel"],6) for a in (
                    "old_stock","new_stock","new_old")),"同" if yes(z,"new_old_top") else "异"))
    b.add("models","traffic-agreement","小幅数值差异会改变选中的词元吗？",f"""
    {CHANGE}。从同一文档的相同位置出发，每次仅解码一步。对整份词表的分数向量计算相对 L2 误差，同时比较 argmax。每个模型报告三轮，保留抽样重复。位置按文档和长度去重，同一文档的相邻位置共享大段前缀。

    {tab("模型|样本|位置|完全相等|最大误差|首选改变|涉及位置",head,"lrrrrrr")}

    **21 次首选变化均通过了数值检查。** 新旧两版之间的误差都不超过 0.005。把分区数从 64 调回 4，全部 7,488 次与旧版逐项相等。重复旧版也完全相等。下表只看首选发生变化的样本，用原模型 SDPA 路径的首选作为第三份参照。

    {tab("模型|首选改变|仅旧版同参照|仅新版同参照|均不同|数值通过",cross,"lrrrrr")}

    ### 两次越过误差界限，首选都没变

    {tab("模型|样本|长度|旧对参照|新对参照|新对旧|首选",failed,"llrrrrl")}

    长度 80 时，新旧两版及恢复版完全相同，与参照的差异已存在。长度 412 时只有新版越界。按事前规则，两条记录各自所在的整格和依赖它的权重对比均不作方向判断。保留原始比较，未调宽阈值。

    参照也使用有限精度。首选一致不证明答案正确，首选改变也无法直接判定质量损失。这里没有让后续词元依赖这一步的选择。
    ""","TRAFFIC.md traffic_full_checks traffic_impact",kind="dense")
