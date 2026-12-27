"""From a one-unit reversal to two host dispatch interventions and two consumer graphs."""
from collections import Counter
from book import TABLES, EXP, load, rows, one, fmt, pct, tab, figure
from dispatch_figure import TOP, RMS, chart, FIG

SYMBOL={"gain":"↓","loss":"↑","inside":"≈","open":"?","unstable":"*","invalid":"—"}
RULE="↑ 为确认变慢，↓ 为确认变快，≈ 为区间落在界内，? 为未定，* 为对照不稳，— 为不可比。"


def url(p):
    return f"[#{p}](https://github.com/PaddlePaddle/Paddle/pull/{p})"


def endpoint(q,k):
    return (fmt(q[k],3) if q[k]!="" else "")+SYMBOL[q[k+"_label"]]


def tally(p,topic="predict",phase="cold"):
    return one("unit_dispatch_summary",pr=p,topic=topic,phase=phase)


def control(b):
    if not (TABLES/"unit_dispatch_summary.csv").is_file():
        return
    chart()
    seen=[tally(p,"seen") for p in (TOP,RMS)]
    n=sum(int(q["reversal"]) for q in seen)
    n2=sum(int(q["joint_reversal2"]) for q in seen)
    orig=sum(int(q["total"]) for q in seen)
    sections=load(EXP/"results/unit_dispatch_sections.csv")
    size=sum(int(q["size"]) for q in sections)
    assert orig==8 and all(q["historical"]==q["control"] for q in sections)
    b.add("mechanism","unit-control","把参数改回原值，只换执行分支",f"""
    公开样例中，整数参数增减一后出现反转的 8 对输入全部来自 Paddle 的两项改动。换用新随机输入重测，**{n} 对再现反转**。再要求通过同时校正且绝对增时大于 2 µs，保留 {n2} 对。

    {figure(FIG,"选原例中行数和宽度最大的两组反转。圆点是原合并版，方块是干预。分母为各行对应的父版，横线概括两次确认与两份旧版对照。橙色表示确认增时逾 20%，绿色表示确认加速逾 1.10 倍。")}

    **固定输入做干预。** 在 TopK {url(TOP)} 内，只改变每个线程保留的候选数。在 RMSNorm {url(RMS)} 内，逐步禁止一次处理 8 个或 4 个数的分支。禁用两种后，先计算行统计量，再做归一化。这些对照使用同一输入、输出地址和 CUDA 流。

    主机分派代码不同，两个合并版与对应干预版的 SM80 设备指令段共 {len(sections)} 段、{size:,} 字节，逐段相同。另把 RMSNorm 的权重地址偏移 2 字节，使用未经干预的合并版。此时权重值不变，地址改变。
    ""","UNIT_DISPATCH.md unit_dispatch_effects unit_dispatch_summary results/unit_dispatch_sections.csv",kind="dense")


def generalize(b):
    if not (TABLES/"unit_dispatch_summary.csv").is_file():
        return
    def series(p):
        return sorted(rows("unit_dispatch_pairs",pr=p,topic="predict",phase="cold"),
                      key=lambda t:(int(t["m"]),int(t["n"])))
    def record(v,names):
        return (v["m"],f'{int(v["n"]):,}',*(endpoint(v,k) for k in names),
                "是" if v["complete"]=="1" else "否")
    top,rms=tally(TOP),tally(RMS)
    assert len(series(TOP))==8 and len(series(RMS))==4
    b.add("mechanism","unit-predict","知道分派规则，能否预判未测宽度的反转？",f"""
    在读过前一轮结果与源代码后，先固定预测和对照，再测此前两份输入清单都未用过的列数。每格给出测试版本耗时除以同一输入的父版耗时。{RULE}

    ### TopK　预测 k 从 10 改为 9 时，线程容量从 2 降为 1

    {tab("行数|列数|原 k=10|改 k=9|10 强制 1|9 强制 2|完整",[record(v,("origin","edited","forced","restore")) for v in series(TOP)])}

    确认反转 {top["reversal"]}/8 对。完整匹配还要求在 k 为 10 时强制容量 1 能引发回归，在 k 为 9 时强制容量 2 能恢复加速。每行四次比较使用同一排列，输出按相应的 k 分别检查。

    ### RMSNorm　预测列数增加一后退出向量分支

    {tab("行数|列数 n|原 n|改 n+1|原 n 禁用|原 n 偏移|完整",[record(v,("origin","edited","forced","moved")) for v in series(RMS)])}

    确认反转 {rms["reversal"]}/4 对。完整匹配还要求在原列数上禁用两个向量分支和权重偏移 2 字节都能引发回归，两者耗时接近。列数不同的两组，随机种子相同，数组不同。

    两表还要求改造版在默认分派下与原合并版耗时接近，两端都要通过。接近要求配对比值区间在 1/1.10 至 1.10 内。仅这两项改动接受机制预测，不能视作 12 个独立 PR。
    ""","UNIT_DISPATCH.md unit_dispatch_grid.csv unit_dispatch_pairs unit_dispatch_effects",kind="dense")


def contrast(b):
    if not (TABLES/"unit_dispatch_summary.csv").is_file():
        return
    def stats(p,topic):
        u,v=(tally(p,topic,k) for k in ("cold","repeat"))
        def part(z):
            assert z["total"]==u["total"]
            return (z["reversal"],z["complete"],z["joint_complete"])
        desc={"seen":"原反转","predict":"新预测","other_side":"另一侧","contrast":"对照"}[topic]
        return (("TopK" if p==TOP else "RMSNorm")+" "+desc,u["total"],*part(u),*part(v))
    detail=[stats(p,t) for p in (TOP,RMS) for t in ("seen","predict","other_side","contrast")
            if p==RMS or t!="other_side"]
    def breakdown(t):
        extra=("regained",) if t["pr"]==TOP else ("shifted","alias")
        return (t["total"],t["valid"],t["stable"],t["copied"],t["induced"],*(t[x] for x in extra),t["complete"])
    t,r=(tally(p) for p in (TOP,RMS))
    b.add("mechanism","unit-contrast","预测在哪些条件下成立？",f"""
    第一组计时在每次调用前写 256 MiB，第二组在计时前立即多做一次相同回放。表内为配对数。完整匹配同时要求反转、默认分派对照和两种干预通过。两列“校正”进一步要求完整匹配的所有判据均通过同时界限。

    {tab("分组|对数|写后反转|完整|校正|重复反转|完整|校正",detail)}

    TopK 对照用较短的 30,000 列。RMSNorm 另一侧为新预测列数减一，对照则改变行数或使用较窄的矩阵，每组保留列数加一和减一两种。不同输入能经过同一分支，收益幅度仍可能不同。

    ### 新预测逐条核对　每次调用前写 256 MiB

    {tab("TopK|对数|有效|稳定|默认相近|引发回归|恢复加速|完整",[("k 变化",*breakdown(t))])}

    {tab("RMSNorm|对数|有效|稳定|默认相近|引发回归|偏移变慢|偏移相近|完整",[("列数变化",*breakdown(r))])}

    分项各自计数。稳定要求两端的重复旧版对照通过。引发回归以原输入确认加速为前提。偏移相近指偏移后与强制禁用两种向量分支时的比值区间在接近范围内。

    每项使用 31 个随机交错块，两个确认进程单独判断。常规界限覆盖各次比较的第 11 至 21 顺位。同时界限改用第 3 至 29 顺位，在块独立假设下，按 128 个输入、两种计时、最多 9 个比较等共 36,864 个单尾检验分配 0.05。未测硬件计数器。
    ""","UNIT_DISPATCH.md unit_dispatch_checks unit_dispatch_runs unit_dispatch_summary",kind="dense")


SMALL={"tiny":"TinyLlama","smol17":"SmolLM2"}
CONTRASTS={"all":"原生全换","first":"原生首处","shift_all":"错位全换","shift_first":"错位首处",
           "four":"禁用向量 8","split":"禁用两种","parent_layout":"父版错位"}


def rates(t):
    return (pct(t["ratio"],digits=2,unit=False) if t["ratio"]!="" else "")+SYMBOL[t["label"]]


def consumer(b):
    if not (TABLES/"rms_model_totals.csv").is_file():
        return
    v={(t["model"],int(t["index"]),t["phase"],t["contrast"]):t for t in rows("rms_model_cells")}
    total=one("rms_model_totals",phase="model",model="all",contrast="all")
    n8,n4,n2=(int(total["calls_"+k]) for k in ("v8","v4","split"))
    assert n8+n4+n2==8*(45+49)
    def record(key,i):
        def wrap(k,p="model"):
            return rates(v[key,i,p,k])
        t=v[key,i,"model","all"]
        stage=("预填 "+t["prompt"] if t["context"]=="prefill" else "解码")
        return (SMALL[key] if i==0 else "",stage,t["batch"],t["native"],wrap("all","one"),
                wrap("all","sequence"),wrap("first"),wrap("all"))
    b.add("models","rms-native","原生模型会用到 RMSNorm 的慢分支吗？",f"""
    在 17 项公开样例放行的改动中，扰动清单另检出 Paddle {url(RMS)}。它未在原先每项 16 个输入的清单中回归。因此单独报告此项，不改变最初入选的八项。五个候选模型中，只有两种模型的归一化结构和 epsilon 1e−5 都符合历史接口。

    **先核对实际执行路径。** TinyLlama 1.1B 每次前向有 45 处，SmolLM2 1.7B 有 49 处，宽度均为 2,048。对齐权重全部替换后，按每项设置取一次整图，{n8} 处走向量 8，{n4} 处走向量 4，{n2} 处走两步计算。

    {tab("模型|阶段|批量|路径|单个算子|算子序列|整模首处|整模全换",[record(k,i) for k in SMALL for i in range(8)])}

    数字为耗时变化百分比。前两列计时只回放首个或全部算子，使用保存的父版中间结果。后两列测至末位 logits 的完整前向，解码已有 511 个词元，未计入缓存构造。

    整模全换有 {total["valid"]} 个可比，{total["gain"]} 个快逾 1%，{total["loss"]} 个慢逾 1%。单测沿用加速 1.10 倍和增时 20% 两道门槛。{RULE}
    ""","RMS_MODELS.md rms_model_cells rms_model_totals",kind="dense")


def layout(b):
    if not (TABLES/"rms_model_totals.csv").is_file():
        return
    totals=rows("rms_model_totals",model="all")
    def summary(p,k):
        t,=[q for q in totals if q["phase"]==p and q["contrast"]==k]
        for tag in ("","joint_"):
            assert sum(int(t[tag+v]) for v in SYMBOL)==16
        return t
    def comparison(k):
        t=summary("model",k)
        return (CONTRASTS[k],*(t[z] for z in ("valid","loss","gain","inside","open","unstable","invalid","joint_loss")))
    def exposure(k):
        t=summary("model",k)
        values=rows("rms_model_cells",phase="model",contrast=k)
        edge=max(float(v["worst"]) for v in values)
        return (CONTRASTS[k],*(t[z] for z in ("exact","strict","top1","logit_ok","stock")),
                fmt(edge,6),*(summary(p,k)["loss"] for p in ("one","sequence")))
    layout=summary("model","shift_all")
    assert int(layout["calls_split"])==8*(45+49)
    b.add("models","rms-layout","只把归一化权重挪开两个字节",f"""
    使用值和形状完全相同的连续权重，起始地址偏移一个 BF16 元素。两版使用同一偏移。原合并版此时全部走两步计算。在原生权重上，另测禁用向量分支的版本。**这些干预用于区分执行路径与几何形状，不能计作原生模型回归。**

    {tab("整模比较|可比|慢|快|界内|未定|不稳|排除|校正慢",[comparison(k) for k in CONTRASTS])}

    各行分母均为 16。首处只替换第一个调用，其余继续用匹配的父版。父版错位一行比较父版在偏移前后的耗时。校正慢用第 4 与第 28 顺位覆盖两次独立确认和两份父版对照。每次回放前写 256 MiB，准备和捕获不计入。

    ### 输出比较决定整模计时能否采用

    {tab("对照|精确|逐元|首选|通过|原库|最大误差|单慢|序慢",[exposure(k) for k in ("all","shift_all","four","split","parent_layout")])}

    精确、逐元误差不超过 1e−4 × (1 + 参考绝对值)、首选词元一致均以父版为准。通过要求每条请求的相对 L2 误差至多 0.005 且首选一致，预检和三轮测量都须满足。最大误差是相对 L2 的最大值。原库列将对照换成未替换的 Transformers 实现。

    单慢和序慢统计通过局部数值检查后，首个算子和算子序列确认慢逾 20% 的设置数。只检查单步输出，无法判断生成质量或部署频率。
    ""","RMS_MODELS.md rms_model_logits rms_model_runs rms_model_totals",kind="dense")
