"""Results on FlashInfer renormalization. Keep replay, new inputs and full-model costs separate."""
from book import rows, one, yes, link, fmt, pct, tab

DISTS = (("uniform","均匀归一化"),("normal","正态经 softmax"))
OLD = "https://github.com/flashinfer-ai/flashinfer/blob/4781b428d7fb2b50fed56cc9e0adfd6c99ded7b5/"
NEW = "https://github.com/flashinfer-ai/flashinfer/blob/b418bc3fa381e9351a4f48d33a8618240b071c6f/"
SUMMARY = "air_mechanism_summary"


def span(rs, field, digits=2):
    data = [float(r[field]) for r in rs]
    return fmt(min(data), digits)+" – "+fmt(max(data), digits)


def replay(b):
    panels=[]
    for d,dist in DISTS:
        for timing,label in (("pr_timer","事件"),("graph","图重放")):
            sub=rows("air_mechanism_gates",subset="table",distribution=d,phase=timing)
            assert len(sub)==3 and all(yes(s,"pass_gate") and s["n"]=="8" for s in sub)
            q=one(SUMMARY,study="bridge",b=99,v=32000,p="0.5",distribution=d,
                  baseline="old",arm="new",phase=timing)
            assert yes(q,"valid")
            panels.append((dist,label,span(sub,"gain"),*(fmt(q[f"ratio{i}"],3) for i in range(3)),
                           fmt(q["lower"],3) if q["lower"] else "—"))
    initial=one("prs",pr=2752)
    b.add("mechanism","air-replay","Top‑P 的同一组尺寸，换一批概率会怎样？",f"""
    {link("FI",2752,"FlashInfer #2752")} 改动采样前的概率重归一化。给定阈值 p，按概率从高到低保留达到指定累计质量所需的项，再归一化。A 的提取版在批量 99、词表 32,000、p = 0.5 时，两轮确认比旧版慢 {pct(initial['ratio1'])} 和 {pct(initial['ratio2'])}。这个额外输入与 PR 表中的八个设置有什么不同？

    ### 先换回提交中的分派器

    在 Git 第一父提交和合并提交中分别编译分派器，通过 TVM FFI 调用。对八组公开参数和另外四组参数，各用两种方式生成 FP32 概率。第一种把独立均匀随机数逐行除以行和，沿用发布任务的生成方式。第二种对正态随机数取 softmax，沿用 PR 的做法。相同输入分别用 PR 的事件计时函数和成对图重放测量。

    {tab("概率来源|计时|公开八组加速比|筛查 R|确认 1|确认 2|下界",panels,"llrrrrr")}

    加速比列为三轮的八组几何均值范围。其余数列仅看上面的批量 99。R 为新旧耗时比，越大越慢。下界为两轮确认的成对区间下端中的较小值。事件计时预热 100 ms，测量 1,000 ms，按实现分开取中位数，没有配对区间。

    ### 公开表全部变快，表外结论仍取决于数据

    八组公开参数在两种输入、两种计时下都通过门槛。表外批量 99 在第一轮均未超过 1.20。随后两轮，均匀归一化的事件计时和图重放均超过 1.20，后者两轮下界都越线。对正态经 softmax 的概率，四个确认值均低于 1。

    这里能排除“只有提取版出现损失”这一解释，但不能区分具体的分布统计量。两种生成方式同时改变概率集中度、截断位置和保留项数。另有一个差异会影响对结果的解读，回放中的一个概率项在前后版本间跨过了零。
    ""","AIR.md air.py air_mechanism_gates air_mechanism_runs air_support prs",kind="dense")


def matrix(b):
    data=rows(SUMMARY,study="factorial",baseline="old",arm="new")
    assert len(data)==144
    panels=[]
    for p in ("0.5","0.8","1.0"):
        for d,dist in DISTS:
            rs=[r for r in data if r['p']==p and r['distribution']==d]
            valid=[r for r in rs if yes(r,"valid")]
            assert len(rs)==24
            panels.append((p,dist,len(valid),sum(yes(r,"gain") for r in valid),
                           sum(yes(r,"harmed") for r in valid),span(valid,"ratio")))
    loss=[r for r in data if yes(r,"valid") and yes(r,"harmed") and r["p"]!="1.0"]
    assert sorted(int(r["b"]) for r in loss)==[96,99,108]
    assert all(r["distribution"]=="uniform" and r["v"]=="32000" and r["p"]=="0.5" for r in loss)
    b.add("mechanism","air-grid","阈值为 1 时，旧版走的是一条捷径",f"""
    另换随机种子，用八个批量 1、16、64、96、99、108、109、128，三个词表大小 32,000、128,256、152,064 和两种生成方式。在同一进程内，对每份概率张量只改变阈值 p。三个进程合计测量 144 个设置，每个设置三份输入。原假设来自上页，这一组检验其适用范围。

    {tab("阈值 p|概率来源|通过 / 24|确认加速|确认回归|R 范围",panels,"rlrrrr")}

    先要求三个进程的旧版和新版都通过数值检查，再要求两次确认的区间上界均低于 1 / 1.10 或下界均高于 1.20。R 范围取各设置的三轮中位数。未过数值检查的五个设置都是词表 32,000、p = 0.5、正态经 softmax。它们没有计入加速或回归数。

    ### 分开看两类调用

    **显式传 p = 1。** [第一父提交]({OLD}include/flashinfer/sampling.cuh#L1657-L1668)可以直接归一化。[合并提交]({NEW}csrc/renorm.cu#L43-L56)在本实验的词表大小上选择 AIR 路径。48 个设置全部变慢。若上层系统在 p = 1 时直接跳过此算子，就不会支付这里测到的开销。还须检查两版保留了哪些概率项。

    **确实要截断概率。** 剩余 96 个设置中，91 个通过数值检查，62 个确认加速。只有 3 个确认回归，均来自均匀归一化、词表 32,000、p = 0.5，批量分别为 96、99、108。它们是同一个 PR 的邻近输入，不能单独计为三项独立发现。

    因此，直接写“51 个设置发生回归”会混合两种不同的部署问题。讨论常规截断的风险时，应单独报告 3 / 91，并保留另外 5 个数值失败。
    ""","AIR.md air_mechanism_summary air_mechanism_checks air_build.py",kind="dense")


def intervention(b):
    def get(d,arm,base="old"):
        return one(SUMMARY,study="factorial",b=99,v=32000,p="0.5",distribution=d,baseline=base,arm=arm)
    controls=[]
    for a,label in (("new","原版分派"),("force0","插桩不干预"),*((f"force{i}",f"强制 {i} 块") for i in [1,2,4,8,16])):
        cells=[label]
        for d,_ in DISTS:
            q=get(d,a)
            assert yes(q,"valid") and q["blocks_row"]=="4"
            cells.extend((fmt(q["ratio"],3),fmt(q["lower"],3)+" – "+fmt(q["upper"],3)))
        controls.append(cells)
    u,n=(get(d,"new") for d,_ in DISTS)
    b.add("mechanism","air-blocks","只改每行块数，能否消除损失？",f"""
    固定批量 99、词表 32,000、p = 0.5，使用新一批输入。均匀归一化时，旧版与合并版中位耗时分别为 {fmt(u["old_us"])} 和 {fmt(u["new_us"])} μs，变化 {pct(u["ratio"])}。正态经 softmax 时，两者分别为 {fmt(n["old_us"])} 和 {fmt(n["new_us"])} μs，变化 {pct(n["ratio"])}。两个方向的幅度并不对称。

    ### 保留设备代码，只改主机的网格计算

    [合并版的分派器]({NEW}include/flashinfer/air_top_p.cuh#L461-L487)在两组概率上都计算出每行 4 个块。先保持分派，再把每行块数固定到五个值。每一行都以同时测量的旧版为分母。

    {tab("新实现|均匀 R|两轮区间外沿|正态 R|两轮区间外沿",controls)}

    R 取三进程中位数。区间外沿是两轮确认中最小的下界与最大的上界，不能解释成合并置信区间。插桩不干预指启用相同的控制代码，允许原算法自行选择。表中每个实现均通过该设置的浮点容差检查。

    ### 哪个解释仍然成立

    改成每行 1 块会让两组都变慢，包括合并版原本略快的正态输入。对均匀输入，五种取值的 R 始终高于 1，最小值也约为 1.27。单独调节这个参数未能恢复旧版性能。数据分布对比在两种实现和既定形状下成立，其余算法差异仍未拆开。

    **越过阈值的证据较窄。** 即便强制使用原先计算出的 4 块，均匀输入的下界也从 1.204 移到 1.199。这里有稳定的损失方向，按 20% 分界的判定对计时波动敏感。报告原始效应及区间有助于维护者自行权衡。
    ""","AIR.md air_build.py air_mechanism_summary air_mechanism_runs",kind="dense")


def sensitivity(b):
    checks=[]
    for rule,name in (("valid","浮点容差"),("argmax","最大项位置相同"),("support","正概率集合相同"),
                      ("reference_support","两版集合均同参考"),("exact","所有数值相等")):
        counts=[]
        for g in ("bridge","p_lt1","p1"):
            r=one("air_support_counts",subset=g,criterion=rule)
            counts.append(r["loss"]+" / "+r["admitted"] if int(r["admitted"]) else "无可比项")
        checks.append((name,*counts))
    b.add("mechanism","air-support","相近的概率，是否保留了同一批词？",f"""
    对这项 PR 的结果补做数值敏感性检查。相同的最大项和很小的误差，都不能保证每个概率大于零的词仍有正概率。对依赖严格候选集的下游程序，这一差异本身就值得检查。

    {tab("在原条件上另加一项|回放 24|新网格 p < 1|新网格 p = 1",checks)}

    每格为确认回归数 / 满足相应条件的设置数。各行都从第一行重新出发，检查所有行、所有三轮的输出。基准条件要求数值有限、非负、行和偏差不超过 10⁻⁴，且按绝对与相对容差各 10⁻⁴ 比较新旧两版以及各自与参考的差异。

    ### 批量 99 的两次实验为什么不同

    第一组回放的均匀输入中，三轮合计 297 行只有 **一个概率项** 的正零状态不同。最大逐行半 L1 距离为 8.86 × 10⁻⁵。它通过原有容差，未通过集合一致性检查。因此，即使确认了这个输入上的额外耗时，也需要限定数值等价的含义。

    新网格用了另一组种子。在 p < 1 的 3 个回归设置上，前后版本的正概率集合全部相同，逐行半 L1 距离最大 1.79 × 10⁻⁷。若还要求两个版本都和 FP32 排序参考保留相同的词，只有 **批量 96** 的回归仍符合要求。排序参考保留所有与截断点相等的值。

    ### p = 1 的结论要另列

    48 个设置的 11,178 行中，前后版本最大项位置都不变，最大半 L1 距离仅 5.11 × 10⁻⁶。不过，每个设置都存在至少一个正概率集合不同的输入。总计 78,230 个元素的正零状态不同，这是元素计数，不能解释成这么多次采样改变。此处只测量概率，未对随机抽样结果做等价声明。
    ""","AIR_SUPPORT.md air_support_counts air_support air.py",kind="dense")


def mechanism(b):
    replay(b)
    matrix(b)
    intervention(b)
    sensitivity(b)


def model(b):
    def get(m,k,p,phase="full"):
        return one("air_model_summary",model=m,batch=k,p=p,arm="new",phase=phase)

    def intervals(x):
        return pct(x["lower"])+" 至 "+pct(x["upper"])

    def take(m,k,p):
        return [get(m,k,p,phase) for phase in ("op","post","full")]

    names={"tiny":"TinyLlama","qwen":"Qwen"}
    contrasts=[]
    for m,k,p in (("qwen",16,0.8),("tiny",16,0.8),("tiny",99,0.5)):
        for s,r in zip(("算子","后处理","整步"),take(m,k,p)):
            assert all(yes(r,t) for t in ("stable_aa","valid_screen","valid"))
            contrasts.append((names[m]+" "+str(k),s,fmt(r["old_us"],1),fmt(r["delta"],1,signed=True),
                              pct(r["ratio"]),intervals(r)))
    b.add("models","air-step","单次调用也可能省下整步的 2%",f"""
    在 Qwen2.5‑0.5B‑Instruct 和 TinyLlama‑1.1B‑Chat 中，选取 GovReport 的 129 个 token 窗口。缓存前 128 个位置，计算最后一个位置的 logits，取 FP32 softmax，再执行 {link('FI',2752)} 的重归一化。沿同一条请求分别测量单独算子、包含 softmax 的后处理和包含模型前向的整步。预填充和随机抽样都在计时之外。

    ### 相同的一次调用，分母相差几十倍

    {tab("模型与批量|范围|旧版 μs|差值 μs|相对耗时|确认区间外沿",contrasts,"llrrrr")}

    前两组都用 p = 0.8，第三组用 p = 0.5。百分比与差值在每个配对块内分别计算。算子前触及 256 MiB 数据，后处理和整步均按原有顺序运行。三个范围分别捕获，不能将三个差值相加。区间仅刻画固定模型下六条批请求的变异。

    **收益为何可见？** Qwen 的旧算子约占整步耗时的 5.5%。缩短约四成后，整步减少 143 μs。TinyLlama 在同一批量上，算子原本只占约 1.3%，算子缩短约 16% 后，整步仅省约 19 μs。

    **损失也会稀释。** TinyLlama 批量 99 的旧算子约占 0.53%。确认的局部损失约 38 μs，整步增加约 40 μs。虽然绝对代价基本传递下来，整步的两个确认区间均落在 ±1% 内。换用另一份旧版捕获作分母，这三组的判定均不变。
    ""","AIR.md air_model.py air_model_summary air_model_projection FOLDS.md",kind="dense")
    comp=[]
    for m in ("qwen","tiny"):
        for k in (1,16,99,128):
            a,s,t=(get(m,k,p) for p in (.5,.8,1.))
            def mark(x):
                return pct(x["ratio"])+("†" if not yes(x,"stable_aa") else "‡" if not yes(x,"valid_screen") else "")
            comp.append((names[m],k,pct(get(m,k,.5,"op")["ratio"]),mark(a),pct(get(m,k,.8,"op")["ratio"]),mark(s),mark(t)))
    info=rows("air_model_checks",arm="new",phase="full")
    assert len(info)==24 and sum(int(x["predictions"]) for x in info)==26352
    assert all(x["same_top1"]==x["predictions"] and x["same_logits"]=="18" for x in info)
    assert sum(int(x["pair_support"]) for x in info if x["p"]=="1.0")==22733154
    assert sum(int(x["pair_support"]) for x in info if x["p"]!="1.0")==1
    b.add("models","air-corpus","同一个采样算子，哪些批量值得关心？",f"""
    把两个模型都测到批量 128。下面给出所有 24 个设置中两轮确认的平均相对耗时变化。正值为变慢。“算子”与“整步”列的数字分别是耗时变化百分比。p = 1 单独列出显式调用的整步结果。

    {tab("模型|批量|0.5 算子|0.5 整步|0.8 算子|0.8 整步|1 整步",comp)}

    † 旧版两次捕获未通过整步稳定性检查。‡ 筛查时出现数值失败，保留确认轮读数。表中点估计不单独用于判定。新的概率张量在三个测量范围中使用一致的推理输入。

    ### 只看确实做截断的 16 个设置

    更换两份旧版分母都确认整步超过 1% 的只有 Qwen 批量 16、p = 0.8 的收益。9 个设置的区间都落在 ±1% 内，其中包括筛查出现数值失败的 1 个。5 个设置的区间跨过边界，另有 1 个旧版不稳定。即使 Qwen 大批量的点估计略超过 1%，也不足以确认相应损失超过 1%。

    ### 数值检查会改变合并建议

    对每个阈值，三个进程的整步合计比较 8,784 行概率。所有行的最大项位置均相同。p < 1 时有一个概率项的正零状态改变，来自 Qwen 批量 99、p = 0.8 的筛查请求，最大绝对差约 0.00522。两轮确认中没有重现这次失败，不能据此忽略它。

    p = 1 时有 7 个设置确认变慢，1 个旧版不稳定。虽然最大逐行半 L1 距离小于 10⁻⁶，正零状态变化共涉及 22,733,154 项。要求严格保留正概率集合的场景，应先解决这项差异。GovReport 同一进程内的批次可能共享文档，结论仅适用于这些请求。
    ""","air_model_summary air_model_checks AIR.md FOLDS.md",kind="dense")
