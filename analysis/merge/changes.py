"""Fixed denominator, ancestry and independent replications for RQ1."""
from collections import Counter
from book import IBM, figure, fmt, link, load, one, rows, tab, yes, EXP
from figures import AFFECTED, NAMES, affected, exposure, strips, threshold

DESIGN = ("pilot","short","new","released")
LABELS = ("试点中保留的改动","此前的短清单","本轮首次测量","A 组合计")
P = {
    "1112":("GroupNorm","通道长度 512 → 8192，另改批量与通道数"),
    "16828":("分页注意力","混合批次 → 纯解码，BF16，页长 32"),
    "6818":("MoE 路由","8192 → 8 个 token，72 → 3 个专家"),
    "2752":("Top‑P","批量 128 → 99，p 从 0.8 到 0.5"),
    "13321":("INT4 MoE","模型投影 → 单行，输入输出宽度 128"),
    "20331":("INT8","宽度 4096 → 1024，FP16 → FP32"),
    "952":("argmax","末轴 → 首轴，4097 行，FP32"),
    "12859":("any","末轴 → 首轴，4097 行，FP16")
}


def path(r):
    return f'[{NAMES[r["pr"]]} #{r["pr"]}]({r["url"]})'


def span(s):
    return sum(int(p["n"]) for p in rows("prs",study="cohort") if s=="released" or p["series"]==s)


def frame(b):
    pilot = rows("original_prs", status="measured")
    matched = rows("original_matched",dev=0)
    assert len(matched)==85 and len(pilot)==17
    assert all(p["before_harm"]==p["fixed_harm"] for p in matched)
    assert all(p["fixed_admit"]==p["historical_admit"] for p in pilot)
    selections=[one("counts",subset=k) for k in DESIGN]
    info = [(label,r["complete"],span(k),r["admitted"],r["harms"],r["n_harm_held"]+" / "+r["n_held"])
            for k,label,r in zip(DESIGN,LABELS,selections)]
    b.add("changes","changes","从原有 32 个 PR 到 60 个推理改动",f"""
    主样本 A 来自 [IBM SWE‑KERNEL‑BENCH v0.1.1]({IBM})。复核全部 160 个任务后，每个 PR 至多保留一对新旧实现，测完其公开输入清单。**新增 35 个改动独立于原试点的 PR 清单**，另报已见过的输入，避免把案例复现算成新的发现。

    {tab("组成|PR|输入|放行|回归 PR|回归／额外输入",info)}

    ### 原来的 32 个 PR 去了哪里

    原试点尝试 34 个，完成 32 个。两个未完成的任务仍记录，原因是编译失败和内存不足。32 个中，9 个包含训练或梯度用例，6 个缺少合适的历史比较对象。这 15 个不进入当前的推理研究。余下 17 个在原有六组输入上全部复测。

    逐项重算原始计时后，两个实验的放行决定 **17/17** 相同，额外输入判定 **85/85** 相同，均确认 GroupNorm 一项、分页注意力两项。保持开发输入，再把 102 项扩到 204 项，分页注意力新增两项回归。原试点没有锁频，采用 21 对计时，历史门槛和本次的计时不混算。

    ### 全部 160 个任务的去向

    排除架构不合 41 个、缺少历史路径或仅有替代实现 23 个、同一 PR 的其他变体 12 个、超出推理范围 12 个、主机路径及其代理 5 个、接口不合 5 个、此前未完成 2 个。保留 60 个。任务库已依据其他设备的性能做过筛选，7 个上游项目中 vLLM 占 27 个，SGLang 占 15 个。

    > **可回答的问题**　在这一组可重放的优化中，开发输入上的成功能否迁移。对所有开源 GPU 优化的总体回归率，当前样本无法给出估计。
    ""","frame.csv BRIDGE.md original_prs original_matched counts concentration")

    all_pass = [p for p in rows("prs",study="cohort") if yes(p,"primary")]
    keep = {p["id"] for p in all_pass}
    held = [x for x in rows("pairs",study="cohort",dev=0) if x["id"] in keep]
    every = sum(int(p["n_gain_all"])-int(p["dev_strict"])==int(p["n_held"]) for p in all_pass)
    assert (len(held),sum(yes(x,"certified_gain") for x in held),every)==(477,341,26)
    families = {"norm":"归一化", "attention":"注意力", "reduction":"归约","quantization":"量化",
                "indexing":"索引","fused/other":"融合及其他"}
    traits=[]
    for k,t in families.items():
        z=one("concentration",subset="released",by="family",cluster=k)
        family=[x for x in held if x["family"]==k]
        traits.append((t,z["complete"],z["admitted"], z["harms"],len(family),
                       sum(yes(x,"certified_gain") for x in family),sum(yes(x,"harmed") for x in family)))
    b.add("changes","transfer","50 个放行的改动，26 个始终保持加速",f"""
    对 50 个改动的 477 个额外输入，**341 个**在两轮中都能确认至少 1.10× 加速，**11 个**确认耗时超过旧版的 1.20 倍。剩余 125 个未达到上述任一标准，可能有小幅变化，也可能区间跨过门槛。

    {tab("算子家族|PR|放行|回归 PR|额外输入|加速输入|回归输入",traits)}

    **按 PR 看。** 26 个在所有额外输入上保持加速。18 个至少有一个输入无法确认同等加速，但未确认回归。余下 6 个至少有一个额外输入确认回归。每个 PR 公开的输入数为 2–40 个，测试机会不等。不能把 11/477 当成用户请求遭遇回归的概率。

    ### 开发输入如何确定

    新测 35 个中，15 个能与公开性能表的尺寸对应，7 个取自基准网格，5 个依据模型配置，8 个使用研究者设定的代理。优先从可匹配项中按工作量代理选最大者，平局按公开次序。此前 25 个保留原选择。每项保留完整参数、排序和匹配来源。

    A 中的旧端包括历史内核和已有的算子组合。对 SGLang #20976 和 vLLM #42527 保留旧路径的动态编译，其余按规定的旧接口测量。任务提取可能重建过实现，后文用 Git 修订和实际入口检查差异。

    **换项目检查。** 从新增样本中依次去掉一个仓库，仍有 2–4 个确认回归。去掉 vLLM 后为 2/19。新增的四例集中在量化与归约，其他家族在这个子样本中没有确认回归。
    ""","COHORT.md design.py workloads.csv pairs counts concentration")

    b.add("changes","early","试点复测与短清单的逐项结果",f"""
    每行是一个优化。开发列给出第 0 轮加速倍数，色块只表示额外输入的两轮确认结果。公开任务中保留下来的 17 个试点改动列在上半部，另外 8 个短清单列在下半部。

    {figure(strips(False),"每行不含开发输入，留白表示该行已无其他输入。即使首轮未放行，也显示确认轮结果。TE 表示 Transformer Engine。")}

    {link("Liger",1112)} 在 8 个额外输入中有 1 个回归。{link("vLLM",16828)} 的 4 个回归都在解码输入。短清单放行的 6 个改动一共只留出 18 组输入，它们都保持了加速。
    ""","original_prs prs pairs")

    b.add("changes","extension","新增 35 个改动的逐项结果",f"""
    其中 30 个达到开发门槛。301 个额外输入中，220 个保持至少 1.10× 加速，6 个回归，分布在 4 个改动上。16 个改动的每个额外输入都保持加速。

    {figure(strips(True),"TRT‑LLM 表示 TensorRT‑LLM，TE 表示 Transformer Engine。极大的加速倍数可能来自替换旧的高层计算路径，不能用来说明单条指令的效率。")}
    ""","prs pairs workloads.csv")


def cases(b):
    data=affected()
    entries=[(path(v),P[v["pr"]][0],fmt(v["dev_gain"])+"×",
              f'{fmt(v["ratio1"],3)} / {fmt(v["ratio2"],3)}',
              f'{fmt(min(float(v["delta1"]),float(v["delta2"])),1)}',
              v["n_harm_held"]+" / "+v["n_held"]) for v in data]
    b.add("changes","pairs","同一改动，哪一个输入反转了方向？",f"""
    下面分别列出公开任务 A、独立 Git 历史 B 中所有放行后被确认回归的改动。每个 PR 选取**两轮区间下界较小值最大**的那一项。两个耗时比按确认轮次序排列，绝对增加取两轮配对差值中位数的较小者。

    {tab("项目和 PR|算子|开发|回归输入的耗时比|增加 µs|回归项",entries,"llrrrr")}

    ### 同为 1.31 倍，绝对损失相差一个数量级

    {path(data[3])} 的新实现从批量 128、词表 152,064、p = 0.8，换到批量 99、词表 32,000、p = 0.5，额外耗时约 44 µs。{path(data[4])} 从模型投影缩到仅 1 行、输入和输出宽度 128，额外耗时约 4 µs。后者还要核实部署入口能否走到该路径。

    {path(data[5])} 固定 4096 行，从 FP16、宽度 4096 换到 FP32、宽度 1024。{path(data[2])} 从 8192 个 token 和 72 个专家换到 8 个 token 和 3 个专家。两例都同时改变了多个变量，仅凭成对输入无法判定机制。

    **先分清证据层次。** 前六行是公开提取实现的比较，末两行来自 FlagGems 的提交对。回归项的分母为对应 PR 的额外输入数。每行展示的是有意选择的极端输入，不能代表预期请求损失。
    ""","prs pairs HISTORY.md exposure")

    verified=one("robust",subset="new")
    assert [verified["plus"+str(x)] for x in [2,5,10,20]]==["4","3","2","1"]
    trials=[]
    for s,t in (("new","新增 35"),("released","A 组全部"),("history","B 组完整")):
        c=one("counts",subset=s)
        r=one("robust",subset=s)
        trials.append([t,f'{c["harms"]} / {c["admitted"]}',f'{c["strict_harm"]} / {c["strict"]}',
                       f'{r["all_exact_harm"]} / {r["all_pairs_exact"]}',r["adjusted"],r["both_order"]])
    b.add("changes","uncertainty","更严的复核条件会留下哪些回归",f"""
    将开发输入也交给两个确认进程，要求两轮的 95% 区间上界均 ≤ 1/1.10。新增改动仍有 29 个通过，**4 个回归全部保留**。因此开发输入偶然测快，无法解释这四次反转。

    {tab("样本|原门槛|严验开发|全数值相等|同时校正|顺序分层",trials)}

    前三列数字为回归 PR 数 / 放行数。“全数值相等”要求该 PR 所有测试输入、各轮已检查块的两端输出均相等。最后两列保留原放行集，分别检查加严后的回归数。数值相等和通过容差检查都限于已验证输入。

    ### 排除少量离群点能否改变结论

    A 的 11 个回归输入和 B 的 5 个回归输入，在两个确认进程中各至少有 30/31 对 r > 1.20。按固定重采样方案，区间下界恰为第 11 个顺序统计量。即使把其中 9 个超过门槛的值改成不超过，仍至少有 21 对超过门槛。若仅删除观测，任意保留 3 对或更多，配对中位数仍超过门槛。

    这里的校正采用一侧精确顺序界，对A 到 D 所有计划内额外输入和两个确认进程共 2460 次比较做 Bonferroni 校正。这个界要求进程内块独立且分布稳定。上面的计数检查仅描述记录本身，在存在时间相关时仍成立。

    ### 还要不要设一个绝对时间门槛

    在原相对门槛外，再要求两轮差值区间的下界超过 **2、5、10、20 µs**，新增样本的回归数依次为 **4、3、2、1**。阈值应由调用频率和产品预算决定。小于 10 µs 的一次变化也可能在多层调用中累积。
    ""","ROBUSTNESS.md STABILITY.md counts robust stability floor_inputs")

    b.add("changes","exposure","回归输入出现多频繁才会抵消收益",f"""
    只有两种输入时，设开发输入每次节省 g 微秒，回归输入每次多用 h 微秒。回归输入的次数占比达到 **g / (g + h)** 时，两部分时间恰好抵消。再用各自的旧耗时换算成旧版的时间占比，两种口径可能相差很大。

    {figure(exposure(),"每行使用与上表相同的一对输入。分别按两轮的配对时间差中位数求平衡点，再对两轮结果取平均。时间占比以旧版两种输入的中位时间为权重。")}

    **GroupNorm 的例子。** 回归输入每次增加约 284 µs。它的调用次数约占 39% 时，收益被抵消。由于该输入原本开销较小，此时它只占旧版总执行时间约 5.7%。只看占用旧时间最多的形状可能忽略这个风险。

    **INT4 MoE 的反例。** 单行回归虽然超过相对门槛，增加的微秒数很小。如果另一种调用总是表中很大的开发输入，单行调用需占到约 99.7% 才可能抵消收益。这个例子还受部署分支限制。

    > 这是假设调用时间可加的两点情景分析。有些形状属于不同模型，未必共存。结果既不推断流量分布，也不等同于混合请求的中位数或服务吞吐量。
    ""","EXPOSURE.md exposure exposure_prs residual")
