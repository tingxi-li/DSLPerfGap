"""Two operator follow-ups which require the actual caller's constraints."""
from book import TABLES, fmt, link, one, rows, tab, yes
from prefixdoc import SPEC, SOURCE, display, setting


def comparison(z):
    if not yes(z,"valid"):
        return "×"
    tag="▲" if yes(z,"harm") else "▼" if yes(z,"gain") else ""
    return fmt(z["ratio"])+tag+("" if yes(z,"stable") else "*")


def projection(b):
    if not (TABLES/"int4_cells.csv").is_file():
        return
    all_tests=rows("int4_cells")
    assert len(all_tests)==92
    tiny=[]
    for phase in ("released","adjusted"):
        for t in rows("int4_cells",prep="evict",phase=phase):
            direct=one("int4_cells",prep="repeat",phase=phase,index=t["index"])
            assert not yes(t,"module_ok") and t["inner_width"]=="64"
            def value(k):
                return fmt(t[k]) if yes(t,"valid") else "×"
            tiny.append((t["m"],t["used_group"],value("old_us"),value("new_us"),value("ratio1"),value("ratio2"),
                         comparison(t),comparison(direct)))
    assert len(tiny)==4
    info=[]
    for prep in ("evict","repeat"):
        for phase in ("up","module"):
            for mode in ("cuda","triton"):
                sel=rows("int4_cells",phase=phase,prep=prep,new_path=mode)
                assert len(sel)==(19 if mode=="cuda" else 2) and all(yes(z,"module_ok") for z in sel)
                info.append(("冲刷" if prep=="evict" else "重复","上投影" if phase=="up" else "全模块",
                             "CUDA" if mode=="cuda" else "Triton",len(sel),
                             *(sum(yes(z,k) for z in sel) for k in ("valid","strict","harm","material","gain"))))
    b.add("mechanism","int4-caller","这个回归输入在完整专家模块里成立吗？",f"""
    **上投影可以单独运行，接上下投影就有问题。** {link("vLLM",13321)} 的触发输入是隐藏宽 128、上投影输出宽 128。按 Git 版构造权重，门和上投影各占 64，构造器把量化分组从 128 改为 64。下投影 K = 64，无法被 CUDA 默认 K 块宽 128 整除。这个双投影配置不满足启动约束，未运行。

    {tab("词元|分组|旧 µs|新 µs|复测一|复测二|冲刷|重复",tiny)}

    只测上投影，用重复的缩放系数和偏移量保持反量化矩阵逐项相等。按 Git 实现复用输出槽，不额外清零。除末列外先冲刷缓存。每格比值为新耗时 / 旧耗时。▲ 回归，▼ 加速，× 数值未过，* 旧版对照漂移。

    ### 对可以完成两次投影的 21 个设置分别检查

    {tab("准备|范围|新分支|设置|有效|更严|回归|加门槛|加速",info)}

    全模块从给定专家编号开始，含对齐、两次投影、激活、路由权重和加和。三轮每臂 12 次，须相对 FP32 参考和旧实现都通过有限值及相对 L2 ≤ 0.02。更严还要逐元素绝对和相对容差各 0.01。加门槛要求回归在两轮确认中均增加至少 2 µs，且旧版比值在 1.05 倍内或差值小于 2 µs。
    ""","INT4.md int4_design.py int4_cells int4_runs",kind="dense")
    projections(b)


def projections(b):
    values=[]
    for t in sorted(rows("int4_cells",phase="up",prep="evict"),key=lambda z:int(z["index"])):
        m=one("int4_cells",phase="module",prep="evict",index=t["index"])
        r=one("int4_cells",phase="module",prep="repeat",index=t["index"])
        def shown(key):
            return fmt(m[key]) if yes(m,"valid") else "×"
        values.append((t["h"],t["inner_width"],t["m"],"T" if t["new_path"]=="triton" else "C",
                       comparison(t),shown("old_us"),shown("new_us"),comparison(m),comparison(r)))
    assert len(values)==21
    b.add("mechanism","int4-both","从一次 INT4 乘法到两个投影的总时间",f"""
    每个词元选两个专家，前 18 行有 8 个专家。新版默认在每个专家平均分到不超过 6 次计算时走 CUDA（C），因此词元数从 24 变为 25 时回到 Triton（T）。H 是隐藏宽，I 是单侧中间宽。上投影输入 H、输出 2I，激活后下投影输入 I、输出 H。

    {tab("H|I|词元|路径|上投影|旧 µs|新 µs|模块|重复",values)}

    耗时为完整模块。比值取后两轮中位比的均值。末列重复，其他先冲刷。▲ 和 ▼ 分别表示回归和加速，× 表示数值失败，* 表示旧版漂移。最后三行按 DeepSeek‑V3 在张量并行度 8 时的专家维度构造，256 个专家、每词元选 8 个。这里用合成权重和路由，只能解释模块。
    ""","INT4.md int4_cells int4_runs",kind="dense")


TAGS=dict(positive="↑",negative="↓",inside="≈",unresolved="?",unstable="~",invalid="×",no_screen="×")
MARKS="↑ 增时，↓ 减时，≈ 在 ±1 个百分点内，? 未定，~ 旧版漂移，× 数值或筛查失败。"


def symbol(t):
    s=TAGS[t["material"]]
    return fmt(t["pp"],signed=True)+s if s not in ("×","~") else s


def effect(c,a,d):
    return one("rollout_effects",**setting(c),a=a,b=d,kind="rollout" if a=="old" else "placement")


def placement(b):
    if not (TABLES/"rollout_decisions.csv").is_file():
        return
    table=[]
    contrast=[]
    for c in SPEC:
        r=one("rollout_decisions",**setting(c))
        count=int(r["fixed_k"])
        plans=[effect(c,"old",s) for s in ("early","late","small","wide","best","worst")]
        assert all(int(p["l"])==count for p in plans)
        diffs=[effect(c,*pair) for pair in (("early","late"),("small","wide"),("best","worst"))]
        both=one("rollout_effects",**setting(c),kind="interaction")
        table.append((display(c),count,*(symbol(t) for t in plans[:4]),*(symbol(t) for t in diffs[:2])))
        contrast.append((display(c),*(symbol(t) for t in plans[4:]),symbol(diffs[-1]),
                         fmt(diffs[-1]["predicted_pp"],signed=True) if yes(diffs[-1],"screen") else "×",
                         symbol(both),symbol(effect(c,"old","all"))))
    data=rows("rollout_decisions")
    assert len(data)==8 and sum(int(t["n"]) for t in data)==412
    total=sum(yes(z,"bigger") for z in data if z["model"]=="resnet")
    valid=sum(v["material"] in ("positive","negative","inside","unresolved") for v in rows("rollout_effects"))
    b.add("models","placement-width","替换同样多的位置，先后顺序和组宽哪个更重要？",f"""
    {SOURCE} 的提取版本。取独立于原筛查的三轮输入，每轮六批。按形状、步幅、精度、组数、常数和组宽归类。每类取一半向下取整，加起来为 K。每轮用同一输入、同一模型比较以下四个各换 K 处的方案。

    **同类早晚。** 每类取最早或最晚出现的那一半，保证各类出现次数相同。**最窄最宽。** 对所有位置按每组元素数排序，取两端各 K 处，允许各类出现次数变化。

    {tab("模型 尺寸 × 批|K|早|晚|窄|宽|晚 − 早|宽 − 窄",table)}

    前四项是相对全旧版的耗时变化百分比。后两项直接比较同一个计时块中的两种替换方案，以全旧版为分母，单位为百分点。{MARKS}

    ### 对原有判断的检验

    预先预期 ResNet 中宽窄的差异大于同类早晚的差异，4 个设置中 {total} 个的点估计符合。这个比较看两项差值的绝对值，未给二者绝对值之差作显著性检验。各组的权重、激活和上下文仍可能不同。

    全部 128 项比较有 {valid} 项通过数值和旧版稳定性要求。方向结论须三轮、两份旧版参照均成立。只用旧输入单测过的签名决定位置，未用本表整模结果挑选。
    ""","ROLLOUT.md rollout_batches.csv rollout_scores.csv rollout_decisions rollout_effects",kind="dense")
    b.add("models","placement-predicted","按原始单测选同样多的位置，换输入后还能区分吗？",f"""
    每个设置仍换 K 处。只读取原筛查进程 0 的算子单测，用新减旧的微秒差给所有位置排序。取预测最省时的 K 处为“优”，取另一端为“劣”。相同签名共用一个测量值，平手按前向顺序。这两组的输入类型和位置都可能不同。**没有看到新的前向耗时再改选位置。**

    {tab("模型 尺寸 × 批|优|劣|劣 − 优|预测差|残差|全换",contrast)}

    优、劣和全换是相对整模旧版的变化百分比，差和残差为百分点。{MARKS} 预测差是原单测有符号耗时差的加和之差，除以新输入实测的全旧版耗时。预测只对分子事前固定。阈值、位置和覆盖率均没有按整模收益调整。

    ### 两组一起换，是否接近各自效果相加

    残差列另取上页最窄和最宽两组。它们不重叠，可以把两组同时换新。残差等于同时换新的耗时减去两组单独换新的耗时，再加回一次全旧版，最后除以全旧版。接近零只表示这两组在该输入上的总差接近相加。

    每项取同块差值，在一批的 11 个块中取中位数，按请求算区间，再汇总三轮。全量记录还保留只换首尾、按宽度上限或单测门槛选择、切换并集、换原生实现的计时。它们没有相同的替换数。计时覆盖模型前向，排除初始化。
    ""","ROLLOUT.md SITES.md rollout_scores.csv rollout_checks rollout_runs rollout_effects",kind="dense")
