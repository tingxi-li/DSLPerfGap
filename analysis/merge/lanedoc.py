"""L. Cross-operator extension of the ATen study."""
from book import EXP,fmt,pct,rows,one,tab,load,yes
from atendoc import pr

LABEL={43354:"重复索引",97090:"直方图",103314:"累积和",115013:"三角矩阵",
       125362:"逐通道卷积",151917:"Gather",152380:"IndexSelect"}


def frame(b):
    q=load(EXP/"lanes_grid.csv")
    source=load(EXP/"lanes_scope.csv")
    assert len(q)==804 and len(source)==33
    versions=load(EXP/"lanes_revisions.csv")
    assert len(versions)==7 and len({x["author"] for x in versions})==6
    assert sum(yes(t,"panel") for t in q)==84 and sum(yes(t,"core") and not yes(t,"dev") for t in q)==112
    detail={43354:"代理，每项重复 256 次",97090:"公开表，FP32 部分",
            103314:"公开形状，自定 FP32",115013:"公开表，保留原地写",
            125362:"公开表，补足步幅与填充",151917:"代理，按第 0 维收集",
            152380:"公开脚本，只测选取阶段"}
    rows=[]
    for p in LABEL:
        g=[t for t in q if int(t["pr"])==p]
        panel=[t for t in g if yes(t,"panel")]
        cols=sum(int(v["occurrences"]) for v in panel)
        assert sum(yes(t,"core") for t in g)==17
        rows.append((pr(p),LABEL[p],cols,len(panel),16,len(g)-len(panel)-16,detail[p]))
    b.add("changes","lanes-frame","再取 7 次改动，检查索引、扫描与卷积",f"""
    L 组沿用 K 的 198 个历史提交，检查另外 10 个明确列名的源文件。33 个提交命中，筛出 7 个进入主线的 CUDA 前向优化，涉及 6 个作者标签。按标题、源码与可复现实验的条件定向选样，两个组没有重复提交。

    {tab("PR|算子|原条目|去重|留出|对照|开发侧证据",rows,"llrrrrl")}

    **分母。** 每个改动以第一项作为单点开发测试，另用去重后的整组测试复核。只有中间的 112 个留出输入用于同预算比较。其余 608 项是机制对照。每个改动独立定性，同一 PR 的多个输入不能扩充 PR 数。

    **证据。** {pr(151917)} 合并了两次先提交、后撤回的实现，增加了路径限制。沿用其三维正确性用例，计时另设代理。{pr(152380)} 原脚本从 24 × 192 × 156 的张量开始，生成重复索引再选取。这里先准备索引再计时，不能拿单阶段耗时冒充原脚本的端到端加速。

    **数值。** 给每次调用同一个有边界标记的输出区，原地运算前恢复输入，非原地运算前填充哨兵。用可精确累加的整数值、独立索引、掩码或移位乘积逐元素核对。最大两个累积和输入各含 20.48 亿个 FP32 元素。这样可以识别错写和漏写，尚未覆盖一般浮点数据的舍入误差。
    ""","LANES.md LANES_EXEC.md lanes_scope.csv lanes_revisions.csv lanes_evidence.csv lanes_grid.csv",kind="dense")


def distribution(b):
    from book import TABLES
    if not (TABLES/"lanes_cells.csv").exists():
        return
    def get(p,i):
        t=one("lanes_cells",pr=p,phase="graph",index=i)
        a=one("lanes_cells",pr=p,phase="direct",index=i)
        assert yes(t,"valid") and yes(a,"valid")
        meta=rows("lanes_records",pr=p,index=i)
        active={int(v["active"]) for v in meta}
        assert len(meta)==3
        c=next(iter(active)) if len(active)==1 else f"{min(active)}–{max(active)}"
        sign="↑" if yes(t,"harmed") else "↓" if yes(t,"gain") else ""
        return t,(f"{c:,}" if isinstance(c,int) else c,fmt(t["old_us"],1),fmt(t["new_us"],1),
                  fmt(t["ratio"],3)+sign,fmt(a["ratio"],3))
    parts=[]
    for i in (0,3,5,7,8,34):
        z,obs=get(43354,i)
        assert int(z["params"])==1048576
        labels=dict(equal="均分",front="首行",zipf="幂律")
        parts.append((f'{int(z["shape"]):,}',labels[z["values"]],*obs))
    second=[]
    other=rows("lanes_cells",pr=97090,phase="graph",shape="1048576",params="100")
    names={"wide":"均匀","narrow":"乘 0.01","spike":"全 0.5"}
    for z in other:
        _,v=get(97090,z["index"])
        second.append((names[z["values"]],*v))
    assert len(second)>=2
    b.add("mechanism","lane-inputs","输出长度固定，改变重复次数的分配",f"""
    PyTorch {pr(43354)} 将写索引时每行一个线程改为每行一个线程束。我们指定的开发输入为第一行，输出共 1,048,576 个整数。其余行都保持这一输出长度。前四行让每个输入分别重复 256、32、2、1 次。有效行指至少写一个元素。

    {tab("输入行|分配|有效行|旧 µs|新 µs|图比值|直接比值",parts,"rlrrrrr")}

    **固定输入和输出形状再改分布。** 最后三行输入也都是 1,048,576 行。把所有输出集中到第一行，旧版从 28.7 µs 增至 8,100.9 µs，新版也变慢，但从 154.6 µs 增至 279.6 µs。于是新版相对旧版从确认回归变为确认加速。两种实现的绝对耗时都值得核对。

    ### 直方图上另做一次输入对照

    {tab("分布|非空桶|旧 µs|新 µs|图比值|直接比值",second)}

    {pr(97090)} 固定 1,048,576 个 FP32 值和 100 个桶。把均匀输入限制在范围的前 1% 后，图重放的新旧比从 0.622 变为 4.127。该 PR 的单点开发输入用 80 个桶，只加速 1.087×，未通过 1.10× 门槛。此处保留作为机制对照，未计入单点放行后的回归数。
    ""","LANES_EXEC.md lanes_inputs.py lanes_cells lanes_records lanes_contrasts lanes_gates",kind="dense")
