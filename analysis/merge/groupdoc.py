"""The public Liger grid, neighboring workloads, and interventions with Git modules."""
from book import fmt, link, one, pct, rows, tab, yes, figure
import figures


NEW="https://github.com/linkedin/Liger-Kernel/blob/dea3a772e18bb2610341f7bd9e7ecb1284bec023"
OLD="https://github.com/linkedin/Liger-Kernel/blob/5057ca8799f2ad2d7e36a1c1440a68f4f037f27b"
CSV="/benchmark/data/all_benchmark_data.csv"
G="group_factorial"


def mechanism(b):
    gates=rows("group_mechanism_gates")
    published=[float(q["gain"]) for q in gates if q["phase"]=="published"]
    graphs=[float(q["gain"]) for q in gates if q["phase"]=="public"]
    assert len(gates)==9 and all(yes(q,"pass_gate") and float(q["worst"])<.831 for q in gates)
    checks=rows("group_mechanism_checks")
    assert len(checks)==2043 and all(yes(q,"valid") for q in checks)
    native=rows(G,prep="evict",baseline="old",arm="new")
    assert len(native)==60 and sum(yes(q,"harmed") for q in native)==27 and sum(yes(q,"gain") for q in native)==18
    assert sum(yes(q,"harmed") for q in rows(G,prep="repeat",baseline="old",arm="new"))==28
    swap=rows("group_edges",prep="evict",flip=1)
    assert len(swap)==7 and sum(yes(q,"center_gain") for q in swap)==5
    b.add("mechanism","gn-grid","公开测试改变了通道数，却固定了每组的工作量",f"""
    {link("Liger",1112)} 把逐通道归一化改成[按元素索引仿射参数]({NEW}/src/liger_kernel/ops/group_norm.py#L80-L108)。作者在 PR 中报告约两倍前向加速，并提到 H100 测试。[合并前]({OLD+CSV})与[合并后]({NEW+CSV})的数据文件分别记录 A100 与 B200。三种来源的耗时不能直接相除。

    ### 用一张 A100 重跑两个 Git 版本

    仓库都有 7 个 FP32 前向配置。批量 128，每组 4 个通道，每通道长度 512，通道总数从 32 翻倍到 2,048。每组始终只有 2,048 个元素。用原计时器跑 500 ms 重复窗口，三轮几何平均加速在 **{fmt(min(published),3)} 到 {fmt(max(published),3)}×**。改用交错图重放，两种准备方式为 {fmt(min(graphs),3)} 到 {fmt(max(graphs),3)}×。每种计时的最慢一项也节约超过 16% 时间。

    ### 锁定 12 组、批量 16，改变每组规模

    {figure(figures.group_grid(),"中心 H 为表头的组大小除以该行的通道数。左右让每个通道长度减一或加一，三点共享输入前缀和仿射参数。比较同格内新旧两版，计时前扫过 256 MiB。")}

    **20 个中心点对应 40 对相邻比较，其中 7 对跨过两个门槛。** 从中心移到一侧，有 5 对从加速到回归，另有 2 对从回归到加速。紧邻重放计为 28 项回归，多出的一项下界为 1.200000065，按 6 位小数即落在门槛上。2,043 组数值检查全部通过。这些边界经过刻意选择，27/60 不能用作线上发生率。
    ""","GROUP.md group.py group_mechanism_gates group_mechanism_summary group_mechanism_checks group_edges group_factorial",kind="dense")

    def cell(h,a,base="old"):
        return one(G,length=h,per_group=4,baseline=base,arm=a,prep="evict")
    def mainrow(h):
        t=cell(h,"new")
        return (f"{h:,}",f'{int(t["block"]):,}',fmt(t["old_us"],1),fmt(t["new_us"],1),
                fmt(t["ratio"],2),fmt(cell(h,"new_small")["new_us"],1),fmt(cell(h,"new_large")["new_us"],1))
    def ratio(h):
        t=cell(h,"new_large","new_small")
        return f'{fmt(t["ratio"],2)} 倍，两轮区间的外包络为 {fmt(t["lower"],2)} 到 {fmt(t["upper"],2)}'
    table=[mainrow(h) for h in (2047,2048,2049,4095,4096,4097)]
    b.add("mechanism","gn-tile","同样多一个元素，缩小分块只能解释一处跳变",f"""
    每组 4 个通道。把每通道长度 H 加 1，每组增加 **4 个**元素。[旧版]({OLD}/src/liger_kernel/ops/group_norm.py#L207-L226)和[新版]({NEW}/src/liger_kernel/ops/group_norm.py#L208-L229)都把组大小向上取到 2 的幂，最多 65,536。于是从 2,048 到 2,049 和从 4,096 到 4,097 都会使分块翻倍。

    ### 相同的一份张量，显式指定两种分块

    {tab("长度 H|默认分块|旧 µs|新 µs|新 / 旧|新小块 µs|新大块 µs",table)}

    前三行强制 8,192 和 16,384，后三行强制 16,384 和 32,768。保留原循环及尾部掩码，四个 warp。旧版也做同样干预。每列取三轮中位数，比值先按计时块配对，和直接除两列时间略有不同。

    **长度 2,049。** 新版默认从 23.6 升至 229.4 µs。把大块改回小块后只需 31.7 µs。同一输入下新版大块耗时是小块的 {ratio(2049)}。只切换分块已经足以再现大部分损失。

    **长度 4,097。** 新版默认从 45.1 升至 435.2 µs。强制小块仍需 429.1 µs。大块耗时是小块的 {ratio(4097)}。此处改回小块只能省下约 1.4%。

    ### 在边界左侧寻找反例

    4,095 和 4,096 的默认块相同，前者的新版耗时依然是后者的 6 倍。反过来，固定在 4,096 强制使用大块又会让时间从 45.1 升至 327.7 µs。因此长度和分块之间存在交互。仅测试边界正中和右侧会把两种现象混为一谈。

    比值为同一输入下的测量。跨长度比较的是时间中位数，不能沿用格内配对区间。
    ""","GROUP.md group_report.py group_edges group_factorial group_factorial_runs",kind="dense")

    ablations=[]
    for a,label in (("new","未改"),("new_small","小块"),("channels","组内通道数 C"),("size","组大小 W"),
                    ("divisor","仅除数 H"),("both","同时固定 W 与 C")):
        tests=rows(G,prep="evict",baseline="old",arm=a)
        affected={(r["length"],r["per_group"]) for r in native if yes(r,"harmed")}
        prior=[r for r in tests if (r["length"],r["per_group"]) in affected]
        assert len(tests)==60 and len(prior)==27
        r=cell(4097,a)
        ablations.append((label,sum(yes(q,"harmed") for q in tests),sum(yes(q,"gain") for q in tests),
                          sum(yes(q,"harmed") for q in prior),fmt(r["new_us"],1),r["div"],r["spills"]))
    inter=rows(G,prep="evict",baseline="channels*size",arm="both*new")
    assert len(inter)==60 and sum(float(t["upper"])<1 for t in inter)==48
    assert not any(int(q["div"]) for q in rows(G,prep="evict",baseline="old",arm="divisor"))
    b.add("mechanism","gn-static","哪些尺寸信息能消除长尾？",f"""
    新版要把每个偏移量除以 H，得到当前通道。H 来自组大小 W 除以每组通道数 C。分别把 W、C 或两者声明为编译期常量。再做一个对照，把计算出的 H 直接写成字面量，W、C 仍用原接口。全程使用相同的 Triton、输入和默认分块，小块行单独改变分块。

    ### 60 项中各有多少仍会触发门槛？

    {tab("新版干预|回归|加速|原 27 中仍慢|µs|整除|溢出",ablations,"lrrrrrr")}

    回归和加速都相对原始旧版。最右三列固定每组 4 通道、长度 4,097。整除为静态 PTX 中 32 位整数除法数，溢出为编译元数据 n_spills。门槛使用原始比值。单独固定 W 的回归数有 1 项、仅给 H 的加速数有 1 项距门槛不足百万分之一。

    **观察一。** 只给 H，所有输入的 PTX 都不再出现该整除指令。27 项里仍有 18 项回归，其中长度 4,097 还需 396.3 µs。用整数除法的静态计数无法单独解释跳变。

    **观察二。** 同时固定 W 与 C，原来的 27 项中有 23 项达到加速标准，整个面板无确认回归。紧邻重放也是 49 项加速、0 项回归。若两个信息的作用可以相乘，则“同时固定 × 未改”除以“仅 W × 仅 C”的耗时比应为 1。60 项里有 48 项的两轮配对区间都在 1 以下。

    ### 这一干预的使用范围

    这里隔离了传入哪些静态信息。改变常量会同时改变多个代码生成决策，静态元数据不等于执行指令数或运行时访存量。尺寸特化会增加编译变体，表中只计稳态。后面再检查这些收益能否穿过模型的调用分布。
    ""","GROUP.md group.py group_report.py group_factorial group_factorial_runs",kind="dense")
