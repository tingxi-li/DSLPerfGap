"""Paddle interventions on the same historical inputs and on new shape panels."""
from statistics import median
from book import TABLES,fmt,one,rows,tab,yes

P="fw_dispatch_"
PHASE={"cold":"单次","repeat":"紧邻"}
PR={38602:"Softmax",78321:"LayerNorm",78409:"TopK"}


def total(pr,policy,phase="cold",subset="all"):
    return one(P+"totals",pr=pr,policy=policy,phase=phase,subset=subset)


def section(b):
    if not (TABLES/(P+"borders.csv")).is_file():
        return
    checked=rows(P+"checks")
    assert len(checked)==2016 and all(yes(t,"valid") for t in checked)
    result=[]
    for pr in PR:
        for phase,tag in PHASE.items():
            x=total(pr,"focal",phase)
            prev=total(pr,"focal",phase,"prior")
            result.append((pr,tag,x["n"],prev["n"],x["original_harm"],x["rescue"]+" / "+x["at_risk"],
                           x["strict_rescue"]+" / "+x["strict_at_risk"],x["persist"],x["new_losses"]))
    b.add("mechanism","branch-overview","三项改动，强制走另一条路有多大作用？",f"""
    选取 Paddle 的三个回归案例。保留 50 个原输入，增加 622 个组合。另用三个新进程测量，每次 31 轮配对。所有输入通过数值和启动检查。单次在 256 MiB 写入后测量，紧邻指先执行一次相同的图再计时。每项预先指定一个重点对照。

    {tab("PR|方式|输入|原有|合入回归|消除 / 重现|同时界|仍亏|新增回归",result)}

    - **#38602 Softmax**　减少每块处理的列数，保持归约方向 32 个线程。单次的 16 个重现点都未达到消除标准。
    - **#78321 LayerNorm**　保留最外层选择，绕过新增的兼容路径。重现点全部消除，同时失去原先达标的收益。
    - **#78409 TopK**　保留排序，仅切至另一种块数策略。两种方式下大部分回归仍存在。

    重现和消除沿用索引实验证据标准。仍亏计重现点干预后继续确认回归的个数，界跨阈值的点可能两端都不计。新增回归计副本原先未回归的点。新组合用于解释机制，不进入原始放行统计。
    ""","FW_DISPATCH.md fw_dispatch_totals fw_dispatch_checks fw_dispatch_effects",kind="dense")

    controls=[]
    for arm,tag in (("x16","16 × 32"),("x8","8 × 32"),("x4","4 × 32"),("x1","1 × 32"),
                    ("x4y64","4 × 64"),("x4y128","4 × 128"),("x4wide","4 × 至多 256")):
        a,c=(total(38602,arm,p) for p in PHASE)
        controls.append((tag,a["rescue"],a["reversal"],a["sacrificed"],a["traded"],c["rescue"],c["traded"]))
    focus=rows(P+"effects",pr=38602,phase="cold",policy="x4wide",at_risk=1)
    diff=[one(P+"softmax",index=t["index"],phase="cold") for t in focus]
    assert len(diff)==16 and all(yes(t,"same_grid") and yes(t,"faster") for t in diff)
    b.add("mechanism","branch-soft","减少并排列数，还是增加参与归约的线程？",f"""
    Paddle #38602 合入版每块为 32 × 32。x 表示并行处理的列数，y 表示归约方向的线程数。先只改 x。再把 x 固定为 4，只改 y，最高到归约长度与 256 的较小值。启动上限沿用源码，网格可能跟着变。均保留同一设备函数。

    {tab("x × y|消除 / 16|转为收益|失去收益|收益转亏|紧邻消除 / 13|紧邻转亏",controls)}

    前四个数字列是单次，最后两列是紧邻。收益转亏要求原有达标收益在干预后达到回归门槛。两种方式各有 87 个合入版与副本都明确加速的点。

    ### 直接比较 4 × 32 与 4 × 256

    单次 16 个重现点的两种 4 列配置实际网格逐一相同。后一种对前一种都确认快过 1.10 倍，配对耗时比的中位为 **{fmt(median(float(t['ratio']) for t in diff),3)}**。这是看完面板后追加的配对分析。其余尺寸可能触发网格上限，不能套用这项解释。
    ""","fw_dispatch_totals fw_dispatch_softmax fw_dispatch_nodes fw_dispatch_pairs.py",kind="dense")

    equal=[]
    for t in sorted(rows(P+"inputs",phase="cold",pr=38602,t="f32",volume=1,m=1,arm="new"),key=lambda t:int(t["n"])):
        items={z["arm"]:z for z in rows(P+"inputs",phase="cold",pr=38602,index=t["index"])}
        equal.append((t["n"],t["inner"],fmt(t["old_us"],1),fmt(t["new_us"],1),fmt(t["ratio"]),
                      fmt(items["x4"]["new_us"],1),fmt(items["x4wide"]["new_us"],1),fmt(items["x4wide"]["ratio"])))
    assert len(equal)==7
    original=[]
    for t in rows(P+"inputs",phase="cold",pr=38602,panel="author",arm="new"):
        y=one(P+"inputs",phase="cold",pr=38602,index=t["index"],arm="x4wide")
        original.append((t["t"].upper(),fmt(t["old_us"],1),fmt(t["new_us"],1),fmt(t["ratio"]),fmt(y["new_us"],1),fmt(y["ratio"])))
    b.add("mechanism","branch-volume","相同的 524,288 个值，换一种归约方式",f"""
    Paddle #38602，FP32，前导维为 1。固定展平数据及元素总数，维持相同精度和输入散列。把数据解释成不同长度的归约和不同数量的独立列。单次耗时以 μs 计。耗时比以各行自己的父版本为分母。

    {tab("归约长|列数|父版|合入|耗时比|4 × 32|4 × 256|后者比值",equal)}

    归约长度 4096，列数 128，合入耗时接近父版两倍。增加归约线程后降到父版的 42%。每列保留同一种 Softmax 操作，但不同分行方式产生的输出不同。

    ### 回到作者的尺寸，归约长 128，列数 32,768

    {tab("精度|父版|合入|合入 / 父|4 × 128|干预 / 父",original)}

    **FP16 的原始收益直接翻成回归。** 只复测慢点会错过这笔代价。这里的两种精度是公开配置中的一部分，另外两项列数为 48，未纳入干预。
    ""","fw_dispatch_inputs fw_dispatch_checks fw_dispatch_grid.csv",kind="dense")

    layer=[]
    for tag,arm in (("仅绕过兼容判断","bypass"),("强制通用入口","generic"),("通用且总选兼容","compat"),("通用且总选旧归约","legacy")):
        vals=[]
        for ph in PHASE:
            x=total(78321,arm,ph)
            vals.extend((x["rescue"],x["sacrificed"],x["new_losses"]))
        layer.append((tag,*vals))
    near=[]
    for w in (4092,4095,4096,4097,4100):
        items={z["arm"]:z for z in rows(P+"inputs",pr=78321,t="f32",phase="cold",m=1024,n=w)}
        x=items["new"]
        near.append((w,x["route"],fmt(x["old_us"],1),fmt(x["new_us"],1),fmt(x["ratio"]),
                     *(fmt(items[k]["ratio"]) for k in ("bypass","legacy","compat"))))
    b.add("mechanism","branch-layer","LayerNorm 的外层分派和内层兼容判断",f"""
    Paddle #78321 的通用入口为超过 1024 且不是 2 的幂的宽度增加了兼容分支。外层还可能直接使用专门实现。对同样的 267 个输入保留两层选择，逐层换路。单次重现 90 个回归、46 个收益。紧邻重现 77 个回归、48 个收益。

    {tab("干预|单次消除|失去收益|新增回归|紧邻消除|失去收益|新增回归",layer)}

    ### 1024 行 FP32，单次耗时以 μs 计，后四列是对父版的比值

    {tab("宽度|合入路径|父版|合入|合入比|仅绕过|全旧归约|全兼容",near)}

    **宽度 4096 时，外层专门实现在两版都运行。** 强制走通用入口会把本来没有的差异引进来。相邻的 4095 与 4097 落到另一条计算统计量的路径，绕过内层判断就恢复到旧耗时。宽度 4092 又能从兼容分支获益。

    作者也关注数值精度。所有结论限于通过本次验证的输入。回退未必满足其他数值范围，不能据此删除该分支。
    ""","fw_dispatch_inputs fw_dispatch_totals fw_dispatch_nodes.py",kind="dense")

    adjacent=[]
    for ph,name in PHASE.items():
        g=rows(P+"borders",phase=ph)
        for flag,axis in (("threshold","列数"),("rows","行数")):
            h=[t for t in g if t["axis"]==flag]
            adjacent.append((name,axis,len(h),*(sum(yes(t,v) for t in h)
                for v in ("new_harm_flip","new_both","new_strict_both","single_both","multi_both"))))
    crossing=rows(P+"borders",phase="cold",new_both=1)
    assert len(crossing)==3
    ex=[(x["m1"],x["k"],x["n1"]+" → "+x["n2"],*(fmt(x[k]) for k in ("ratio1","ratio2","old","new","single","multi")))
        for x in sorted(crossing,key=lambda x:int(x["m1"]))]
    b.add("mechanism","branch-threshold","多一列，TopK 何时真的因切换路径而翻转？",f"""
    Paddle #78409 的新实现按行列数选择每行一个或多个块。固定 k，沿七个列数阈值和六个行数分界测相邻输入。每个输入还强制单块和多块，保留最后的排序，核对排序启动一致。每种计时有 93 对。

    {tab("方式|改变|对数|回归判断变|两向|同时界两向|固定单块两向|固定多块两向",adjacent)}

    回归判断变允许一边未决。两向要求一侧确认回归，另一侧确认收益。以下列出单次所有两向对。左、右是合入相对父版的耗时比，末四列是同一实现右侧耗时除以左侧耗时。

    {tab("行|k|宽度|左|右|父版|合入|单块|多块",ex)}

    **81 行时，列数从 4999 到 5000，父版和固定路径几乎不变，自然分派耗时却增加约 43%。** 20 行时方向相反。紧邻条件下的反转点也会变化，只有 4000 行、宽 799 到 800、k 为 32 的一对在两种方式下都反转。相邻形状的数据随尺寸重建，强制路径对照使用各自完全相同的输入。
    ""","fw_dispatch_borders fw_dispatch_adjacent fw_dispatch_nodes.py",kind="dense")

    counts=[]
    for phase,tag in PHASE.items():
        g=rows(P+"k",phase=phase)
        counts.append((tag,len(g),*(sum(yes(t,k) for t in g) for k in (
            "new_both","new_strict_both","matched_flip","twin_both","single_both","multi_both"))))
    sample=[]
    for k in (2,8,16,32,64,128):
        z={t["arm"]:t for t in rows(P+"inputs",phase="cold",pr=78409,m=4096,n=1024,k=k)}
        a=z["new"]
        assert a["route"]=="multi"
        sample.append((k,fmt(a["old_us"],1),fmt(a["new_us"],1),fmt(a["ratio"]),fmt(z["single"]["ratio"]),
                       fmt(z["multi"]["ratio"]),fmt(a["delta"],1,signed=True)))
    b.add("mechanism","branch-k","固定每一个输入值，只改要取的个数",f"""
    每个进程内，#78409 的 61 个矩阵各测 3 到 6 个 k。每组验证源张量散列、行列数和合入路径相同。两向指组内存在确认收益与确认回归。首尾指最小 k 回归、最大 k 加速。单块与多块列分别统计固定路径后的两向组数。这里按矩阵分组，不能用上一页的相邻对数当分母。

    {tab("方式|矩阵|两向|同时界|首尾|副本|固定单块|固定多块",counts)}

    ### 4096 × 1024，单次测量，三列比值都以该行父版为分母

    {tab("k|父版 μs|合入 μs|合入比|单块比|多块比|合入增时 μs",sample)}

    **k 从 16 改到 32，始终使用同一多块策略，合入从回归转为收益。** 父版在该范围用时增长更快。只切换单块和多块，在 83 个单次重现点里仅能消除 4 个，另有 77 个仍确认回归。测试该算子时应单独记录 k，即使所有输入形状都没变。
    ""","fw_dispatch_k fw_dispatch_inputs fw_dispatch_effects fw_dispatch_pairs.py",kind="dense")
