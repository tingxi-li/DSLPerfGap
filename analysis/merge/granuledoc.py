"""J4. Timing robustness and controlled device changes on the two short J losses."""
from book import one,rows,yes,fmt,tab
from ortdoc import pr

C="granule_cases"
S="granule_summary"


def cell(i,mode="rotate"):
    return one(C,index=i,mode=mode)


def event(i,a,b,m="rotate"):
    return one(S,index=i,base=a,arm=b,mode=m)


def mechanism(b):
    assert len(rows("granule_checks",valid=1))==4140 and len(rows("granule_layouts"))==16560
    modes=(("cold","单次"),("repeat","同址 16 次"),("rotate","换址 16 次"),("steady","连续 16 次"))
    data=[]
    for i,title in ((1,"OneHot"),(19,"Gather")):
        for key,name in modes:
            x=cell(i,key)
            y=event(i,"old","new",key)
            data.append((title,name,*(fmt(x[k],2) for k in ("old_us","new_us","delta","ratio")),
                         fmt(y["strict_lo"],2),"通过" if yes(x,"robust") else "未过"))
    b.add("mechanism","short-clock","只有几微秒的回归，经得起换计时方法吗？",f"""
    J 组另两次回归很短。单次 OneHot 多用的时间只比 2 µs 的绝对门槛多 0.048 µs。我们重新抽取输入数值，复跑这两个改动的 34 个原始配置，再加入 242 个针对性对照。四种模式都用一次图回放，改变计时区间内的调用次数、地址复用和区间前的缓存准备。

    ### 两个原始回归点在四种模式下都超过 20%

    {tab("算子|模式|原版|合入|配对差|耗时比|校正下界|严格",data,"llrrrrrc")}

    前三种模式每段计时前都先写 256 MiB 缓冲。第二种复用同一组地址，第三种使用 16 组不同地址。最后一种复用地址且省去预写。耗时以 µs 计。成组时间除以 16，抽样单位仍是一个计时区间。分别取中位数，配对差可能不等于前两列的差。

    **界限。** 在这轮更大的诊断网格里，OneHot 单次的普通区间仍支持回归，但 276 输入 × 4 模式 × 2 确认轮的同时下界降到 1.14。三种成组计时均通过严格判据。GatherElements 四种均通过。成组回放既能减小时间刻度误差，也会改变调用间距和数据复用，无法用它替代单次延迟。

    4,140 次输出和保护区检查通过。16,560 条图记录核验了实际分支、调用次数与网格。下面用换址计时看机制，所有模式都保留在原始表中。
    ""","GRANULE.md granule_grid.csv granule_checks granule_layouts granule_runs granule_cases granule_summary",kind="dense")

    def split(i):
        x=cell(i)
        zero=event(i,"dense","zero_dense")
        write=event(i,"zero_dense","new")
        return (f'{x["n"]} × {x["depth"]}',x["off"],fmt(zero["old_us"]),fmt(zero["new_us"]),
                fmt(x["new_us"]),fmt(zero["delta"],2,signed=True),fmt(write["delta"],2,signed=True))
    n=rows(C,mode="rotate",src="depth")
    assert sum(yes(z,"harm") for z in n if z["off"]=="0")==24
    assert not any(yes(z,"harm") for z in n if z["off"]=="-1")
    b.add("mechanism","onehot-clear","多做一次清零，要省下多少写入才值得？",f"""
    {pr(4012)} 的 OneHot 在未命中位置应为 0 时，先清零全部输出，再只写入命中的位置。旧版对输出的每个位置都做判断并写入。保持同一个合入版本和相同输出，分别关掉新分支，或保留清零、把后续写入换回密集实现。

    ### 在合入代码中分开改变清零和写入算法

    {tab("索引数 × 深度|未命中|密集|清零再密集|合入|清零代价|换写法影响",
         [split(i) for i in (36,37,45,85,93,0)])}

    耗时与配对差以 µs 计。倒数第二列比较密集写入前是否增加清零，最后一列比较清零后用稀疏或密集写入。未命中值为 −1 时三者都走密集路径。4 个索引、深度 2 时，改为 0 触发了额外清零，约增加 4.16 µs，改变写入方式仅省约 0.13 µs。

    **放大后方向反转。** 4,096 个索引、深度 1,024 时，清零多花约 9.73 µs，稀疏写入却省约 24.06 µs。末行是开发输入，关闭新分支的耗时为合入版的 {fmt(event(0,"new","dense")["ratio"])} 倍。

    **负对照。** 60 项定向构造覆盖两个轴位置。未命中值为 0 时，30 项中有 24 项回归、4 项获益。改为 −1，30 项中无确认回归。合并两套菜单后共有 27 个回归点，关掉新分支能全部消除，也会在 9 个原来获益的点上比合入版慢逾 20%。这个计数只描述本次测试点。
    ""","granule_build.py granule_design.py granule_inputs granule_cases granule_summary",kind="dense")

    def width(i):
        x=cell(i)
        blocks=" / ".join(one("granule_layouts",index=i,run=1,mode="rotate",arm=a)["blocks"] for a in ("w1","w4","new"))
        return (x["shape"].strip("[]").replace(","," × "),blocks,fmt(x["old_us"]),
                fmt(x["control"]),fmt(x["second"]),fmt(x["ratio"]))
    m=rows(C,mode="rotate",src="shape")
    assert len(m)==152 and sum(yes(z,"harm") for z in m)==128
    b.add("mechanism","gather-work","一个线程处理更多元素，什么时候会逆转？",f"""
    {pr(4989)} 同时改变了 GatherElements 的索引处理和每线程工作量。固定合入代码，只把每个线程最多处理的元素数从 16 改为 4 或 1。该常数一起控制循环展开、每线程工作和线程块数。将这三者的联合作用与其他代码改动分开检验。

    ### 同一个轴、同一种索引、同一个合入版本

    {tab("输入形状|块数 1 / 4 / 16|旧版 µs|工作量 1|工作量 4|合入 16",
         [width(i) for i in (142,150,158,198,214,230,238)])}

    最后三列分别对照原始父提交，越低越快。沿第 0 轴查询，32 位下标在两轴共同合法范围内随机生成。47 到 49 列都能触发回归。256 列时一个块要处理更多数据，合入耗时为旧版的 5.03 倍。到 8,192 列，合入耗时约为旧版的 60%，工作量 4 更快。

    **跨输入核验。** 19 种宽度各交叉两轴、两种索引位宽和两种取值规则。152 项中 128 项回归，110 项满足严格条件。换 32 位或 64 位索引各有 64/76 回归。按顺序索引和随机索引也各有 64/76。单列按序取回原值的 30 项对照中仍有 28 项回归。

    **退回常数的代价。** 跨三套菜单的 157 个回归点，改到 1 均能修复。但 22 个原来获益的点会比合入版慢逾 20%，开发输入的代价为 {fmt(event(17,"new","w1")["ratio"])} 倍。不能根据最差一项就推断全局回退的收益。
    ""","GRANULE.md granule_build.py granule_grid.csv granule_cases granule_layouts granule_summary",kind="dense")
