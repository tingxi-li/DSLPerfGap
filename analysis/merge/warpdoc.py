"""A longitudinal stress case within one CUB specialization."""
from book import rows,one,tab,link,yes,pct,fmt

API="https://github.com/NVIDIA/cccl/blob/c2851cb221b134bc757246aa346f23e4ae62c8c0/"
BENCH=API+"cub/benchmarks/bench/reduce/warp_reduce_base.cuh"
REV="https://github.com/NVIDIA/cccl/tree/88352debe9e15ef71628bf2006661a01b882f61f/cub/cub/warp"
NAMES={"11279":"U64 异或","11623":"I64 求和","11827":"I64 最小值","11974":"FP32 最小值",
       "12665":"FP32 分段","13406":"FP32 每组 8 行"}
W="warp"


def cell(pr,t,b,r=128):
    return one(W,pr=pr,op=t,b=b,rounds=r)


def study(b):
    data=rows("warp_targets")
    assert len(data)==6 and sum(int(d["cells"]) for d in data)==552
    assert sum(int(x["admitted"]) for x in data)==5
    assert sum(int(x["streaming"]) for x in data)==0
    assert sum(int(x["harm"]) for x in data if yes(x,"admitted"))==4
    assert all(d["cells"]==d["good"] for d in data)
    items=[(link("CUB",x["pr"],"#"+x["pr"]),NAMES[x["pr"]],x["cells"],fmt(x["speedup"],2)+"×",
            "通过" if yes(x,"admitted") else "未过",x["streaming"],x["resident"]) for x in data]
    b.add("changes","warp","同一个 Warp 归约在两种调用者中表现不同",f"""
    **扩展 H。** 选择 [CUB 的 Warp 归约实现]({REV})，按第一父提交回溯同一个文件，以标题里的性能关键词筛选，6 个匹配全部纳入。选题时已知道其中一项之后有修复。对每次合并取真实前后头文件，以相同环境编译。一次合并涉及多种操作或数据类型时，仍只算一次改动。

    ### 先测目标操作，再测其他调用

    选取一个有利于目标路径的开发输入。表中前四项用完整的 32 线程归约，第五项用第 17 个元素结束的分段，最后一项用每个 Warp 处理 8 行的批量接口。全部开发输入在寄存器中循环 128 次。最后两列只数其他配置，区分一次读写和反复计算。

    {tab("改动|开发输入|总项数|首轮加速|门槛|单次慢|循环慢",items,"llrrcrr")}

    5 项越过 1.10×，其中 2 项换用批量接口后确认回归。**276 个单次配置均未确认回归。** 不能把循环放大的损失作为一次实际模型调用的损失。开发输入是研究者挑选的代理，和[上游的计时方式]({BENCH})有差别。

    ### 如何固定其他条件

    同一操作每轮读取同一个 40,320 × 32 数组，改变每个 Warp 分配的行数、有效长度或分段接口。每个线程块 256 个线程，输出始终有 40,320 项。前后版本与独立 NumPy 结果逐项核验。全部 552 项通过数值与 A/A 检查。

    每个输入每轮测 31 个配对图回放块，首轮筛查，后两轮要求各自的区间下界超过 1.20，且配对差中位数各至少 2 µs。批量接口还须在下一页的输出保护对照中满足同样规则。
    ""","WARP.md warp_history.csv warp_targets warp_checks warp.py warp.cu",kind="dense")


def mechanism(b):
    cases=[(11623,"sum",7),(11623,"sum",8),(11974,"f16",8),(11974,"f64",8)]
    names={"sum":"I64 和","f16":"FP16 最小","f64":"FP64 最小"}
    table=[]
    for p,t,m in cases:
        a=cell(p,t,m)
        q=cell(p,t,m,1)
        assert all(yes(a,k) for k in ("confirmed_loss","adjusted","guard_adjusted","restored_by_tree"))
        table.append((f"#{p}",names[t],m,fmt(q["ratio"],3),fmt(a["ratio"],3),fmt(a["guard_ratio"],3),
                      fmt(a["tree_ratio"],3),fmt(a["delta"],1)))
    b.add("mechanism","warp-control","换掉归约分支，四个回归能恢复吗？",f"""
    当一个 Warp 处理 B 行时，批量接口原本可以通过线程间交换和树形归约来计算。底层新增对硬件归约指令的支持，也让这个调用者对部分数据类型采用了另一套实现。比较每个 B 的新旧版本，避免把不同 B 的并行度变化直接当成改动效果。

    ### 用三个对照验证路径

    {tab("改动|操作|B|单次 r|循环 r|双侧保护|强制树形|增加 µs",table,"llrrrrrr")}

    “循环”与增加的时间对应 128 次驻留计算，耗时差是整个核的变化。**双侧保护**把[后来的输出归属修复](https://github.com/NVIDIA/cccl/pull/12121)限制到这里唯一采用的布局，防止没有输出的线程读到未初始化的临时值。在两侧都加保护后，四项回归仍成立。

    **强制树形**只在有保护的新端关闭 REDUX 捷径，分母为有保护的旧端。四项两次确认的中位数都回到 1.05 以内。对每个版本对分别调整 552 个输入和两个确认进程后，四项损失仍通过单侧秩检验。

    ### 没有验证的预测也保留

    预设最强对照为 {link("CUB",11974)} 的 B = 8、FP32 最小值。原先预测变慢，实测 r 为 0.786，加入保护仍为 0.805。B = 9 的四种浮点类型都没有改变静态指令，r 均为 1.000。损失集中在 FP16 与 FP64。

    反汇编显示 B = 8 的 FP16 和 FP32 都从 9 条静态 SHFL 变为 8 条 REDUX，但耗时方向相反。换回分支证明了路径的作用。仅靠这两项静态计数不能辨认执行瓶颈，也不能把差距全部归因于某一条指令。
    ""","warp warp_contrasts warp_build.py warp_report.py",kind="dense")

    def values(p):
        return [(m,*(fmt(cell(p,t,m)["ratio"],3) for t in ("f32","f16","bf16","f64")),
                 fmt(cell(p,"f16",m)["guard_ratio"],3),fmt(cell(p,"bf16",m)["guard_ratio"],3))
                for m in (3,4,5,6,7,8,9)]
    assert sum(yes(x,"confirmed_loss") for x in rows(W,pr=13406))==9
    assert sum(yes(x,"harm") for x in rows(W,pr=13406))==11
    b.add("mechanism","warp-history","后续修复也有自己的适用范围",f"""
    两张表都是驻留循环 128 次的 r。每张表在同一提交的父版本与合并版本间配对。两次改动间隔了其他提交，不能把两张表按元素相乘推算跨版本效果。末两列为输出保护对照。

    ### {link("CUB",11974,"首次扩大浮点归约支持　#11974")}

    {tab("每 Warp 行数|FP32|FP16|BF16|FP64|保护 FP16|保护 BF16",values(11974))}

    ### {link("CUB",13406,"调整批量调用者的选路　#13406")}

    {tab("每 Warp 行数|FP32|FP16|BF16|FP64|保护 FP16|保护 BF16",values(13406))}

    同样在 B = 8，后续改动使 FP16 缩短 36.2%，FP32 却多用 26.9%。FP64 与 B = 3、9 的对照没有改变。若只看原始两端，后一次改动有 11 项回归。加入保护后保留 9 项，含目标输入。FP16 在 B = 7 时连方向都不稳，BF16 在 B = 8 时降至阈值之下。

    这组实验支持按数据类型和批量接口复测。证据限于该文件和两类受控调用，不能推断其他库、GPU 或真实业务中的风险比例。
    ""","WARP.md warp_targets warp warp_contrasts",kind="dense")
