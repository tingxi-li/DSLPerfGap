"""Early exits and program-level reductions."""
from statistics import median
from book import link, rows, one, fmt, tab, yes, pct

SRC="https://github.com/flagos-ai/FlagGems/blob/cf7f57a453a7c0187b9939a2824d209cc9b1c1b3/src/flag_gems/ops/any.py#L150-L254"
T="logic_mechanism_summary"
CASES={"first":"全部首行","dense":"每行均真","middle":"中间行","last":"全部末行",
       "random":"随机行","zero":"没有真值","packed":"晚命中集中","dispersed":"晚命中分散"}


def experiment(b):
    table=[]
    for width in (1,32,128,256):
        data=[]
        for p in (12859,12858):
            s=rows(T,pr=p,inner_width=width,arm="new",baseline="old",prep="evict")
            assert len(s)==32 and all(yes(q,"valid") for q in s)
            ratios=[float(r["ratio"]) for r in s]
            data.extend([sum(yes(q,"gain") for q in s),sum(yes(q,"harmed") for q in s),
                         fmt(min(ratios),3)+" – "+fmt(max(ratios),3)])
        table.append((width,*data))
    b.add("mechanism","any","真值在第几行，能决定改动是快是慢",f"""
    {link("FG",12859)} 改写了布尔归约 ANY。历史组的开发输入加速 2.73×，另有 3 项确认回归。测试者可能覆盖了长度和布局，却在每个输入中都很早遇到真值。怎样让输入值本身成为受控变量？

    ### 让每个输出列只包含一个真值

    输入按外层、归约长度、内层排列。外层乘内层始终为 2,048。归约长度分别是 4,096、8,192、8,193、16,384。让每列的真值出现在首行、中间行、末行或随机行，另测两种混合位置、全真和全假。前六种布局的真值数量和输出完全一致。

    {tab("内层|ANY 快|慢|新 / 旧范围|ALL 快|慢|新 / 旧范围",table)}

    每格基于 32 项。快要求两轮上界都低于 1 / 1.10，慢要求下界均高于 1.20。范围使用三轮配对比中位数。主列在调用前扫过 256 MiB。对照 {link("FG",12858)} 计算 ALL，输入逻辑取反。两项来自相邻提交，不能算作两个独立项目。

    **128 项中，ANY 的 48 次回归全部落在内层为 128 或 256 的输入上。** 每个这样的形状都有两种输入明显加速，真值都在首行或每行均真。其余六种输入全部变慢。紧邻重放也得到相同分类。ALL 在两种计时准备下都没有回归。全部 3,072 次布尔输出检查通过。

    ### 为什么同样的布局对 ANY 更重要？

    [新版的通用路径]({SRC})每个程序最多处理 128 列。要等一个程序内的所有有效列都找到真值，才能提前结束。只要有一列迟迟找不到真值，同组仍会继续循环。短末轴另有整行路径，不执行这段提前结束判断。
    ""","DISTRIBUTION.md logic.py logic_mechanism_summary logic_mechanism_checks prs",kind="dense")

    data=[]
    def sub(pat,pr=12859,arm="new",prep="evict"):
        return one(T,pr=pr,inner_width=128,length=16384,arm=arm,baseline="old",prep=prep,pattern=pat)
    for k,name in CASES.items():
        o=sub(k)
        data.append((name,o["any_steps"],fmt(o["old_us"],1),fmt(o["new_us"],1),
                     fmt(sub(k,arm="nobreak")["new_us"],1),fmt(sub(k,arm="unmasked")["new_us"],1),
                     fmt(sub(k,12858)["new_us"],1)))
    assert len({entry[2] for entry in data})==1
    b.add("mechanism","any-control","拿掉提前退出，首行与末行的差异还在吗？",f"""
    固定 FP16 张量 16 × 16,384 × 128，沿第二维归约。16 个程序分别处理 128 列，每轮扫 16 行。第一项干预只去掉提前结束条件，让已经命中的列继续屏蔽读取。第二项再取消这层掩码。输入、参数和其余源码不变。

    {tab("命中位置|总轮次|旧版|新版|不退出|再去掩码|ALL 新版",data)}

    表内时间为 μs，总轮次是按新版源码和命中位置推算的循环次数之和。最后一列是独立的互补输入控制。表中的中位数分别计算，不能代替配对判定。

    **提前退出解释了首行收益。** 首行命中时，取消提前退出后从 9.2 变为 1,295.4 μs，继续取消掩码后为 1,663.0 μs。末行命中时，两个干预反而都降低了延迟。两处都改后，八种分布的中位耗时最多相差约 2 μs，但仍是旧版的 2.7 倍。可见这两处判断只能解释部分损失。

    ### 总轮次锐减，没有带来成比例的节省

    令八分之一的列在末行命中。集中到最后两组时总轮次 2,062，每八列分散一个时为 16,384。两者都至少有一个程序要做满 1,024 轮。扫过缓冲区时，集中布局反而稍慢。紧邻重放时两者为 1,788 与 2,003 μs，顺序改变。总工作量和可同时执行的工作都需要检查，不能把推算次数当作实测执行时间。
    ""","logic.py logic_mechanism_summary logic_mechanism_runs PARALLEL.md",kind="dense")
