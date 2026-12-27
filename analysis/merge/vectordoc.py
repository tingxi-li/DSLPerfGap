"""Read widths, memory alignment and the missing shortcut in one extraction."""
from book import fmt,one,rows,tab,yes,link,IBM

KINDS=("fp32","fp16","bf16")


def original(b):
    x=rows("vector_effects")
    assert len(x)==190 and all(yes(r,"aa") for r in x)
    width=[]
    for n in (1024,4096):
        for d in KINDS:
            r=one("vector_effects",t=4096,h=n,prep="evict",phase="graph",symmetric=1,dtype=d)
            width.append((d.upper(),n,*[fmt(r[k],3) for k in
                          ("old_us","new_us","v1_ratio","v4_ratio","v8_ratio","new_ratio")]))
    counts=[]
    for d in KINDS:
        result=[]
        for a in ("new","v8","v4","v1"):
            y=one("vector_counts",phase="graph",prep="evict",dtype=d,arm=a)
            result.append(f'{y["loss"]} / {y["gain"]}')
        u=one("vector_counts",phase="graph",prep="repeat",dtype=d,arm="new")
        counts.append((d.upper(),u["n"],*result,f'{u["loss"]} / {u["gain"]}'))
    src=IBM.replace("/tree/","/blob/")+"/src/swe_kernel_bench/entries/vllm-project_vllm/20331/e0"
    b.add("mechanism","vread","每次读取 16 个元素，何时比标量慢？",f"""
    {link("vLLM",20331)} 的[提取版]({src}/target.py#L122-L175)先按行归约求缩放系数，再写 INT8。第二次遍历均按 16 个元素分组。第一次遍历从逐元素读取改为每组 W=16。只改归约读取模板，把 W 设为 1、4、8。W=1 仍使用新模板。线程数和其他计算不变。

    {tab("激活|列数 H|旧 μs|新 μs|W=1|W=4|W=8|W=16",width)}

    上表固定 4096 行、对称量化、首地址对齐。右四列是相对旧版的耗时比。每一行共享输入。FP32 时新方案在两个宽度上都慢三成以上，半精度则更快。三个精度各用自己的输入，下文另有跨精度同值对照。

    ### 在整个干预网格中检查

    {tab("精度|输入数|W=16|W=8|W=4|W=1|重复 · 16",counts)}

    每格为 **确认回归 / 确认加速** 的输入数。前四列使用清缓存准备，末列紧接同一调用。79 项含 17 个列宽、不同的行数和量化模式。另有 16 项配对位移，见下页。每个设置使用三轮独立进程，31 个配对计时块。因位移预检，编号 0 的有效轮在 1 和 2 后重跑。全部保留项通过 A/A 检查，量化值、缩放和适用的零点与旧端逐值相同。

    **对照结果。** 清缓存后，FP32 的 15 个回归在 W=4 或 8 时，两轮区间上端全降到 1.20 以下。连续调用的 20 个回归也满足。相同写回代码下，改变归约读取就能改变判断。在本组挑选的输入上不能推导通用的最佳向量宽度。
    ""","CONTROLS.md VECTOR.md vector_effects vector_counts controls_mechanism_checks",kind="dense")

    cases=[]
    for d in ("fp32","fp16"):
        for h in (1024,4096):
            for z in (1,0):
                base=dict(t=4096,h=h,dtype=d,symmetric=z,phase="matched_output",prep="evict")
                vals=[one("vector_effects",**base,offset=k) for k in (0,1)]
                cases.append((d.upper(),h,"对称" if z else "带零点",
                             *[fmt(q[a+"_ratio"],3) for a in ("new","v8","v4") for q in vals]))
    assert sum(int(q["v8_harmed"]) for q in rows("vector_effects",dtype="fp32",phase="matched_output",
                                               prep="evict"))==2
    b.add("mechanism","valign","移动一个元素，如何设计有效的地址对照？",f"""
    最初只移动输入，独立分配输出。在一次图捕获预热附近遇到地址未对齐错误。旧版和新版的[写回路径]({src}/source.py#L55-L91)都根据输入指针计算标量前缀。输入偏 1 个元素时先处理 15 个，再做向量存储。若 INT8 输出原本对齐，其新起点就会偏 15 字节。

    **处理。** 保留失败进程，排除这 8 个不支持的单边位移。旧、新及干预实现均预分配输出，改为输入、输出同时移动相同元素数，启动前检查地址余数。对照中两侧位移均为 0 或均为 1，输入值逐项一致。清缓存、4096 行。

    {tab("激活|列数|模式|16 · 0|16 · 1|8 · 0|8 · 1|4 · 0|4 · 1",cases,"rrlrrrrrr")}

    表头为 W 和位移。分母始终是同一位移下的旧代码。FP32 在 W=16 的 8 项全回归，W=8 仍有两项确认回归，都在列宽 1024、位移 1。两端地址共同改变，不能将变化全归于输入读取。也没有证据表明这项对齐要求由该 PR 引入。

    ### 参与读取的线程数能解释多少

    每行 256 个线程。当 H=1024 且首地址对齐时，W=16 只给其中 64 个分配读取任务，W=4 则为 256 个。H=4096 时两者都用上 256 个线程，FP32 的耗时比仍从 1.343 降到 0.981。两个版本在对称 FP32 下静态寄存器数均为 32。仅凭线程数或寄存器分配都解释不全。未采集动态硬件计数。
    ""","ALIGNMENT.md VECTOR.md vector_threads vector_effects results/int8_cubin.csv",kind="dense")
