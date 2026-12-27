"""Hardware-independent checks for a change, the binary and its caller."""
from statistics import median
from book import IBM, fmt, link, one, pct, rows, tab, yes

TRT = "https://github.com/NVIDIA/TensorRT-LLM/blob/c7269ea93a473ed016904179d0592eba73a42d13/"
INT4 = "https://github.com/vllm-project/vllm/blob/90e88ab75632745c137647bf710d63997529fb89/"
CTRL = "controls_mechanism_summary"


def host(b):
    s=rows("host_summary")
    assert len(s)==432 and all(yes(x,"valid") and yes(x,"exact") and yes(x,"within_shape_limit") for x in s)
    table=[]
    for case,phase,base,arm,label in (
        ("routing","direct","old","new","直接调用"),
        ("routing","direct","old","probe","直接调用，插桩"),
        ("routing","direct","old","release","直接调用，定义 NDEBUG"),
        ("routing0","direct","old","new","直接调用，显式设为 0"),
        ("routing","graph","old","new","原版图重放"),
        ("routing","graph","old","release","定义 NDEBUG 后重放")):
        sub=rows("host_summary",case=case,phase=phase,baseline=base,arm=arm,prep="evict")
        assert len(sub)==12
        vals=[float(r["ratio"]) for r in sub]
        table.append((label,sum(yes(r,"gain") for r in sub),sum(yes(r,"harmed") for r in sub),
                      *(fmt(f(vals)) for f in (min,median,max))))
    b.add("mechanism","host","设备指令相同，为什么整次调用会变慢？",f"""
    在 A 中，{link('TRT',6818,'TensorRT‑LLM #6818')} 的专家路由在大尺寸上加速 1.76×，11 个其余输入中有 3 个确认回归。这项任务的主机包装在启动 GPU 计算后可能等待流完成。若主机要等到这一步才提交结束事件，两个事件之间也包含设备空等的时间。

    ### 换计时环境，重新测同一组参数

    {tab("以同一旧实现为分母|加速|回归|最小 R|中位 R|最大 R",table)}

    每行覆盖 12 个输入。R 为新耗时 ÷ 旧耗时的三进程中位数，再对 12 个值统计。两次确认都要通过区间判定。与 A 相比，这里每个进程内的输入固定，重用相同张量，穿插了多个对照。因而需要先确认默认路径能否重现方向，不要求两个试验检出的边界点完全相同。

    **原路径仍能重现问题。** 旧版与原任务在 8 个 token、3 个专家、选两个、FP16 时耗时分别约 30.72 与 41.98 μs。加上检查开关的探针后为 43.01 μs。保持探针和代码不变，定义 NDEBUG 后为 9.22 μs。同一组参数的 R 从约 1.37 变为 0.30。

    **两个不同的干预都能消除损失。** 在提取版显式设置 CUDA_LAUNCH_BLOCKING = 0，或改用图重放，均让原任务在所有输入上加速。第一种路径依赖提取版的特定检查条件。捕获图时，该检查关闭。所有路径上被比较的输出都完全相同。

    这是一项真实的调用耗时损失。定位到主机逻辑后，仍应保留 A 的观测，同时单列它对部署的含义。下一步要验证的是哪个二进制文件会真正付出这笔代价。
    ""","HOST.md CONTROLS.md host_summary host_runs controls.py",kind="dense")
    details=[]
    for i in (0,2,6,4,10,5):
        def get(phase):
            return one("host_summary",case="routing",index=i,baseline="probe",arm="release",phase=phase,prep="evict")
        d=get("direct")
        g=get("graph")
        details.append((d["name"].split("_e")[0][1:],d["name"].split("_k")[1].split("_")[0],
                        fmt(d["old_us"]),fmt(d["new_us"]),fmt(d["delta"],signed=True),fmt(g["delta"],signed=True)))
    probe=rows("host_summary",case="routing",baseline="probe",arm="release",phase="direct",prep="evict")
    assert all(yes(q,"gain") for q in probe)
    b.add("mechanism","host-scope","主机检查的代价约为 34 μs",f"""
    核对三个动态库的设备代码。原任务、含探针的原任务和定义 NDEBUG 的探针版本，各自的 49 个设备函数生成完全相同的 SASS 转储，摘要也一致。两个探针版本使用同一份编译单元。在未设置环境变量时直接比较它们，得到开关的配对差值。

    {tab("token 数|Top K|检查开 μs|检查关 μs|直接调用 Δ μs|图重放 Δ μs",details)}

    展示 12 个输入中的 6 个。首行有 3 个专家，其他各行为 72 个。在全部输入上，关掉检查后配对差值的中位数介于 −33.79 与 −32.77 μs。图重放中 12 个中位差值都为零。差值先在同一计时块内求，故不一定等于上面两列中位耗时相减。事件分辨率限制了对小差值的解释。

    ### 哪些结论可以带到上游

    [合并时的路由模块]({TRT}tensorrt_llm/_torch/modules/fused_moe/routing.py#L184-L206)会判断专家数和 Top K。12 个设置都满足这一尺寸条件。逐字提取[合并版检查函数]({TRT}cpp/include/tensorrt_llm/common/cudaUtils.h#L147-L202)和[发布任务的函数]({IBM}/src/swe_kernel_bench/entries/NVIDIA_TensorRT-LLM/6818/e0/target.py#L130-L181)，独立编译测试。前者的首次读取条件与后者相反，因此显式设置为 0 只在后者关闭这个检查。

    [构建脚本]({TRT}scripts/build_wheel.py#L876-L882)默认选择 Release。最小 CMake 工程把这项选择映射到含 NDEBUG 的配置。这和不触发检查的结果相符。我们没有验证发布包最终采用的全部选项，也没有直接测量其服务栈。

    **测试启示**　记录优化等级、调试宏和等待条件。小调用若出现接近固定的额外耗时，应先在相同构建与接口下核对同步点，再把回归归给设备计算。
    ""","HOST.md host_report.py host_summary results/host_binaries.csv results/host_guards.csv results/host_default.csv",kind="dense")


def moe(b):
    s=rows(CTRL,case="moe",baseline="old",arm="new")
    assert len(s)==84 and all(yes(x,"valid") for x in s)
    def pick(phase="graph_with_clear",prep="evict"):
        return {(int(r["m"]),int(r["n"]),int(r["k"])):r for r in s if r["phase"]==phase and
                r["prep"]==prep and r["index"]!="1"}
    def harms(rs):
        return [k for k in sorted(rs) if yes(rs[k],"harmed")]
    grid=pick()
    assert len(grid)==27 and len(harms(grid))==17
    assert harms(grid)==harms(pick("separate_reset"))==harms(pick(prep="repeat"))
    def cell(r):
        return fmt(r["ratio"])+(" ▼" if yes(r,"gain") else " ▲" if yes(r,"harmed") else "")
    comp=[]
    for m in (1,8,16):
        for n in (128,512,1024):
            cases=[grid[m,n,k] for k in (128,512,1024)]
            comp.append((m,n,*(cell(x) for x in cases)," / ".join(x["k_splits"] for x in cases)))
    b.add("mechanism","moe-clear","INT4 上投影的损失来自输出清零吗？",f"""
    {link('vLLM',13321)} 在少量 token 分到每个专家时选择 CUDA 实现。A 的提取版测量单个投影，原始回归输入中 M、N、K 分别为 1、128、128。我们固定 8 个专家、每个 token 选两个、FP16 激活与组大小 128 的非对称 INT4 权重，扩展到 27 组。所有输入都满足每个专家平均分配数不超过 6 的条件。

    {tab("token 数 M|输出宽 N|K = 128|K = 512|K = 1,024|三个 K 对应的分段数",comp)}

    单元格为两种实现都在图内清零时的 R，先触及 256 MiB 数据。▲ 表示确认回归，▼ 表示确认加速。最右列按三个输入宽度顺序列出 CUDA 分派的 K 维分段数。

    ### 计时范围改变，回归集合相同

    对同一批张量，分别把清零放在计时区间内、每次计算前单独重置并排除其耗时、保留清零但重复访问。**三种方式都确认了相同的 17 个回归点。** 初始输入 R 分别约为 1.38、1.42、1.42。计时是否包括清零不足以解释损失。

    当 K = 128 时，9 个设置全部回归。只把 K 改到 1,024，在 M = 1、N 为 128 或 512 时出现确认加速。这是整个分派路径的条件效应，分段、算术量和旧实现开销随之一起改变。27 个设置都通过任务容差，没有一个在所有轮次完全相等。

    这里清零是实验控制。[上游实现]({INT4}csrc/moe/moe_wna16.cu#L52-L59)本身也包含初始化。必须另查实际模块的量化分组和下投影是否允许这些输入。
    ""","CONTROLS.md INT4.md controls_mechanism_summary controls_mechanism_checks",kind="dense")


def precision(b):
    panels=[]
    for e in (0.,.032,.256,.512,1.024,2.048):
        a,h=(one("precision",study=s,shift=e) for s in ("cohort","history"))
        panels.append((fmt(e,3),a["dev"],a["retained_rows"],a["both"],h["dev"],h["retained_rows"],h["both"]))
    summary=[x for x in rows("precision",shift=0.) if x["study"]!="new"]
    assert sum(int(x["n"]) for x in summary)==230640
    assert all(x["n"]==x["aligned"] and x["snap_flips"]=="0" for x in summary)
    harm=rows("precision_prs",old_loss=1,primary=1)
    assert len(harm)==8
    b.add("changes","precision","离判定边界还有多少微秒？",f"""
    在 A 到 D 的 106 个完整比较中，1,240 个输入各有三轮、每轮 31 对读数。230,640 个事件时长都接近 1.024 μs 的整数倍，最短为 7.168 μs。把读数对齐到这个间距，用整数乘法检查门槛，开发放行、报警与回归判定均未改变。这是本机的观测结果，不能当作硬件的误差界。

    ### 把每个时长都向最不利方向移动

    {tab("偏移 μs|A 放行|A 输入|A 改动|B 放行|B 输入|B 改动",panels)}

    每个新、旧时长都可偏移表中数值。**放行**列要求开发输入的新实现变慢、旧实现变快后仍达到 1.10×。**输入**列固定原放行名单，让表外输入的新实现变快、旧实现变慢，两轮下界仍须超过 1.20。**改动**列要求同时保住放行与至少一个回归。B 仅限 26 个完整比较。以上数量是确定的保留下限，不能解读为发生概率。

    ### 一个较小的绝对偏移就能改变个别标签

    vLLM #13321 的回归输入需要特别说明。确认时增加约 4 μs，考虑基线长度后，即使每个时长只向有利于新版的方向移动 **0.1862 μs**，下界也可能不再超过 1.20。另测的 27 组投影可以检查这一现象是否只发生在这个点上。

    对 A 中其余五项改动，让表外损失跌出门槛所需的最小偏移分别约为 1.30、1.77、4.93、70.10 与 119.62 μs。若同时动摇开发门槛，前三项的界限不变。后两项中，GroupNorm 先在约 47.49 μs 时失去放行保证。

    测量波动也可能掩盖损失。若允许偏移 1.024 μs 并把所有读数推向更容易看到反转的方向，A 有 14 个改动可能同时通过两道门槛。这个极端上界不能作为新增发现。
    ""","PRECISION.md precision precision_prs precision_cells test_precision.py",kind="dense")


def tail(b):
    pr=one("prs",pr=4733)
    src="https://github.com/flashinfer-ai/flashinfer/blob/9caa4488a485bb34ac05a065b694b28ca21b2b4e/include/flashinfer/activation.cuh#L29-L61"
    data=rows(CTRL,case="tail")
    assert len(data)==1464 and all(yes(x,"valid") and yes(x,"exact") for x in data)
    def pick(a,c,mode="evict"):
        s=[x for x in data if x["baseline"]==a and x["arm"]==c and x["prep"]==mode]
        assert len(s)==61
        return {(int(x["t"]),int(x["h"])):x for x in s}
    assert not yes(pr,"admit")
    a=pick("old","new")
    b2=pick("old_trim","new_trim")
    c=pick("new","new_trim")
    sub=[x for x in c.values() if int(x["new_tail"])]
    assert len(sub)==40 and all(float(x["ratio"])==1. for x in c.values() if not int(x["new_tail"]))
    assert sum(yes(x,"gain") for x in sub)==3
    show=[]
    for k in sorted(a):
        if yes(a[k],"harmed") or yes(b2[k],"harmed"):
            show.append((*k,a[k]["old_tail"],a[k]["new_tail"],
                         *(fmt(x[k]["ratio"],3)+(" †" if yes(x[k],"harmed") else "")
                           for x in (a,b2)),pct(c[k]["ratio"])))
    assert len(show)==7
    assert not any(yes(x,"harmed") for x in pick("old","new","repeat").values())
    assert all(float(x["ratio"])==1 for mode in ("evict","repeat")
               for x in pick("cap","new",mode).values())
    b.add("mechanism","tail","重复计算能解释所有小批量损失吗？",f"""
    {link("FI",4733)} 将激活融合的线程上限从 1,024 降至 256，并添加启动约束。开发输入仅加速 {fmt(pr['dev_gain'],3)}×，没有进入主样本的收益组。这里扩展 61 种 FP16 形状，单独考察 SiLU 与逐元素乘法。

    ### 先计算每行会多做多少工作

    在[合并后的两个循环]({src})中，向量循环已覆盖所有 8 的倍数宽度 d。标量循环仍重复处理 d 除以 8 倍线程数的余数。取小于等于上限的最大所需线程数。d = 8,184 时，尾段从 0 变为 2,040 个元素。d = 8,192 时，两者都没有尾段。

    {tab("行数|宽度|旧尾段|新尾段|原始比|均删尾段|新版删尾段",show)}

    列出两种比较中至少一次损失获确认的全部输入。原始比与均删尾段均为新 / 旧，† 表示两轮确认下界均高于 1.20。末列固定新版，只移除标量循环。点估计为三轮中位数。

    **只能解释部分开销。** 扫过 256 MiB 后，删去新版尾段在没有尾段的 21 项中比值都为 1，有尾段的 40 项中位数为 {fmt(median(float(x["ratio"]) for x in sub),3)}，其中 3 项确认加速超过 1.10×。两端同时删除后，超过 20% 的由 5 项变成另 2 项。旧版也会变快，分母不能忽略。

    紧邻重放时，原始比较没有确认损失。固定 256 线程上限，另加启动约束的配对中位比均为 1。各路径输出实测精确相同，但这不能保证重叠写入语义。上游有[后续修改](https://github.com/flashinfer-ai/flashinfer/pull/5013)，此处只研究历史改动。
    ""","prs CONTROLS.md control_build.py controls_mechanism_summary",kind="dense")
