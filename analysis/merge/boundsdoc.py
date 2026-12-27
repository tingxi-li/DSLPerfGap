"""Document an ex-post, source-verified pair of PyTorch launch-limit edits."""
from collections import Counter
from statistics import median
from book import EXP,TABLES,fmt,load,one,rows,tab,yes,figure

P="bounds_"
PL="proposals_"
M="mechanism"
STAGES={"cold":"单次","repeat":"紧邻"}
PR1="https://github.com/pytorch/pytorch/pull/60314"
PR2="https://github.com/pytorch/pytorch/pull/63431"


def method(b):
    machine=load(EXP/"results/bounds_machine.csv")
    stats={(t["arm"],int(t["precision"]),int(t["dimension"])):t for t in machine if t["kernel"]=="selection"}
    assert len(stats)==16
    def props(z):
        return [z[k] for k in ("registers","stack","spill_stores","spill_loads")]
    data=[]
    for p,rank in ((32,2),(32,1),(16,2),(16,1)):
        u,v,x,y=(stats[a,p,rank] for a in ("prior","landed","before_revert","reverted"))
        assert props(u)==props(y) and props(v)==props(x)
        for t,n in ((u,1024),(v,512)):
            data.append((f"FP{p}","多行" if rank==2 else "单行",n,*props(t),t["words"]))
    b.add(M,"bounds-method","让一个线程块变小，真的能解决溢出问题吗？",f"""
    [PyTorch #60314]({PR1}) 将 TopK 每块最大线程数从 1,024 减到 512，[#63431]({PR2}) 又将其改回。两份算子差异各只有两处常量。一处指定编译时的最大块大小，改变编译器生成的代码。另一处限制实际启动线程数。对两次落地分别与其第一父提交配对，四版共用本机编译环境。

    {tab("类型|专门化|上限|寄存器|栈 B|溢出写 B|溢出读 B|64 位字",data)}

    表中为第一次改动在 sm_80 上的静态编译结果。回退前后也有相同的寄存器、栈和溢出变化。**FP32 的溢出记录消失，FP16 原先便没有。** 这些数不测量动态访存，也无法单独解释一次前向的快慢。

    额外对照只给原二进制加上 512 的运行时限制。这个对照只改变启动方式。再从它切到合入二进制时，实际块大小相同，观察到的是声明变化带来的整体代码差异。
    ""","BOUNDS.md bounds_sources.csv results/bounds_builds.csv results/bounds_machine.csv",kind="dense")


LABELS={"gain":"快","loss":"慢","other":"其余","unstable":"漂移"}


def public(b):
    def reported(pr,i,mode="cold",edge=60314):
        return one(P+"reported",source=pr,edge=edge,phase=mode,external=i,main=1)
    def both(t):
        return fmt(t["ratio"])+" "+LABELS[t["label"]]
    results=[]
    for pr,count in ((60314,8),(63431,4)):
        for i in range(1,count+1):
            t=reported(pr,i)
            results.append((("初测 " if pr==60314 else "后报 ")+str(i),t["shape"].replace("x","×"),t["k"],
                            fmt(t["reported_ratio"]),both(t),both(reported(pr,i,"repeat")),
                            both(reported(pr,i,edge=63431))))
    a=one(P+"totals",edge=60314,scope="original",phase="cold",contrast="total")
    p=one(P+"totals",edge=60314,scope="field",phase="cold",contrast="total")
    b.add(M,"bounds-field","一项已落地的优化，为什么后来被改回？",f"""
    [原作者的 Titan V 表格]({PR1}) 有六个加速和两个减速。[后续报告]({PR2}) 用另一组输入发现退化。下表按 512 版耗时除以 1,024 版耗时，超过 1 为变慢。最右列也按这个方向计算，在回退时点重新取相邻代码做对照。

    {tab("输入|张量形状|k|公开|A100 单次|紧邻|回退时点",results)}

    初测未指定精度和排序，主列假设 FP32、末轴、最大值、有序，单次确认 {a["gain"]} 项加速。后报沿用原脚本的参数，单次确认 {p["loss"]} 项回归。后报的公开值来自历史容器的时间差。A100 全部使用同一套编译工具，只改代码。

    慢要求两次复测对两个原版的配对下界都超过 1.20。快要求上界都低于 1 / 1.10。两种标准都未达到的稳定点记为其余。此例按已知回归选取，两次提交共用一个历史事件，均不加入抽样分母。
    ""","BOUNDS.md bounds_evidence.csv bounds_reported bounds_totals",kind="dense")


def checks(b):
    result=[]
    for dt in (32,16):
        for order,label in ((1,"有序"),(0,"无序")):
            for p,mode in STAGES.items():
                items=rows(P+"reported",phase=p,source=60314,dtype=dt,ordered=order,edge=60314)
                assert len(items)==8
                counts=Counter(t["label"] for t in items)
                result.append((dt,label,mode,sum(yes(t,"same_sign") for t in items),counts["gain"],
                               counts["loss"],fmt(min(float(t["ratio"]) for t in items)),
                               fmt(max(float(t["ratio"]) for t in items))))
    b.add(M,"bounds-reconstruction","公开配置有缺项，换个假设还成立吗？",f"""
    [原始截图]({PR1}) 的八个形状都给出 k = 32，但未完整记录精度、返回顺序和输入值。保留最后一维取最大值，在 A100 上交叉测试四种解释。每行都含相同的八个形状。

    {tab("精度|排序|方式|方向相同|快|慢|最低比|最高比",result)}

    “方向相同”比较点估计相对 1 的符号，不要求跨过 1.20 或 1 / 1.10。另两列要求两个复测进程与两份旧版对照的区间同时过线。所有时间比均为 512 版除以 1,024 版，点估计为两次复测各自的配对比值中位数的均值。

    单次先写入 256 MiB，紧邻先跑一遍同一个图。各版本共用同一次生成的输入，GPU 事件只覆盖设备图执行。三次独立进程使用不同的输入和测量顺序。每种条件各有 31 轮配对。这些重放不能补全原作者没有报告的环境。
    ""","BOUNDS.md bounds_reported bounds_checks bounds_evidence.csv",kind="dense")


def field(b):
    cases=[]
    for i in range(1,5):
        for p in (60314,63431):
            t=one(P+"reported",source=63431,main=1,external=i,edge=p,phase="cold")
            cases.append((i,p,t["dtype"],fmt(t["old_us"],1),fmt(t["new_us"],1),
                          *[fmt(t[prefix+"ratio"])+" "+LABELS[t[prefix+"label"]]
                            for prefix in ("launch_","declaration_","")],LABELS[t["strict"]]))
    b.add(M,"bounds-decomposition","同一输入上，减少实际线程和改变声明各花多少？",f"""
    对[后报的四个配置]({PR2})做两步干预。单次计时。每项以该次提交的相邻版本为对照。前两项时间单位为 µs，其余是时间比。两个 PR 共用相同的四组输入。

    {tab("输入|时点|位|1,024|512|仅启动|再改声明|两项合计|同时界",cases)}

    1. **仅启动**　在 1,024 的同一二进制中把每块线程数限制在 512，除以原始运行时间。
    2. **再改声明**　保持实际线程数为 512，比较两个编译结果。该列使用上一步的单个匹配对照。
    3. **两项合计**　直接比较两份上游代码。配对中位数无需等于前两列相乘。最后一列复查总变化，使用同时顺序界。

    输入 1 和 3 都在 201,600 个数中选取并排序前 2,000 个，独立行数分别为 60 和 5。输入 2 在 120,000 个数中选取 12,000 个，输入 4 在 10,000 个数中选取 1,000 个，均无须排序。
    ""","BOUNDS.md bounds_reported bounds_runs",kind="dense")


def equal_volume(b):
    table=[]
    for power in range(8,21):
        n=2**power
        vals=[]
        for k in (32,n//8):
            for dt in (16,32):
                t=one(P+"cases",part="volume",edge=60314,dtype=dt,n=n,k=k,phase="cold")
                assert int(t["count"])==2**22 and t["ordered"]=="0"
                vals.append(fmt(t["ratio"])+" "+LABELS[t["label"]])
        table.append((f"{2**22//n:,}",f"{n:,}",*vals))
    b.add(M,"bounds-volume","固定所有数值，只把同一段内存切成不同的行",f"""
    保持 4,194,304 个输入元素及它们的顺序不变。每次都沿最后一维做无序 TopK。前两列时间比固定每行取 32 个，后两列固定总输出为 524,288 个。列标题 H 为 FP16，F 为 FP32。

    {tab("行数|行宽|32 · H|32 · F|1/8 · H|1/8 · F",table)}

    同一精度、同一次复测中用扁平张量的哈希验证输入相同。第一行两种取法重合，只计一次。单次时间比衡量 #60314 的合入版相对于父版本。这里改变行数也改变行宽，分解两者还要看固定一维的测试。
    ""","BOUNDS.md bounds_checks bounds_cases bounds_grid.csv",kind="dense")


def total_grid(b):
    summary=[]
    for phase,mode in STAGES.items():
        for k,label in (("total","完整改动"),("launch","仅启动"),("declaration","再改声明")):
            u=one(P+"totals",phase=phase,contrast=k,edge=60314,scope="all")
            summary.append((mode,label,*[u[t] for t in ("gain","loss","strict_loss","loss2us","strict2us","unstable")]))
    counts=rows(P+"agreement",scope="all",phase="cold",contrast="total")
    paired=sum(int(t["n"]) for t in counts if t["first"]==t["second"]=="loss")
    flips=sum(int(t["n"]) for t in counts if {t["first"],t["second"]}=={"loss","gain"})
    assert sum(int(t["n"]) for t in counts)==372
    verified=rows(P+"checks")
    assert len(verified)==3*372
    b.add(M,"bounds-grid","完整的 372 个输入里，有多少同时通过更严的检查？",f"""
    第一次提交的两种调用方式分别汇总。完整改动同时包含启动和声明。慢指确认超过 20%，同时列做多重比较校正，绝对列另要求配对增时的下界超过 2 µs，“双限”要求两者兼具。

    {tab("方式|对照|快|慢|同时|绝对|双限|漂移",summary)}

    - 同时界覆盖 372 个输入、2 种调用方式、2 次代码改动、2 次复测、5 个分子和对照配对及 3 个端点。31 轮中使用第 3 和倒数第 3 个顺序统计量。它仍依赖同一进程中块间的独立假设。
    - 对第二次代码改动，依旧用 512 版除以 1,024 版。单次有 {paired} 个输入在前后两组源代码上都确认回归，{flips} 个输入在两次比较间由慢变快或由快变慢。
    - 三轮共 {len(verified):,} 个输入实例。各版本输出与完整排序一致，索引均不重复、指向正确值且在界内。对无序调用先重排分数再检查。分数并列时允许不同的合法索引。

    输入由公开配置、排序与精度交叉、形状扫描和固定体积对照组成。各项给出实验覆盖量，不能当作日常任务的发生率。
    ""","BOUNDS.md bounds_totals bounds_agreement bounds_checks",kind="dense")


def section(b):
    if not (TABLES/(P+"cases.csv")).is_file():
        return
    public(b)
    checks(b)
    method(b)
    field(b)
    illustration(b)
    equal_volume(b)
    total_grid(b)
    if (TABLES/'residency_cases.csv').exists():
        resource(b)
    if (TABLES/'proposals_summary.csv').exists():
        proposals(b)
        proposal_launch(b)
        proposal_impact(b)


def illustration(b):
    example=[one(P+"cases",part="volume",edge=60314,phase="cold",dtype=32,n=n,k=n//8) for n in (1024,65536)]
    assert [t["strict"] for t in example]==["gain","loss"]
    assert [t["launch_label"] for t in example]==["gain","loss"]
    a,z=example
    q=rows(P+"cases",edge=60314,phase="cold",label="loss")
    assert len(q)==68 and sum(t["launch_label"]=="loss" for t in q)==66
    b.add(M,"bounds-figure","原表更快，后来更慢，两者可以同时成立",f"""
    {figure("topk-limits","公开测量与本机重放、分步干预和固定输入输出元素总数后的时间比")}

    **A　逐行复现。** 上方八个原始基准，下方四个后来报告的慢例。蓝方块为公开时间比，绿点为 A100 配对复测。虚线为 1.20。最后一行的点估计为 1.217，区间包络下界为 1.195，不能确认超过门槛。

    **B　拆开两处改动。** 菱形只减少实际线程数，绿点则固定实际线程数、只切换二进制。完整网格有 68 个单次回归点，其中 66 个仅改启动规模也确认回归。

    **C　同量反转。** FP32，输入和输出的元素数都固定，输入值和顺序也不变。4,096 行、行宽 1,024 时耗时下降 {fmt((1-float(a["ratio"]))*100,1)}%。64 行、行宽 65,536 时增加 {fmt((float(z["ratio"])-1)*100,1)}%。两点单独限制线程数也有相同方向。每行取 1/8，实际 k 随行宽一起变化。
    ""","BOUNDS.md bounds_reported bounds_cases bounds_checks",kind="dense")


RES="residency_"
RS={"total":"两个改动一起","launch":"仅限启动规模","declaration":"仅换声明，0 B",
    "restrict":"旧版 D+1 / D","below":"旧版 D−1 / D","placebo":"新版 D+1 / D",
    "before":"新 / 旧，同为 D","after":"新 / 旧，同为 D+1"}
CODES={"gain":"快","loss":"慢","bounded":"界内","unresolved":"待定","unstable":"漂移","invalid":"无效"}


def delta(t,key="ratio",n=1):
    return fmt(100*(float(t[key])-1),n,signed=True)


def resource(b):
    checks=rows(RES+"checks")
    assert len(checks)==864 and all((t["cutoff"],t["static"],t["device_sm"])==("40832","128","108") for t in checks)
    a={t["contrast"]:t for t in rows(RES+"cases",phase="cold",primary=1)}
    assert set(a)==set(RS)
    table=[]
    for key,title in RS.items():
        v=a[key]
        table.append((title,v["active0"]+"→"+v["active1"],*[fmt(v[k],1) for k in ("old_us","new_us")],
                      *[delta(v,k) for k in ("ratio","lo","hi")],CODES[v["label"]],CODES[v["strict"]]))
    b.add(M,"resource","固定 512 个线程，单独改变资源上限",f"""
    在前面数据中，432 行、行宽 32,768、FP32 有序 k=32 的声明效应约 25%，未通过同时界。另用三组新输入复测该点。把父版限制在 512 线程，此时静态分配为每线程 32 个寄存器，合入版为 40 个。A100 有 108 个 SM。

    使用[驱动查询](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__OCCUPANCY.html)找边界，把额外预留而不访问的动态共享内存设为 D = 40,832 字节。再加一字节，父版每个 SM 可同时驻留的块数上限从 4 降到 3。合入版两次都是 3。通过[图节点](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html)改变预留量，核对函数、全部 10 个参数的字节和输出。

    {tab("单次对照|上限|基准 µs|处理 µs|Δ%|下界|上界|判断|严",table)}

    首两行的基准用 1,024 个线程，其余全用 512。界内要求四个区间都在 ±5% 内。严列校正 288 个输入、2 种计时、8 个对照、两轮复测、两份分母和三类端点。驱动提供静态上限，不能推断实际驻留数量。
    ""","RESIDENCY.md residency_driver.py residency_checks residency_cases residency_runs",kind="dense")
    b.add(M,"resource-figure","跨过资源门槛，多一字节的代价",f"""
    {figure("topk-resource","同一调度规模下，增加一字节预留、两个负对照与邻近行数之间的差异")}

    **A　预定主例。** 蓝色比较不同的二进制，橙色只在同一个父版二进制上增大预留。两行绿色分别在门槛下方减少一字节，或在新版增加一字节。点为两进程中位数均值，线为两轮、两份分母的配对区间包络。

    **B　改变行数。** 保持已有行的数值不变。一个块处理一行，若用 3 和 4 乘 108 个 SM 得到理想单轮容量，则 325 到 432 行只在较低上限下多出一轮。行次按离散测试点等距排列，橙色数字为时间比。

    **单次主例中，增加一字节让父版多用 27.5%，同时下界仍高于 20%。** 两版上限都降至 3 后，时间差约 −2.6%，区间没有完全落入 ±5%。预留量还可以改变缓存分配和调度，无法归结为寄存器数量的单一作用。
    ""","RESIDENCY.md residency_cases residency_edges residency_grid.csv",kind="dense")

    q=[]
    for phase in STAGES:
        for extra,caption in ((1,"多一轮或以上"),(0,"轮数相同")):
            t=one(RES+"totals",subset="all",phase=phase,extra=extra)
            q.append((STAGES[phase],caption,*[t[k] for k in ("n","confirmed","transition","neutral","crossing","joint","strict_joint")]))
    panel=[]
    for dt in (16,32):
        for n in (4096,32768):
            for m in (1,0):
                v=one(RES+"totals",phase="cold",subset=f"p{dt}n{n}",extra=m)
                panel.append((f"FP{dt}",f"{n:,}","多" if m else "同",v["n"],delta(v,"declaration"),
                              delta(v,"restrict"),delta(v,"after"),v["crossing"],v["joint"]))
    b.add(M,"resource-scope","这个效应还能在哪些行数出现？",f"""
    对行数除以 324 和 432 后分别向上取整。前者更大时标为“多”，相同时标为“同”。这是按静态容量分组，未观察调度轮数。

    {tab("计时|理想轮数|输入|声明慢|加慢|双控|跨界|联合|严",q)}

    声明慢为无预留时只换声明确认回归。加慢为父版 D 到 D+1 确认回归。双控表示两个负对照都在 ±5% 内，跨界要求加慢和双控。联合另需无预留及同为 D 时换声明都回归，且 D+1 时新旧在 ±5% 以内。严指同时校正后仍满足联合条件。

    {tab("单次|宽度|轮|输入|声明 %|加字节 %|同 3 块 %|跨界|联合",panel)}

    百分比取中位数。“同 3 块”比较同为 D+1 时的差异。两种测法的 6 个跨界效应都在 FP32、宽 32,768 的 378、431 和 432 行，含两种排序设置。**没有输入满足全部联合条件。** 同进程输入共享前缀。
    ""","residency_paired residency_totals residency_cases",kind="dense")


MODELS={"faster":"Faster","mobile":"Mobile","mask":"Mask"}
ORDERS={"short":"32","default":"默认","long":"2,000"}
STEPS={"level":"单层","selector":"选择器","detector":"整模"}
ARM={"new":"合入版","cap":"仅限启动","first":"仅第一层","rest":"其余层","native":"原生"}


def proposals(b):
    imgs=rows(PL+"images")
    level=rows(PL+"levels")
    assert len(imgs)==648 and len(level)==2808
    assert len({t["image_id"] for t in imgs})==36
    def n(s,flag):
        return sum(yes(t,flag) for t in s)
    matching=[]
    for mode in ("fp32","amp"):
        selected=[t for t in imgs if t["mode"]==mode]
        assert {t["precision"] for t in selected}==({"32"} if mode=="fp32" else {"16"})
        for k in ("new","cap","first","rest","native"):
            x,y=f"indices_{k}",f"exact_{k}"
            agree=sum(yes(t,x) and yes(t,y) for t in selected)
            matching.append((mode.upper(),ARM[k],len(selected),n(selected,x),n(selected,y),agree,
                             n(selected,"native_"+k)))
    b.add("models","proposals","把历史 TopK 放入真实候选框选择",f"""
    在三个 Torchvision 检测器中逐层替换 RPN 的 TopK。每张图分别保留模型默认上限、最多 32 和最多 2,000 个提议。分层大小不足时沿用原逻辑。只在同一上限内比较。计时输入为同一组 36 张 COCO 图片，和 NMS 实验复用图像。这里不改 NMS。

    {tab("模式|范围|比较|索引|预测|两者|同原生",matching)}

    前三项相同数均对历史父版计算，末列检查与当前原生实现的最终预测是否相同。含 AMP 的 TopK 实际使用 FP16。完整比较要求选出的索引和最终预测在三个进程的全部图片上一致，包括框、标签、概率和适用时的掩码。任一不符不进入整模判断。

    共有 {n(level,"ties"):,} 次查找到第 k 名与下一项同分，{len(level)-n(level,"same_native"):,} 次历史父版与原生实现返回的索引不全相同。未强行修改同分顺序。合并版与历史父版的候选索引及最终输出在 648 次比较中均相同。当前原生版只在 7 个设置通过所有检查，不能直接代替历史父版。上游没有披露受影响的模型。
    ""","PROPOSALS.md NMS_MODELS.md proposals_images proposals_levels proposal_check.py",kind="dense")
    data=[]
    for s,p,arms in (("level","cold",("new","cap")),("level","repeat",("new","cap")),
                     ("selector","cold",("new","cap")),("selector","repeat",("new","cap")),
                     ("detector","wall",("new","first","rest","cap","native"))):
        for a in arms:
            t=one(PL+"totals",scope=s,phase=p,margin=1,arm=a,base="old")
            label=STEPS[s]+STAGES.get(p,"")
            data.append((label,ARM[a],t["n"],*[t[x] for x in ("loss","gain","bounded","unresolved","unstable","invalid")],
                         delta(t,"median",2) if t["median"] else "—"))
    b.add("models","proposals-scopes","单层、完整选择器和同步前向",f"""
    {tab("计时|替换|点数|慢|快|界内|待定|漂移|无效|中位 %",data)}

    每层用自身分数单独测。选择器计入偏移和拼接。两者分别在冲刷缓存或紧接上次图重放后测量 31 个配对块，以耗时比 1 / 1.10 至 1.20 为界。模型计 11 块同步墙钟时间，从设备上的图片到最终预测，以 ±1% 为界。模式间不比较绝对用时。

    图像为统计单位。每进程 12 张，取第 3、10 个有序值，确认要求后两轮和两个父版对照一致。中位列为有效、稳定设置的变化百分比中位数。独立绑定包含包装开销，原生版仅作参照。
    ""","PROPOSALS.md proposals_observations proposals_runs proposals_totals",kind="dense")
    directions=[]
    for model,title in MODELS.items():
        for mode in ("fp32","amp"):
            for setting,label in ORDERS.items():
                v=dict(model=model,mode=mode,setting=setting,arm="new",base="old")
                selector=one(PL+"summary",**v,scope="selector",phase="cold")
                f=one(PL+"summary",**v,scope="detector")
                local=rows(PL+"summary",**v,scope="level",phase="cold")
                code=Counter(t["decision1"] for t in local)
                def val(t,k="ratio"):
                    return delta(t,k,2) if yes(t,"valid") and yes(t,"stable") else "—"
                directions.append((title,mode.upper(),label,str(code["loss"])+"/"+str(code["gain"]),
                                   val(selector),val(f),val(f,"lo"),val(f,"hi"),CODES[f["decision1"]]))
    b.add("models","proposals-details","同一检测器换选择上限，分别检查每个设置",f"""
    {tab("模型|模式|上限|慢/快|选择 %|整模 %|下界|上界|整模",directions)}

    慢与快为单次各层的确认数。选择为单次选择器总变化。整模给出点估计与四个区间的包络，单位均为百分比。Faster 和 Mask 有五层，默认 1,000。Mobile 有三层，默认 150。
    ""","proposals_summary proposal_design.py proposals_runs",kind="dense")

    shifts=[]
    for name,m in MODELS.items():
        for p in STAGES:
            group=rows(PL+"transport",model=name,phase=p,valid=1)
            def display(k):
                return fmt(median(float(t[k]) for t in group),1,signed=True) if group else "—"
            shifts.append((m,STAGES[p],len(group),*[display(k) for k in
                            ("local_us","selector_us","first_us","rest_us","detector_us","residual_us")]))
    limits=[]
    for k in (1,2,5):
        t=one(PL+"totals",scope="detector",phase="wall",arm="new",base="old",margin=k)
        limits.append((f"±{k}%",*[t[x] for x in ("loss","gain","bounded","unresolved","unstable","invalid")]))
    b.add("models","proposals-sum","三种相加近似的误差有多大？",f"""
    对每个图像和配置分别相减，再取中位数。表中为合入版相对历史父版多用的微秒。只用索引和最终结果都一致的配对。看量级时保留全部三轮，最后三列的整模数据在两种孤立测法里相同。

    {tab("模型|计时|配对|逐层和|选择器|首层|其余|全换|残差",shifts)}

    逐层和为局部增时求和。选择器是整个选择函数的图重放增量。首层和其余为两次独立的部分替换整模测量。残差为整模全换增量减去二者之和。同步整模计时会包含宿主端执行，测量误差和非目标计算的变动都能进入残差。

    **整模全换的门槛敏感性**

    {tab("门槛|慢|快|界内|待定|漂移|无效",limits)}
    ""","proposals_transport proposals_summary proposals_totals",kind="dense")

def proposal_launch(b):
    table=[]
    specs=[("level","cold"),("level","repeat"),("selector","cold"),("selector","repeat"),("detector","wall")]
    for unit,phase in specs:
        def outcomes(a,z):
            return {(t["model"],t["mode"],t["setting"],t["level"]):t["decision1"]
                    for t in rows(PL+"summary",scope=unit,phase=phase,base=z,arm=a)}
        new,cap,versus=outcomes("new","old"),outcomes("cap","old"),outcomes("new","cap")
        assert new.keys()==cap.keys()==versus.keys() and not {"invalid","unstable"}&set(versus.values())
        loss={k for k,x in new.items() if x=="loss"}
        replica={k for k,x in cap.items() if x=="loss"}
        table.append((STEPS[unit]+STAGES.get(phase,""),len(new),len(loss),len(replica),len(loss&replica),
                      len(loss-replica),len(replica-loss),sum(x=="bounded" for x in versus.values())))
    assert table[-1][1:]==(18,7,8,7,0,1,18)
    levels=rows(PL+"levels",level=0)
    data=[]
    for m,name in MODELS.items():
        n=[int(t["n"]) for t in levels if t["model"]==m]
        z=rows(PL+"summary",scope="level",base="old",arm="new",model=m,phase="cold")
        ix=[sum(q["decision1"]=="loss" for q in z if int(q["level"])==j) for j in (0,1)]
        assert sum(ix)==sum(t["decision1"]=="loss" for t in z)
        def slow(a):
            return sum(t["decision1"]=="loss" for t in rows(PL+"summary",model=m,scope="detector",arm=a,base="old"))
        data.append((name,f"{min(n):,} 至 {max(n):,}",*ix,slow("first"),slow("rest"),slow("new")))
    assert sum(t[-3] for t in data)==6 and sum(t[-2] for t in data)==0
    b.add("models","proposals-launch","保留旧二进制，只限制启动，能复现整模退化吗？",f"""
    能复现全部 7 个。用父版编译结果，在实际启动时把每块最多 1,024 个线程改成 512 个。和历史合并版分别对照两份父版，逐个匹配模型、输入上限、精度和适用时的特征层。

    {tab("范围|总数|合并慢|限慢|同慢|仅合|仅限|直接界内",table)}

    单层和选择器的慢要求增时逾 20%，整模要求逾 1%。末列为直接用合并版除以限启动对照，单层与选择器按 1/1.10 到 1.20，整模按 ±1%。Mask 的默认上限与 AMP 组合，限启动版确认变慢，合并版未定。不能据此判定两版之间差异超过 1%。

    {tab("检测器|首层行宽|首慢|次慢|只换首|只换其余|全换",data)}

    每行含两种模式与三个上限。首慢、次慢为这两层单次回放的回归数。其他层没有确认回归。后三列为整模回归数。只换首层已复现全换的 7 个慢例中的 6 个。仅换其余层时全部 18 个设置回到界内，尽管其中 12 个在第二层单测时确认变慢。
    ""","PROPOSALS.md proposals_summary proposals_levels proposals_totals",kind="dense")


def proposal_impact(b):
    from figures import Canvas,RUST,TEAL,LINE,GREY,BLUE,INK,PALE,pos
    c=Canvas("proposals-transport","Faster R-CNN 两种数值模式下候选框选择与整模的增时",329)
    c.text(5,18,"每层上限",14,INK,700)
    c.mid(293,18,"选择器 · 单次回放",15,INK,700)
    c.mid(593,18,"整模 · 同步前向",15,INK,700)
    table=[]
    keys=[("selector","cold","选择器",pos(0,50,123,380),50,10),
          ("detector","wall","整模",pos(0,4,433,742),4,1)]
    for scope,phase,label,x,hi,step in keys:
        cutoff=20 if scope=="selector" else 1
        c.rect(x(0),34,x(cutoff)-x(0),252,PALE)
        for j in range(0,hi+1,step):
            c.line(x(j),34,x(j),286,GREY if j==cutoff else LINE,1.4 if j==cutoff else 1,
                   "4 3" if j==cutoff else "")
            c.mid(x(j),309,str(j)+"%",14,GREY)
    for j,(setting,code) in enumerate(ORDERS.items()):
        y=51+88*j
        c.text(3,y+21,"1,000" if code=="默认" else code,15,INK,700)
        for i,(mode,name,col) in enumerate((("fp32","FP32",BLUE),("amp","AMP",RUST))):
            point=y+33*i
            c.end(108,point+5,name,14,col,700)
            record=[]
            for scope,phase,label,x,hi,step in keys:
                q=one(PL+"summary",model="faster",mode=mode,setting=setting,scope=scope,phase=phase,
                      arm="new",base="old")
                a,v,z=[(float(q[k])-1)*100 for k in ("lo","ratio","hi")]
                assert 0<a<=v<=z<hi
                c.line(x(a),point,x(z),point,col,2)
                for u in (a,z):
                    c.line(x(u),point-6,x(u),point+6,col,1.5)
                c.point(x(v),point,col,5,"diamond" if i else "circle")
                if scope=="selector" or a>.95:
                    c.end(x(a)-10,point+5,f"{v:.2f}",14,col,600)
                else:
                    c.text(x(z)+12,point+5,f"{v:.2f}",14,col,600)
                record.extend([fmt(float(q["old_us"])/1000,2),fmt(q["delta"],1,signed=True)])
            table.append((code,name,*record))
    b.add("models","proposals-transport","同一个上限，局部增时更少，整模比例却更高",f"""
    取 Faster R-CNN 的全部六个设置。分别在每个模式和上限内，把合并版和历史父版配对。选择器与整模使用不同基线，图中浅色带到各自回归线为止。

    {figure(c.finish(),"上限为每层进入后续处理的候选数。默认 1,000。横线为两轮复测及两份父版的区间外界，纵向对应同一组图片。")}

    {tab("上限|模式|选择旧 ms|增量 μs|整模旧 ms|增量 μs",table)}

    默认上限下，AMP 的选择器约多花 542 μs，FP32 多花 648 μs。整模的绝对增量也以 AMP 更小，但其父版整模仅需 18.75 ms，FP32 需 102.61 ms。相对增时从 FP32 的 0.65% 变为 AMP 的 2.74%。两个模式的分数也会变化，不能把差别单独归因于精度。
    ""","proposals_summary proposals_runs proposals_images PROPOSALS.md",kind="dense")
