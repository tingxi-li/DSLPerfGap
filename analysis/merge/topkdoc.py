"""What graph capture changes in llama.cpp #28713."""
from book import rows,one,link,fmt,pct,tab,yes
from ggmldoc import R,SRC,TEST,MAIN

SUMMARY="topk_summary"
BRIDGE="topk_bridge"
GATES="topk_gates"
GUARD=R+"blob/a11f57ba93797579a5d1855ee216a31f10242676/ggml/src/ggml-cuda/argsort.cu#L80-L145"
DEF=R+"blob/"+MAIN+"/CMakeLists.txt#L169-L170"


def main_cell(n,m,mode="direct",k=16,arm="new"):
    return one(SUMMARY,n=n,m=m,k=k,control=0,phase=mode,arm=arm)


def mechanism(b):
    matched=[]
    for label,group in (("原 204 项","original"),("仓库性能","repo"),("新增性能","added"),
                        ("交叉边界","matched"),("前缀对照","control"),("全部","all")):
        a,c=[one(GATES,method=m,subset=group) for m in ("direct","graph")]
        assert a["valid"]==a["n"]==c["valid"]==c["n"]
        subset=[x for x in rows(BRIDGE) if group=="all" or int(x[group])]
        def count(ph,field):
            return sum(yes(x,ph+"_new_harmed") and yes(x,ph+"_new_"+field) for x in subset)
        matched.append((label,len(subset),a["harmed"],count("direct","stable"),
                        c["harmed"],count("graph","stable"),
                        sum(yes(x,"direct_new_harmed") and yes(x,"graph_new_gain") for x in subset)))
    assert len(rows("topk_checks",valid=1))==len(rows("topk_checks"))==19548
    b.add("mechanism","topk-graph","同一二进制直接调用和图回放，损失相差多少？",f"""
    对 {link("ggml",28713,"llama.cpp #28713")} 恢复[完整项目的默认图支持]({DEF})。用 GGML 的两个原始启动函数再次测量全部 204 项，另加 90 项和一组 36 项前缀对照。每项内固定张量，对比逐次直接调用和单次捕获后的图回放。共 330 项，两种模式都可运行。

    {tab("子集|项数|直接慢|且稳定|回放慢|且稳定|慢转快",matched)}

    子集重叠，末行按 330 个试验计。稳定要求两个确认进程的 A/A 在 1.05 倍以内或绝对差小于 2 µs。慢转快指直接调用确认慢，图回放确认快。所有确认损失同时满足 2 µs 下限和覆盖 330 项、两种模式、两个确认进程的多重比较检查。

    ### 全部回放损失集中在同一宽度

    8 个确认回归都在一行、宽 4,097。前缀组和原组有重复尺寸。这 8 项均不在仓库性能表内。观察到的同一次调用是否回归，既取决于输入，也取决于旧版在该执行环境中进入哪条路径。

    全部 19,548 条实现、阶段与进程的核对记录通过索引集合检验，另记输出顺序。与上文图支持关闭的构建相比，原 204 项直接调用从 27 项回归变成 26 项。两次构建不能单独识别图开关的作用。本节的解释限于同一构建内的配对。
    ""","TOPK.md topk_grid.csv topk_gates topk_summary topk_checks topk_bridge",kind="dense")

    table=[]
    for m in (2,16,107,108,109,128,256,512):
        a,c=[main_cell(2048,m,ph) for ph in ("direct","graph")]
        table.append((str(m)+("" if yes(a,"stable") else " *"),
                      *(fmt(x[k],1) for x in (a,c) for k in ("old_us","new_us")),
                      fmt(a["ratio"],3),fmt(c["ratio"],3)))
    b.add("mechanism","topk-multi","图捕获改变了旧版的排序算法",f"""
    固定宽度 2,048、k = 16。表中列出三次进程中位数的中位数。r 按计时块配对，未用左右两列时间相除。星号为直接调用 A/A 超限。

    {tab("行数|直接旧 µs|直接新|回放旧 µs|回放新|直接 r|回放 r",table)}

    [父提交]({GUARD})对多行输入先检查流是否被捕获。直接调用用分段排序 DeviceSegmentedSort。捕获时转到分段基数排序 DeviceSegmentedRadixSort。这里两行时，旧版从约 40 µs 增至约 90 µs，新版由约 75 µs 降至 60 µs。新旧都在变。

    [合并版]({SRC}#L299-L336)对这组多行输入使用专用的基数选择。只在合并版中提高行数阈值，迫使它在宽 1,025–4,096 走排序。对这个范围内直接调用的 51 项确认回归，全部满足干预显著缩短时间且相对旧版区间上界不超过 1.20。仅保留稳定结果时有 37 项。

    对宽 513–1,024 另做一次干预，将无条件双调排序的宽度上限从 512 调回 1,024。5 项确认回归也全部消失。两项试验为互相独立的阈值修改。它们检验分派选择，不能由此推出改动可改善全部工作负载。
    ""","topk_bridge topk_summary topk_layouts topk_build.py",kind="dense")

    table=[]
    for k in (1,8,16,40,256,1024):
        def v(n,m,ph,arm="new"):
            x,=[r for r in rows(SUMMARY,n=n,m=m,k=k,phase=ph,arm=arm) if int(r["control"])]
            return x
        table.append((k,*(fmt(v(n,m,ph,arm)["ratio"],3) for n,m,ph,arm in (
             (4096,1,"graph","new"),(4097,1,"direct","new"),(4097,1,"graph","new"),
             (4097,1,"graph","wide"),(4097,2,"graph","new"),(4097,2,"graph","wide")))))
    b.add("mechanism","topk-one","多一个永远落选的分数，也能让 Top‑K 慢六成",f"""
    给每行 4,095 个互不相同的非负分数，先附加 −1，再附加 −2。对每个 k，两种行数分别固定。保存前缀和正确索引的摘要，并逐次核对。两次扩展都不改变应选位置。

    ### 新版相对父提交的耗时比

    {tab("k|4,096 回放|4,097 直接|4,097 回放|回放干预|两行回放|两行干预",table)}

    前四个数据列为一行。最后两列为宽 4,097 的两行对照。每行正确索引集合在三个宽度间相同。对照项不纳入前文固定的 17 项低成本测试。

    **干预。** 固定 CCCL 3.3.2。[代码]({SRC}#L14-L46)中的单行后备排序阈值是 4,096。到 4,097 时，原先的 CUB 排序被专用选择路径取代。仅把新版的阈值提高一个单位，在这一列恢复原路径。对全部 6 个 k，直接和回放均恢复至 r 约 1。k = 16 的独立尺寸网格中，回放图节点从 4 个增到 11 个，干预后回到 4 个。

    **负对照。** 两行时更早的一条分支已经选定算法，改这个阈值无效，回放仍明显更快。测试边界时，还需要构造一个真正会经过该判断的输入。只有两行输入就会漏掉这里的损失。

    这项补充实验在原调查暴露单行 4,097 的问题后设计。它用于验证阈值的作用，不能再用来估计检出率。
    ""","topk_prefixes topk_summary topk_layouts topk_design.py topk_wide.py",kind="dense")


def native(b):
    table=[]
    for side in ("old","new"):
        data=rows("topk_tests",side=side)
        assert len(data)==533 and all(yes(q,"valid") for q in data)
        assert len({q["op_params"] for q in data})==528 and sum(yes(q,"inf") for q in data)==6
    for key,label in (("stock","原样运行"),("cap","限制容量"),("off","限制且关图"),
                      ("direct","直接调用"),("graph","一次回放")):
        x=one(GATES,subset="native",method=key)
        assert x["valid"]==x["n"]=="42"
        table.append((label,*(fmt(x["speed"+str(i)],3) for i in range(3)),fmt(x["worst0"],3),
                      x["gain"],x["harmed"],sum(yes(x,"gate"+str(i)) for i in range(3))))
    examples=[]
    for n,m,k in ((151936,1,40),(520,128,16),(1000,128,16),(2048,2,16)):
        x=one(BRIDGE,n=n,m=m,k=k,control=0)
        examples.append((f"{n:,} × {m}",k,*(fmt(x[s+"_ratio"],3) for s in
                        ("stock","cap","off","direct_new","graph_new"))))
    b.add("changes","topk-native","在 llama.cpp 的测试程序里重跑同一改动",f"""
    用[合并后的测试文件]({TEST}#L6924-L7081)分别构建旧版和合并版，调用项目提供的 test-backend-ops。两端均通过 533 条 TOP_K 检查，528 种参数。含 6 条带无穷值的用例和 527 条其他用例。该项目允许顺序不同，分数并列时按选中值和不重复条件检查。

    ### 42 个相同尺寸，哪种计时会放行

    {tab("计时方法|轮 0 ×|轮 1 ×|轮 2 ×|最差 r₀|快|慢|放行轮数",table)}

    选择 [PR]({R}pull/28713) 新加的 40 项性能参数和两项单行采样。两项在文件中重复，先合并同一程序内的重复结果。原版每个图能容纳 8,192 个节点。“限制”将容量调至 1,024，接近作者描述的重复上限。PR 提到的 1,027 个形状与本表不同。

    前三行是项目[计时器]({TEST}#L1634-L1718)，每种尺寸用各次执行自行产生的输入。三轮耗时比均超过 1.20 才记慢，三轮均小于 1/1.10 记快。后两行直接绑定同一批编译对象，使用同一张量和两轮配对区间确认。放行还要求当轮几何平均加速至少 1.10 倍，最差耗时比不超过 1.20。

    ### 采样输入与默认计时下的三个持续损失

    {tab("宽 × 行|k|原样 r|限制|再关图|直接|回放",examples)}

    即使维度完全一样，项目基准与一次回放也可能相反。关闭图时要区分是否编译了图支持和运行时是否启用。
    ""","TOPK.md topk_tests topk_bench topk_timers topk_gates topk_bridge",kind="dense")


def submit(b):
    cases=rows("submit_cases",cap=8192)
    calls=rows("submit_calls")
    assert len(cases)==8 and len(calls)==96
    checks=[]
    for cap in (8192,1024):
        stock=rows("submit_calls",cap=cap)
        main=rows("submit_events",cap=cap,loop="timed")
        extra=rows("submit_events",cap=cap,loop="extra")
        checks.append((f"{cap:,}",len(stock),sum(x["replay_calls"]=="0" for x in stock),
                       *(sum(x["path"]==p for x in main) for p in ("direct","capture","replay")),
                       sum(x["path"]=="replay" for x in extra)))
    values=[]
    for x in cases:
        y=one("submit_cases",cap=1024,j=x["j"])
        t=one("topk_native",mode="stock",n=x["n"],m=x["m"],k=x["k"])
        values.append((f"{int(x['n']):,} × {x['m']}",fmt(t["ratio0"],3),fmt(x["ratio"],3),
                       fmt(x["steady"],3) if yes(x,"valid") else "混合",fmt(y["ratio"],3),fmt(y["steady"],3)))
    b.add("mechanism","topk-window","计时一秒，能测到多少次图复用？",f"""
    在项目测试程序的首轮中，5 个尺寸的耗时比超过 1.20。取这 5 项，另加 3 个对照。对每项、每端和每种容量各起三个进程。固定同轮输入并按行核对指纹。保留项目的一秒[停止条件]({TEST}#L1629-L1705)。只在计时结束后多提交同一张图 5 次，单独记录。

    {tab("容量|进程|无纯回放|直接提交|捕获并执行|纯回放|追加纯回放",checks)}

    后四列为提交次数。两种容量各有 240 次追加。只在 CPU 端记录启动捕获和图执行的 API 调用。[预热]({R}blob/{MAIN}/ggml/src/ggml-cuda/ggml-cuda.cu#L4555-L4595)之后，测试程序改变了操作数。容量为 8,192 时，45/48 个进程在第一次纯回放前已经结束计时。容量为 1,024 时，所有进程都测到了复用。

    ### 改变容量和计时窗口后的新旧耗时比

    {tab("宽 × 行|原首轮|8,192|其后 5 次|1,024|其后 5 次",values)}

    首列数字来自原程序。后四列是诊断程序三轮比值的中位数。前七项 k = 16，末项 k = 40。容量 8,192、512 行时实际放入 8,129 次操作，旧版在第一次提交后就停止计时。其后五次含一次捕获，不算纯回放。

    原程序中两行的持续回归没有在此次诊断中复现。不同运行条件的结果不能逐项互换。本组由已见结果选择，不进入检出率。
    ""","SUBMIT.md submit_cases submit_calls submit_events topk_native",kind="dense")

    ev=[]
    for side,name in (("old","旧"),("new","新")):
        for loop,path,t in (("timed","direct","直接"),("timed","capture","捕获并执行"),("extra","replay","后 5 次")):
            from statistics import mean
            values=[]
            for r in range(3):
                s=rows("submit_events",cap=8192,side=side,j=1,run=r,loop=loop,path=path)
                assert len(s)==(5 if loop=="extra" else 1)
                values.append(fmt(mean(float(x["us"]) for x in s),2))
            ev.append((name,t,*values))
    a=rows("submit_pairs",cap=8192,j=1)
    total=[(x["run"],*(fmt(x[k],2) for k in ("old_timed","new_timed","direct_contribution","capture_contribution")),
            fmt(x["ratio"],3),fmt(x["steady"],3)) for x in a]
    b.add("mechanism","topk-account","宽 1,000 的损失主要出在哪次提交？",f"""
    取 128 行、k = 16。每次提交运行 8,192 个 TOP_K，先热身一个操作，再扩充到完整图。新旧两端在相同输入上各测了两次完整提交。第一轮旧版这两次总计约 1.17 秒，新版约 1.77 秒，均超过项目计时下限。

    ### 每次操作的平均耗时，单位为微秒

    {tab("实现|提交阶段|轮 0|轮 1|轮 2",ev,"llrrr")}

    ### 项目计时窗口内的时间差分解

    {tab("轮|旧 µs|新 µs|直接贡献|捕获提交贡献|窗口 r|后续 r",total)}

    两次操作数相等。将每次提交的新旧差值分别除以总操作数，两列贡献之和即计时窗口内的平均差。每轮增加约 36 µs，其中约 31 µs 来自发生捕获的那次提交。**这次提交也执行了图**，不能将整项差额解释为捕获本身的成本。

    保持两端各自的图、输入和容量不变，接着运行 5 次。新版在三轮中都用时更短。把容量设为 1,024 后，复用耗时比几乎不变，窗口内的损失减至约 1%。对需要频繁重新捕获的应用，前两次也关系到用户等待时间。面向复用的应用则应单列稳定回放，并检查计时段真正包含哪种调用。
    ""","submit_pairs submit_events submit_cases submit_build.py ggml_events.cpp",kind="dense")
