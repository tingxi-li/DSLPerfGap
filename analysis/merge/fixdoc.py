"""D2. Contrast two historical revisions prompted by a performance review."""
from book import EXP,TABLES,fmt,link,load,one,pct,rows,tab,yes

MODES=("normal","deterministic")
TITLES=("常规","确定性")
LENGTHS=(1024,4096,16384)
BATCHES=(1,2,3,4,8)
PR="https://github.com/sgl-project/sglang/pull/47410"
COMMITS={t["name"]:t["commit"] for t in load(EXP/"review_fix_sources.csv")}


def commit(key):
    sha=COMMITS[key]
    return f"[{sha[:7]}](https://github.com/sgl-project/sglang/commit/{sha})"


def result(case,contrast,phase="both"):
    t=one("review_fix_cases",case=case,contrast=contrast,phase=phase)
    assert yes(t,"valid")
    return t


def recovery(b):
    if not (TABLES/"review_fix_cases.csv").exists():
        return
    ch=rows("review_fix_checks")
    assert len(ch)==465
    same=sum(not int(t["changed"]) and yes(t,"old_partials") for t in ch)
    c=rows("review_fix_recovery",phase="both")
    assert len(c)==31 and all(yes(v,"valid") for v in c)
    rows_out=[]
    for m,tag in zip(MODES,TITLES):
        for n in LENGTHS:
            g=[v for v in c if v["mode"]==m and int(v["length"])==n and yes(v,"mla")]
            assert len(g)==5
            def count(key):
                return sum(yes(t,key) for t in g)
            rows_out.append((tag,f"{n:,}",*(count(k) for k in ("draft_loss","draft_plus2","recovered","near",
                                                       "fixed_loss","fixed_gain"))))
    dev=[result("development",word) for word in ("draft","fixed")]
    aa=sum(yes(v,"aa_loss") or yes(v,"aa_gain") for v in c)
    b.add("mechanism","historical-repair","评审指出的小批量损失能复现吗？",f"""
    {link("SGL",47410,"SGLang #47410")} 最初试图少启动空闲的线程块，缩短确定性解码的归约。[评审提出小批量风险]({PR}#discussion_r4597677057)，[提交者随后报告]({PR}#discussion_r4598586728) MI350X 上的损失。取得同一分支的四个历史状态，在 A100 上检验讨论中的解释。这里只比较同一个 PR，不增加 RQ1 的样本数。

    {tab("状态|提交|分组解码采用的策略",[
        ("基线",commit("base"),"按分区上限启动，归约遍历整个上限"),
        ("草稿",commit("draft"),"每个请求和头块最多启动 32 个程序，归约到请求的分区数"),
        ("修正一",commit("grid"),"按设备规模、批量和头块数调整第一段程序数"),
        ("修正二",commit("fixed"),"只在确定性模式下提早停止第二段归约")],"lll")}

    基线和修正二加载的分组路径分别与落地时的第一父提交和合并版逐字节相同。先复用 D 组开发形状，64 个请求、上下文 4,096、分组查询、确定性解码。相对基线，两版耗时依次为 **{pct(dev[0]["ratio"])} 和 {pct(dev[1]["ratio"])}**。再看单头块的潜在注意力，每行含批量 1、2、3、4、8 共五项。

    {tab("模式|长度|草稿慢|且多 2 µs|解除|近似持平|最终慢|最终快",rows_out)}

    “慢”要求两个复测进程对两份旧图的耗时比区间下端均超过 1.20。“快”要求上端均小于 1 / 1.10。解除指草稿确认慢，最终上端均不超过 1.20。近似持平还要求最终区间落入 [1 / 1.05, 1.05]。重复基线在 {aa} / 31 项触发快慢判据。{same} / {len(ch)} 项检查中，BF16 输出及有效部分结果与旧版逐值相同。
    ""","REVIEW_FIX.md review_fix_sources.csv review_fix_recovery review_fix_checks review_fix_cases",kind="dense")
    stages(b)


def stages(b):
    table=[]
    for n in LENGTHS:
        for batch in BATCHES:
            case=f"normal-{n}-{batch}"
            d=result(case,"draft")
            f=result(case,"fixed")
            a=result(case,"grid")
            h=result(case,"grid","stage1")
            z=result(case,"merge")
            j=result(case,"merge","stage2")
            table.append((f"{n:,}",batch,d["live"],d["final_grid"],fmt(d["ratio"],2),
                          *(fmt(v["delta"],1,signed=True) for v in (a,h,z,j)),fmt(f["ratio"],2)))
    controls=[v for v in rows("review_fix_cases",contrast="merge",phase="both",mode="deterministic")]
    assert len(controls)==16
    b.add("mechanism","historical-stages","同一份草稿先改启动规模，再改归约终点",f"""
    常规模式下用相同请求重放四版。每个请求有 16 个查询头，共享一个 KV 头，键宽 576、值宽 512，值直接读同一缓存。旧版每个请求启动 128 个程序。草稿收缩到 32，线程块可以循环处理多个分区。修正一按批量调整。A100 有 108 个 SM，批量为 1 的时候恢复为 128 个程序。

    {tab("词元|批|有效|修后|草 / 旧|改一|一段|改二|二段|终 / 旧",table)}

    **有效**为每个请求实际拿到数据的分区数，**修后**为每请求第一段的程序数。二者无需相同。增加程序不一定增加有数据的分区数。两列比值按完整调用计算，越小越快。改一是修正一减草稿，改二是修正二减修正一，单位 µs。旁边各列只计对应的单段。整次调用的两个内核打在同一张图里。单段另行捕获，缓存状态可能变化，不要求加起来相等。

    在确定性模式下，两次修正之间保留了第二段的提前停止，{sum(yes(v,"within5") for v in controls)} / {len(controls)} 个完整调用的区间均落在 1.05 倍以内。测试上限由本机的 SM 数与配置给出。这里用同一台设备复查机制，无法据此还原评审者在另一款 GPU 上的耗时。
    ""","REVIEW_FIX.md review_fix_design.py review_fix_source.py review_fix_runs review_fix_cases",kind="dense")


def ratio(x,field="ratio",places=3):
    if not (yes(x,"valid") and yes(x,"stable")):
        return "排除"
    return fmt(x[field],places)


def amount(x):
    if x["direction"] in ("invalid","unstable"):
        return "排除"
    return fmt(x["delta"],1,signed=True)+("·" if x["direction"]=="unresolved" else "")


def grid(b):
    if not (TABLES/"split_grid_recovery.csv").exists():
        return
    early=one("prs",pr=47410)
    assert yes(early,"admit") and int(early["n_harm_held"])==0
    x=rows("split_grid_recovery",trio=0)
    assert len(x)==31
    d=[v for v in x if yes(v,"d2_loss")]
    d.sort(key=lambda z:(z["mode"]!="normal",int(z["length"]),int(z["batch"])))
    count=lambda g,f:sum(yes(t,f) for t in g)
    def join(y):
        out=[]
        for t in y:
            out.append(("常规" if t["mode"]=="normal" else "确定性",
                        f"{int(t['length']):,}",t["batch"],t["live"],t["width"],t["longest"],
                        fmt(t["d2_ratio"],2),ratio(t,"new_ratio",2),ratio(t,"flat_ratio",2)))
        return out
    assert d
    retained=[t for t in x if yes(t,"valid") and yes(t,"stable")]
    q=rows("split_grid_checks")
    b.add("mechanism","grid-residual","先前没有报过警的 PR，后来在哪里看到了损失？",f"""
    {link("SGL",47410,"SGLang #47410")} 在 D 组开发形状上的加速为 {fmt(early["dev_gain"])}×。当时 {early["n_held"]} 个留出输入都没有确认回归。评审讨论把注意力引向另一类负载。上一实验在批量和上下文长度的组合中发现了 {len(d)} 处最终版损失。新输入在看到公开讨论后才确定，**不追加到 RQ1 回归数中**。

    ### 固定合并版的第二段，只改变第一段

    令 L 为每个请求中有数据的分区数，G 为第一段每个头块的程序数。G 小于 L 时，程序 i 还要接着做 i + G、i + 2G 等分区。下表列出上次确认损失的全部点。“最多”为单个程序最多处理的有效分区数。用相同输入重新计时，再强制每个潜在分区各用一个程序。末三列均除以旧版时间。

    {tab("模式|长度|批|L|G|最多|上次|复测|各用一个",join(d))}

    上次的 {len(d)} 项中，{count(d,"loss")} 项再次确认，{count(d,"flat_recovered")} 项在干预后两个区间上界都不超过 1.20，{count(d,"flat_near")} 项还满足 1.05 倍以内的标准。全部 31 项中，{len(retained)} 项可判读。复测原策略有 {count(x,"loss")} 项慢，干预后有 {count(x,"flat_loss")} 项慢。

    新增实验包括下一页的相邻长度组。{sum(not int(v["final_changed"]) and yes(v,"same") for v in q):,} / {len(q):,} 项检查中，首段有效部分结果及最终输出与合并版相同。每次改变第一段都保留请求的逻辑分区与第二段的计算顺序。
    ""","LINEAGE.md prs REVIEW_FIX.md SPLIT_GRID.md split_grid_checks split_grid_recovery",kind="dense")
    schedule(b)
    nearby(b)


def schedule(b):
    z=rows("split_grid_summary",mla=1,trio=0)
    def counts(t):
        def hits(key):
            return sum(v["direction"]==key for v in t)
        return f'{hits("lower")} / {hits("unresolved")} / {hits("higher")}'
    table=[]
    for w in (32,64):
        for multi in (False,True):
            def keep(k):
                return [v for v in z if v["contrast"]==k+str(w) and (int(v["live"])>w)==multi]
            a=keep("static")
            r=keep("runtime")
            assert len(a)==len(r)>0
            table.append((f"{w} → {2*w}",f"L {'>' if multi else '≤'} {w}",len(a),counts(a),counts(r)))
    controls=[]
    for k,word in (("loop_cost_cap","程序数等于分区上限，改用循环"),
                   ("loop_cost_live","程序数等于 L，改用循环"),
                   ("flat_trim","每个分区独立启动，裁掉所有空程序"),
                   ("loop_trim","循环步长固定在上限，裁掉所有空程序")):
        g=[x for x in z if x["contrast"]==k]
        assert len(g)==30
        visible=[float(x["delta"]) for x in g if x["direction"] in ("lower","unresolved","higher")]
        controls.append((word,counts(g),fmt(min(visible),1,signed=True),fmt(max(visible),1,signed=True)))
    r=[v for v in rows("split_grid_grids",mla=1,trio=0) if v["arm"].startswith("rt")]
    assert len(r)==30*4
    b.add("mechanism","grid-binary","同一份设备程序，多启动一倍线程块会怎样？",f"""
    在 30 个多头潜在注意力设置上做两种干预。第一种沿用历史代码，把循环步长专门化为 32、64 或 128。第二种只改步长的来源，在设备端读取实际网格宽度。后一种改变程序数 G 时，第一段编译产物逐字节相同。按每个输入的实际二进制摘要核对，共 {len({t["first"] for t in r})} 份不同产物。

    {tab("每头块程序数|旧网格可分完吗|设置|历史专门化|固定二进制",table,"lc rrr".replace(" ",""))}

    两列三元组依次为**更快 / 未分清 / 更慢**的输入数。两个确认进程相对原网格的配对时间差区间都要完全低于 −2 µs 或高于 +2 µs。L 不超过原网格宽度时，增加程序无法增加同时有数据可处理的分区。后两列中有无效或漂移项时不计入三元组。

    ### 每个有效分区已经独占一个程序时

    {tab("同一输入上的第二组干预|快 / 未分清 / 慢|最小差|最大差",controls)}

    单位 µs。前两行固定程序数，比较正步长循环与每个程序仅处理自身编号。每个程序最多处理一个有效分区。后两行只减少没有有效工作的程序，分别核对修改前后设备二进制相同。最小差与最大差取可判读设置的点估计。

    **推断范围。** 程序数改变了任务分配、执行顺序和内存访问。相同的编译产物可以排除换了设备代码这一解释，不能辨别具体的硬件瓶颈。裁掉空程序依赖预先知道 L，未包含取得它的成本。
    ""","SPLIT_GRID.md split_grid_design.py split_grid_grids split_grid_runs split_grid_summary",kind="dense")


def nearby(b):
    t=[]
    edges=[]
    for n in (8192,16384):
        for k in (1,3,4,8):
            common=dict(center=n,batch=k)
            def ask(key,step="excess",which="time"):
                return one("split_grid_steps",metric=which,contrast=key,step=step,**common)
            h=ask("fixed")
            t.append((f"{n:,}",k,h["width"],amount(ask("fixed","before")),
                      amount(ask("fixed","after")),amount(h),amount(ask("flat")),amount(ask("repair",which="change"))))
            edges.append((f"{n:,}",k,*(amount(ask(f"{p}{n//256}",which="change")) for p in ("static","runtime")),
                          *(amount(ask(f"rt{j}")) for j in (32,64,128))))
    b.add("mechanism","grid-token","一个新分区只拿到一个词元，还会拖慢解码吗？",f"""
    确定性模式下，每个分区最多 256 个词元。同一组内保持查询、缓存内容和缓冲区地址不变，交错测量 L₀ − 1、L₀ 和 L₀ + 1 三个长度。先加一个词元填满现有分区，再加一个词元刚好开启第 33 或 65 个分区。前面已经填满的分区内容不变。

    {tab("中心 L₀|批|G|填满|新开|额外|独立|独立减旧策略",t)}

    单位 µs。前两步测量合并版的完整调用。“额外”是在每个计时组内用新开减填满。“独立”让每个潜在分区单独启动，再做同样的差。末列比较两种额外耗时。· 表示两轮区间未能同向越过 ±2 µs。

    ### 在边界处把初始网格宽度翻倍

    {tab("中心 L₀|批|专门化|固定二进制|G = 32|G = 64|G = 128",edges)}

    前两列差值固定使用 G = L₀ / 256 作起点，报告翻倍后额外耗时增加多少。负数表示翻倍后额外代价降低。末三列报告运行时取步长、各宽度下的额外耗时。每一对只比较相同查询和相同缓存前缀。新开分区仍然需要实际读入一个新值并改变归约长度，不能从单条曲线把跳变归为某一个指令。
    ""","SPLIT_GRID.md split_grid_edges split_grid_steps split_grid_recovery",kind="dense")
