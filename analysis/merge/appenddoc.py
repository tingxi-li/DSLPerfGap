"""Paged writes and three ways to account for index generation."""
from statistics import geometric_mean
from book import link,one,rows,tab,yes,fmt,pct

A="append_cases"
G="append_gates"
DIRECT="https://github.com/flashinfer-ai/flashinfer/blob/e15f7c984bc4152c0b65cfec916ace37c98668cd/benchmarks/bench_append_paged_kv_cache.py"
LABELS={"ready":"索引已备好","known":"已知序列长度","shared":"从页表计算","per_layer":"逐层计算"}
PROJECT={"l1b":"1B","l3b":"3B","l8b":"8B","l70b-tp8":"70B / TP8"}
MODES={"decode":"8 × 1","short":"8 × 8","even":"8 × 625","cache":"128 × 1，有前缀"}


def point(model,name,arm="ready",mode="evict",which="stack"):
    return one(A,model=model,name=name,arm=arm,mode=mode,which=which)


def measure(b):
    table=[]
    assert len(rows(A))==len(rows(A,valid=1))==616
    for p in (588,3524):
        bench=rows(A,which=p,mode="api",arm="ready",public=1)
        reported=1/geometric_mean(float(x["reported"]) for x in bench)
        for side in (("ready","known","shared") if p==588 else ("ready",)):
            r=one(G,pr=p,mode="api",arm=side)
            d=one(G,pr=p,mode="direct",arm=side)
            g=one(G,pr=p,mode="evict",arm=side)
            assert all(yes(r,"pass"+str(i))==(side=="ready") for i in range(3))
            table.append(("#"+str(p),LABELS[side],fmt(reported,2) if side=="ready" else "—",
                          fmt(r["gain0"],2),fmt(r["worst0"],2),fmt(d["gain0"],2),
                          d["gate_harm"]+" / "+d["n_gate"],d["other_harm"]+" / "+d["n_other"]))
    detail=[]
    for model,label in PROJECT.items():
        q=point(model,"decode",which="588")
        detail.append((label,fmt(q["old_us"],1),*(fmt(point(model,"decode",s,which=588)["new_us"],1)
                   for s in ("ready","known","shared")),fmt(point(model,"decode","shared",which=588)["ratio"],2)))
    b.add("mechanism","append","同一 API 的计时从哪里开始？",f"""
    {link("FI",588,"FlashInfer #588")} 改写分页 KV 写入，接口从按请求给指针改为每个 token 给请求号和位置。原始 A 组已经测过这个改动。开发者的[脚本]({DIRECT})先做转换再计时。我们从 Git 取合并两侧的启动函数，对齐[原始基准]({link_url(583)})和新表的全部 16 个输入。

    ### 用相同输入移动计时起点

    {tab("改动|起点|公开 ×|本机 ×|最差 r|直接 ×|表内慢|表外慢",table,"llrrrrrr")}

    公开列为两表给出的耗时之比汇总。本机前两列用 API 平均计时器的第 0 轮。直接列用独立的配对中位数。末两列用直接调用的两轮下界。最差 r 限制为 1.20 时，索引已经备好可放行，另两种计费均不能放行。不能给已有索引的调度器重复收费。

    ### 只看每次 8 个请求各写一个 token

    {tab("配置|旧 µs|已备好 µs|已知长度 µs|从页表算 µs|从页表算 r",detail)}

    同样四项在清缓存图回放时也受准备成本影响。每格是两次确认的平均耗时，r 取几何平均。选取的模型名仅提供 KV 头数与维度。输入、输出和未写入的所有位置经过逐项校验。

    另一个新增改动 {link("FI",3524)} 修改 MLA 写入。两端都已有索引，3 项公开输入放行，新增 14 项没有确认回归。该调用与前一项是同一库的不同写入路径。
    ""","APPEND.md append_public.csv append_gates append_runs append_cases",kind="dense")


def link_url(p):
    return f"https://github.com/flashinfer-ai/flashinfer/pull/{p}"


def sensitivity(b):
    table=[]
    for name,text in (("prefill","1 × 128"),("tail","121 加 7 × 1"),("narrow","8 × 16"),
                      ("cache","128 × 1"),("page","128 × 1")):
        a,d,e=[point("l8b",name,side,which=588) for side in ("ready","known","shared")]
        assert a["nnz"]=="128"
        table.append((text,a["prefix"],a["page"],fmt(a["old_us"],2),fmt(a["new_us"],2),
                      fmt(d["new_us"],2),fmt(e["new_us"],2),fmt(e["ratio"],2)))
    data=rows(A,which=3524,mode="api",public=1,arm="ready")
    detail=[(f'{int(x["nnz"]):,}',fmt(1/float(x["reported"]),2),fmt(x["old_us"],1),fmt(x["new_us"],1),
             fmt(1/float(x["ratio"]),2)) for x in data]
    b.add("mechanism","append-requests","总写入量相同，长请求和短请求的收益差异很大",f"""
    固定 8 个 KV 头，每头 128 维，FP16，NHD 页面布局。下面每次共写 128 个 token，按请求切分。记录图回放前清缓存、输入输出已分配的单层耗时。前缀表示此前每个请求已有的 token 数，页长以 token 为单位。

    {tab("请求长度|前缀|页长|旧 µs|就绪 µs|已知 µs|完整 µs|完整 r",table)}

    就绪指进入写函数前已有索引。已知指拿到序列长度，还要生成请求号和位置。完整还需从页表计算长度。前三行只调整请求分组，长请求为主时，即使计入准备也能缩短约四分之三。平均分成八条请求后，这个优势消失。

    后两行还改变前缀和页映射，不作为单变量的分组证据。它们表明在请求短且有前缀时，单纯从 16 槽换为 64 槽也没有解决额外准备开销。

    ### 另一项写入优化在大请求上方向稳定

    {tab("MLA 总 token|公开加速 ×|本机旧 µs|本机新 µs|本机加速 ×",detail)}

    {link("FI",3524)} 的页长为 64，压缩特征宽度 512，位置特征 64，BF16。公开信息没有给出批次分组，按单请求测量。表中本机是两次确认的 API 结果。未能重现公开加速的幅度。再测页边界、不同请求数和单 token 请求，仍应区分未检出损失和已证明等价。
    ""","append_design.py append.py append_cases append_report.py",kind="dense")


def stacks(b):
    data=[]
    for key,name in PROJECT.items():
        for case in ("decode","short"):
            a=[point(key,case,s) for s in ("ready","known","shared","per_layer")]
            data.append((name,a[0]["depth"],MODES[case],fmt(a[0]["old_us"],1),
                         *(fmt(x["ratio"],3) for x in a)))
    more=[]
    for case,label in MODES.items():
        subset=rows(A,name=case,which="stack",mode="evict",arm="ready")
        def span(key):
            v=[float(r[key]) for r in subset]
            return fmt(min(v),2)+" – "+fmt(max(v),2)
        more.append((label,span("old_scale"),span("new_scale"),*(sum(yes(r,"harm")
                     for r in rows(A,name=case,which="stack",mode="evict",arm=s))
                     for s in ("shared","per_layer"))))
    b.add("models","append-stack","如果准备工作可以在层间共享",f"""
    **多层写入链。** [原基准]({DIRECT})用单层计时乘以层数。我们按四种模型几何连续写入各层，输入和缓存逐层独立，整体计时。这里只保留写入，省略投影、注意力和其余前向。它检验的是重复调用的假设，不能代表模型延迟。

    {tab("配置|层数|请求|旧 µs|就绪 r|已知 r|共享 r|逐层 r",data)}

    “就绪”已有索引。“已知”从已知长度只生成一次索引。“共享”从页表开始完整计算一次。“逐层”每层都完整计算。表中是清缓存后的图回放。8 条各长 8 的请求在全部四种模型几何上都出现方向反转，准备一次的 r 为 0.436–0.526，逐层准备则为 1.655–1.775。后者是诊断对照。

    ### 单层耗时乘以层数会高估多少

    {tab("请求|旧版实测 / 乘积|新版实测 / 乘积|共享慢 / 4|逐层慢 / 4",more)}

    比例范围比较四种层数，默认旧接口或已备好索引。8 × 1 时，实测仅为乘积的三分之一左右。一次清缓存的连续图回放与每次清缓存的单次调用有不同的工作环境。单层分配容量与多层紧凑分配也不同，不能将残差全部归因于缓存。

    跨 16 个设置，共享完整准备有 3 项确认损失，逐层准备有 12 项。调用次数应与准备次数分别计数，才能解释把一个改动部署到多层的净影响。
    ""","APPEND.md append_cases append_runs append.py",kind="dense")
