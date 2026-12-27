"""One attention PR, multiple address, dispatch and deployment contrasts."""
from statistics import median
from book import one, rows, fmt, pct, tab, figure, yes, link
import figures

V="https://github.com/vllm-project/vllm/blob/"
OLD=V+"de906b95f9d0b9669da902785a9012ac96edd578/vllm/"
NEW=V+"2f925e5777cce9d574292bb6c91ff9f92de3fe62/vllm/"
PATH="v1/attention/backends/triton_attn.py"
MODEL={"tiny":"TinyLlama","q3":"Qwen3-0.6B","smol17":"SmolLM2","q25_3":"Qwen2.5-3B"}
MIX="kv_mixed_summary"


def method(b):
    b.add("mechanism","kv-design","一次注意力改动，算法与布局同时变化",f"""
    {link("vLLM",16828)} 把分开的预填充和解码路径合为一条，并改用另一种 KV 缓存排列。只有新旧端点的对比不能回答变慢来自哪里。我们在同一组实际提交上重新组合可兼容的读取算法与存储位置。

    ### 一次写入，一次读取

    [父提交]({OLD+PATH}#L146-L182)使用原分页写入器。只要一条请求包含多个查询 token，[旧分派]({OLD}attention/ops/chunked_prefill_paged_decode.py#L234-L258)还会启动负责预填充的计算，跳过单 token 的行。解码计算跳过多 token 的行。

    [合并提交]({NEW+PATH}#L150-L198)选用另一写入器，随后用[统一注意力]({NEW}attention/ops/triton_unified_attention.py#L273-L304)处理整个批次。CUDA 写入文件在两个提交间相同。固定一页 32 个位置，旧 V 的物理顺序是页、KV 头、头内分量、位置，新 V 为页、位置、KV 头、头内分量。改变的是相邻地址所对应的元素。

    {tab("标记|读算法|K 布局|V 布局|用途",[
        ("O","旧","旧","旧","父提交"),
        ("K","旧","新","旧","只换 K"),
        ("V","旧","旧","新","只换 V"),
        ("B","旧","新","新","换两种布局，保留旧算法"),
        ("H","新","新","旧","从合并版恢复旧 V"),
        ("N","新","新","新","合并提交")
    ],"lllll")}

    K、V、B、H 用于解释。通过零拷贝视图让读取端使用相同的逻辑数据，混合写入器只改 K 或 V 的目标寻址。未测新算法搭配旧 K 的组合。N 与 H 可以直接检验使用新算法、新 K 时，恢复旧 V 能消除多少开销。

    计时分别覆盖只读、只写和后端写后读。后者直接使用提交的前向入口和 CUDA 写入器。用无效值覆盖即将更新的位置，核对写回与读取。同算法要求输出完全相等，另与密集参考比较。没有推断硬件缓存命中率。
    ""","CACHE.md LAYOUT.md kv_git.py kv_git_build.py kv_history.py",kind="dense")


CACHES=("1328,18,463","523,37,2011")
QUERIES=("1,1,1","1,1,2","1,1,129","1,5,129")


def mixed_case(i,h,q=0,arm="new",base="old",phase="combined",prep="evict"):
    return one(MIX,heads=h,cache=CACHES[i],query=QUERIES[q],
               phase=phase,prep=prep,baseline=base,arm=arm)


def mixed(b):
    sample=rows(MIX,baseline="old",arm="new")
    assert len(sample)==96 and all(yes(x,"valid") for x in sample)
    cases=[(i,h) for i in (0,1) for h in (8,16)]
    pairs=[]
    for i,h in cases:
        a=mixed_case(i,h)
        c=mixed_case(i,h,1)
        ctrl=mixed_case(i,h,arm="force_old")
        neg=mixed_case(i,h,arm="force_new",base="force_old")
        assert yes(a,"harm20") and yes(c,"gain10") and yes(neg,"harm20")
        pairs.append(("甲" if i==0 else "乙",h,fmt(a["old_us"],1),fmt(ctrl["delta"],1,signed=True),
                      fmt(c["old_us"],1),fmt(a["new_us"],1),fmt(c["new_us"],1),
                      fmt(a["ratio"],2)+" → "+fmt(c["ratio"],2)))
    for prep in ("repeat","evict"):
        for phase in ("combined","read"):
            test=[x for x in sample if x["prep"]==prep and x["phase"]==phase]
            assert len(test)==16 and sum(yes(r,"harm20") for r in test)==4
            assert sum(yes(r,"gain10") for r in test)==12
    b.add("mechanism","kv-one","只增加一个查询 token，谁的时间变了？",f"""
    构造含三条序列的混合批次。固定最终总长度、物理页映射以及 Q、K、V 的重叠内容。第三条请求由只处理最后一个位置，变为处理最后两个位置。批次的查询长度由 (1, 1, 1) 变为 (1, 1, 2)。两种情况下，逻辑缓存都到同一位置结束。

    ### 旧版多走一条分支，新版几乎持平

    {tab("总长|头数|旧 1|空启动增量|旧 2|新 1|新 2|新 / 旧",pairs)}

    甲的总长为 (1328, 18, 463)，乙为 (523, 37, 2011)。表中 1 和 2 指第三条查询的长度。写后读，预先扫过 256 MiB，耗时单位为 μs。使用 BF16、2 个 KV 头、每头 128 维。乙的第三条最长，16 个查询头时旧版由 172 增至 3,171 μs，新版都在 369 μs 左右。

    ### 反事实对照让分支启动，但不处理额外的数据

    保留 (1, 1, 1)，只把最大查询长度的上界填为 2。预填充分支能启动，所有行随即[按真实长度退出]({OLD}attention/ops/prefix_prefill.py#L94-L101)。旧版多花 3–4 μs。同一操作应用于新版，配对差值中位数的两轮平均在 −0.52 至 0 μs 之间。四组中新版仍然慢约一倍。

    **单靠多发一次调用，解释不了这次反转。** 真实的第二个 token 让旧版执行了多 token 的计算。另测 (1, 1, 129) 和 (1, 5, 129)。四组全为单 token 的配置都确认回归，另外 12 项都确认加速。换成紧邻重放或只测读取后，这组分类不变。这里只检验了上界与实际分支，旧算法内部的开销另做干预。
    ""","CACHE.md kv_history.py kv_mixed_summary kv_mixed_runs",kind="dense")
    layout=[]
    for i,h in cases:
        ratios=[fmt(mixed_case(i,h,arm=a)["ratio"],3)
                for a in ("key","value","both","hybrid","new")]
        layout.append(("甲" if i==0 else "乙",h,*ratios))
    quality=rows("kv_mixed_checks",phase="combined")
    original=[x for x in quality if x["arm"] in ("old","new")]
    assert len(original)==96 and sum(float(q["error"])>.002 for q in original)==86
    assert all(yes(x,"same") and yes(x,"valid") for x in quality)
    assert all(any(float(x["error"])>.002 for x in original if x["cache"]==CACHES[i]
                   and int(x["heads"])==h and x["query"]==q) for i,h in cases for q in QUERIES)
    b.add("mechanism","kv-v","单 token 损失能靠恢复 V 布局消除吗？",f"""
    固定三条请求都只处理最后一个 token。下表分母为 O 的完整写后读时间。前 3 列保留旧算法，后 2 列使用新算法。每次对照均在同一配对块内计算相对时间。

    {tab("总长|头数|K 只换 K|V 只换 V|B 两者都换|H 恢复 V|N 合并版",layout)}

    **两个方向的干预提供了一致证据。** 旧算法只换 V 就能让耗时超过两倍。新版保留新算法和新 K，只恢复旧 V，四项从 2.06–2.15 倍回到 0.96–0.97 倍附近。甲、乙为上页两组总长。顺序访问相邻页位置时，旧 V 的相邻元素相隔 1，新 V 相隔 256。这项变化可以从布局直接验证。

    ### 单看写入无法重现损失

    乙、16 个查询头。只测写入的配对差值约 −0.51 μs。只读时从 168.45 增至 366.08 μs，写后读时从 171.52 增至 368.13 μs。只读条件下恢复旧 V，与原版的比值为 0.976。写后读的两次操作各有自己的执行环境，不能直接把只读和只写时间相加。

    ### 数值门槛会改变证据范围

    四种查询组合共 16 项。三轮的原版与合并版有 96 次写后读参考比较。全都满足预设的 FP32 密集参考相对 L2 ≤ 0.005，同算法的变体与对应路径完全相同。但有 **86 / 96** 次未满足 0.002。若要求三轮两端都满足 0.002，16 项全部无法判定。

    因此这里的历史路径结论附有精度条件。模型设置另用 FP16 和真实权重验证。布局干预不能说明设备上实际执行了多少次内存事务。
    ""","CACHE.md kv_mixed_checks kv_mixed_summary kv_git_build.py",kind="dense")


def real(m,n,q,arm="new"):
    return one("model_baselines",study="kv_history",arm=arm,model=m,length=n,chunk=q)


def model(b):
    table=[]
    for k,name in MODEL.items():
        for n in (512,2048):
            branches=[real(k,n,q) for q in (1,2,128)]
            stats=one("git_attention_projection",arm="new",model=k,length=n,chunk=1)
            table.append((name,n,stats["count"],stats["heads"]+" / "+stats["kv"],stats["d"],
                          *(pct(x["ratio"]) if yes(x,"valid_all") else "未通过" for x in branches)))
    pairs=rows("kv_fidelity",phase="full",arm="new",valid=1)
    assert len(pairs)==23 and all(x["git_material"]==x["extracted_material"] for x in pairs)
    gaps=[abs(float(x["gap_pp"])) for x in pairs]
    assert fmt(median(gaps))=="0.31" and fmt(max(gaps))=="1.64"
    for s in ("kv_history","attention_scope"):
        vals=rows("model_baselines",study=s,primary=1)
        assert [sum(z["every"]==k for z in vals) for k in ("slower","faster","invalid")]==[12,11,1]
        invalid=one("fidelity",study=s,model="smol17",length=2048,chunk=2,arm="new")
        assert invalid["all"]=="baseline"
    b.add("models","kv-model","只用一个模型，会错过哪种方向？",f"""
    用同一批 Multi-News 文档测四个模型。先在原生实现上构造历史，再用所测版本在每层写入末尾的 1、2 或 128 个 token，并完成整次前向。固定同一文档和最后位置，因此查询长度增加时，预先构造的历史相应缩短。

    ### 全换后整模相对耗时，Git 后端与原有 CUDA 写入

    {tab("模型|总长|层数|Q / KV 头|头维|查询 1|查询 2|查询 128",table)}

    每个模型有两种长度、三种后缀。FP16、批量 1、页大小 32。8 个单 token 设置全部确认变慢。2 个 token 的 7 项有效比较全部加速。查询 128 个 token 时，两个 Qwen 在两个长度上都变快，另两个模型在两个长度上都变慢。这里头数和头维同时改变，单看这一表不能认定某一个参数造成了差异。

    ### 用相同输入复核提取实现

    另一次实验使用公开任务中的注意力实现，配合视图拷贝写入缓存。23 个通过检查的设置，提取版与 Git 版的全换判断全部一致。两种来源的相对变化相差的绝对值，中位数 0.31 个百分点，最大 1.64 个百分点。这是同一个 PR 的实现核对。

    **保留失败。** SmolLM2 总长 2,048、查询 2，有一条确认请求的旧版输出对原生参考的相对 L2 为 0.00551，超过 0.005。新版该组最大误差约 0.00197。两次实验都不对这一设置判定方向。所有结果限于显式选择这个 Triton 后端的一次缓存前向。
    ""","CACHE.md ATTENTION.md kv_fidelity git_attention_projection model_baselines fidelity",kind="dense")

    grid=[]
    for q in (1,2,128):
        x=one("git_attention_projection",model="q25_3",length=2048,chunk=q,arm="new")
        grid.append((q,fmt(x["old_ms"]),pct(x["first"]),pct(x["half"]),pct(x["even"]),
                     pct(x["full_ratio"]),fmt(x["slope_us"],1,signed=True)))
    curves=rows("git_attention_projection",arm="new",valid=1)
    good=[x for x in curves if yes(x,"slope_valid")]
    assert len(curves)==23 and len(good)==22 and all(float(x["median_r2"])>.985 for x in good)
    assert one("fidelity",study="kv_history",model="smol17",length=512,chunk=128,arm="first4")["held"]=="candidate"
    assert sum(abs(float(x["residual_pp"]))<1 for x in curves)==22
    assert len(rows("position",study="kv_history",start="half",kind="residual",material="inside"))==23
    b.add("models","kv-repeat","重复调用，能否从半网推到全网？",f"""
    Qwen2.5-3B 有 36 层。固定总长为 2,048，按前向顺序切换前 1、2、4、8、18、27 或 36 层。另取交替的 18 层作为相同数量下的对照。三种后缀分别与各自的全旧前向比较。

    {figure(figures.attention_prefix(),"纵轴为整模耗时相对全旧版本的变化。右侧为查询长度与全换结果。零层为参照点。其余标记为实测，线段只连接相邻测量。")}

    {tab("查询|旧版 ms|首层|前一半|交替一半|全换|每层斜率 μs",grid)}

    **代价逐层累积。** 单 token 时，首层点估计慢 1.29%，区间跨过 1% 的线。全换后确认慢 47.22%。查询长度改为 2 时，旧版从约 15 ms 变成 124 ms，全换可缩短约 82%。两组百分比有不同的分母。

    23 个有效的全换设置中，前半替换的效应与全换效应的一半相差都在 ±1 个百分点以内。SmolLM2 总长 512、查询 128 时，只换前 4 层有一次参考误差 0.00515 超限，因此只用其余 22 个完整设置拟合直线。按请求拟合耗时差对层数的斜率与截距，各设置确认请求的 R² 中位数均超过 0.985。
    ""","git_attention_dose git_attention_fits git_attention_projection position fidelity",kind="dense")

    plans=[]
    for k,name in MODEL.items():
        for n in (512,2048):
            x=one("layout_summary",model=k,length=n,chunk=1)
            effect=one("layout_effects",model=k,length=n,chunk=1,phase="full",effect="v_new_k_new")
            assert yes(x,"valid") and yes(x,"aa_ok") and yes(x,"op_positive") and yes(x,"update_positive")
            hybrid=real(k,n,1,"hybrid")
            plans.append((name,n,pct(real(k,n,1)["ratio"]),pct(hybrid["ratio"]),
                          fmt(effect["delta"],1),fmt(effect["pp"],2),
                          fmt(effect["pp_lower"])+" – "+fmt(effect["pp_upper"])))
    b.add("models","kv-restore","恢复旧 V 后，8 组单 token 请求怎样变化？",f"""
    针对单 token 的 8 项损失，对所有层同时恢复旧 V。保留新 K、新算法和相同的逻辑前缀，实际写入并读取后缀。N 和 H 分别表示合并实现和恢复旧 V 的实现，相对变化都以 O 的整步时间作分母。

    {tab("模型|总长|N|H|N−H μs|百分点|区间外沿",plans)}

    N−H 直接在同一配对块内相减，再按请求汇总。百分点列用原版时间归一化，外沿取两轮确认区间的最外侧端点。三处单层测量独立完成。8 个设置的首、中、末层在只读及读写两种模式下，N−H 的确认区间均在零以上。

    ### 能消除多少损失？

    8 项的 H 点估计都在 +1% 以下。使用两份旧分母后，2 项确认加速超过 1%，3 项区间完全落在 ±1% 内，另 3 项仍不确定。后一类包括 TinyLlama 的短历史，不能断言它已完全消除损失。

    **恢复的时间可能大于原始损失。** Qwen2.5-3B 长历史中，使用新 V 增加约 7.46 ms，而另两步合计节省约 2 个百分点。即使新旧端点只差 47.22%，N−H 也可达 49.25 个百分点。按均值计算的消除比例会超过 100%，不应把它截断。

    用筛查轮的首、中、末层读写差值中位数乘以层数，预测全换相对 O 的变化。在全部 23 个有效设置中，22 个绝对误差不到一个百分点。最大偏差是 SmolLM2 总长 2,048、查询 128，估计多了 7.85 个百分点。
    ""","LAYOUT.md layout_effects layout_summary layout_means git_attention_projection",kind="dense")

    cross=[]
    for m,title in MODEL.items():
        for q in (1,128):
            x=one("layout_summary",model=m,length=2048,chunk=q)
            cross.append((title,q,*(fmt(x[k],2,signed=True) for k in
                         ("v_old_k_new","v_new_k_new","code_v_interaction","revert_v","total"))))
    b.add("models","kv-interaction","V 布局的代价，取决于谁来读",f"""
    固定新 K，比较换 V 在两种算法上的条件效应。旧算法测 B−K，新算法测 N−H。它们的差值衡量算法与 V 的交互。一次换 V 的效果若不依赖算法，这个差值应接近零。

    ### 总长 2,048 的写后读前向，单位为旧版时间的百分点

    {tab("模型|查询|旧算法换 V|新算法换 V|交互|H 相对 O|N 相对 O",cross)}

    **单 token 时，两种读算法提供相近证据。** 即便沿用旧算法，使用新 K 后再切换 V，也会出现很大的损失。固定新算法时，换 V 的效果相近。

    **128 个 token 时，不能将同一个布局代价套在两种算法上。** 在 TinyLlama，沿用旧算法换 V 仅约 0.05 个百分点，新算法下约 53.69 个百分点。SmolLM2 也出现超过 50 个百分点的交互。即使恢复旧 V，SmolLM2 仍有约 2.58% 的损失。

    ### 报告分解时保留顺序

    沿 O → K → H → N，先换 K，再换算法，最后换 V。另一种顺序是 O → K → B → N。两条路径分别在每个配对块和每轮算术平均的 μs 尺度上核对，总差值一致。各列单独取中位数后未必严格可加。交互是同一块内的四项对照，不能简单相减两个已四舍五入的中位数。
    ""","LAYOUT.md layout_effects layout_means layout_summary",kind="dense")


def precision(b):
    projection=rows("cache_dtype_projection",primary=1)
    assert (sum(int(q["changed"]) for q in projection),sum(int(q["elements"]) for q in projection))==(854,202985472)
    assert max(float(q["maximum"]) for q in projection)==2**-25
    a="cache_dtype_agreement"
    c="cache_dtype_comparisons"
    errors=[]
    results=[]
    for dt,t,n in [("bfloat16","BF16",5),("float16","FP16",48)]:
        r=rows(a,dtype=dt)
        assert len(r)==48 and max(float(x["shift_rel"]) for x in r)<1e-10
        assert all(float(x[q+"_drift"])==0 for x in r for q in ("old","new"))
        for k in ("pass2","common2","pass2_double","common2_double"):
            assert sum(yes(x,k) for x in r)==n
        errors.append((t,*(fmt(1000*median(float(x["common_"+q]) for x in r),3)
                         for q in ("rounded","old_to_double","new_to_double","pair")),f"{n} / 48"))
        for phase in ("read","combined"):
            for prep in ("repeat","evict"):
                v=rows(c,dtype=dt,phase=phase,prep=prep,arm="new",baseline="old")
                assert len(v)==16
                if dt=="float16":
                    assert all(yes(x,"valid2") and yes(x,"harm2" if x["query"]==QUERIES[0] else "gain2") for x in v)
                elif phase=="combined":
                    assert not any(yes(x,"valid2") for x in v)
    def query(cache,heads,i,arm,base="old"):
        z=one(c,cache=cache,heads=heads,dtype="float16",phase="combined",prep="evict",
              arm=arm,baseline=base,query=QUERIES[i])
        assert yes(z,"valid2")
        return z
    for i,cache in enumerate(CACHES):
        for h in (8,16):
            r=[query(cache,h,0,key) for key in ("aa","new","value","hybrid")]
            results.append(("甲" if not i else "乙",h,*(fmt(z["ratio"],3) for z in r),
                            fmt(query(cache,h,1,"new")["ratio"],3)))
            assert float(r[3]["high"])<1 and float(r[2]["low"])>2
            assert yes(query(cache,h,0,"force_new","force_old"),"harm2")
    b.add("mechanism","kv-dtype","提高精度要求，还能重现这次反转吗？",f"""
    用同一批随机数在两种精度下比较写后读。另用 FP64 显式按页取数、构建因果掩码，算出密集参考。原 BF16 误差的三次复现均与历史日志相同。把参考计算由 FP32 换为 FP64，没有改变两端通过 0.002 的次数。

    ### 固定输入值后，两端同时通过才计一次

    {tab("输出|仅舍入|旧版|新版|新旧之差|两端均合格",errors)}

    每项三轮，共 48 次。前四列误差以千分之一为单位，取相对 L2 中位数。前三列相对 FP64，第四列相对旧版。仅将 FP64 输出转为 BF16 的误差已接近门槛。不能用几列中位数相减推断内部计算的误差。

    **精确转存的限制。** 首次试运行发现接近零的少数 BF16 数无法原样转入 FP16。正式运行前修订，先转为 FP16 再转回 BF16，验证两份输入同值且 FP32 参考一致。包含未读页的 202,985,472 个原始元素中 854 个改变，最大绝对差 2⁻²⁵。实际读取后，FP64 参考的相对变化均小于 10⁻¹⁰。

    ### 新测 FP16 的结果，按 0.002 复核

    {tab("总长|头数|重复旧版|合并版|只换 V|恢复旧 V|增加 1 个 token",results)}

    表中均为相对旧版的耗时，前四列使用三个单 token 查询，最后一列用 (1, 1, 2) 的新旧比较。四项恢复旧 V 后，两轮区间上界都低于 1。只触发空分支，四项回归仍在。

    **16 项都可判定，4 项回归、12 项加速。** 切换到只读或紧邻重放，分类不变。两种精度的计时在不同批次进行，BF16 沿用原数据。这里复核机制能否在更严的数值条件下成立。
    ""","CACHE_DTYPE.md PRECISION.md cache_dtype_agreement cache_dtype_projection cache_dtype_comparisons",kind="dense")
