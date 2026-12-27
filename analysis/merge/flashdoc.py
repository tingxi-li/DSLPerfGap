"""The overlap between short-prefill shape controls and the two historical model integrations."""
from book import TABLES,figure,fmt,one,pct,rows,tab,yes
from deploydoc import pr
import figures

DIMS={"source":"8 / 2 / 128","q3":"16 / 8 / 128","qwen":"14 / 2 / 64"}
LABELS={"source":"原几何","q3":"Qwen3","qwen":"Qwen2.5"}


def choose(q,family="source",arm="new",base="old",phase="single",mode="aligned"):
    return one("flash_tiles_summary",q=q,family=family,start=base,end=arm,mode=mode,
               phase=phase,stage="causal" if mode=="aligned" else "stride")


def kernels(b):
    if not (TABLES/"flash_tiles_steps.csv").exists():
        return
    obs=rows("flash_tiles_checks")
    assert len(obs)==238*7*3
    count=sum(yes(r,"valid") for r in obs)
    points={}
    for k in DIMS:
        for q in (63,64,65,66):
            for arm in ("new","narrow"):
                x=choose(q,k,arm)
                assert yes(x,"valid") and int(x["ctas"])==int(x["h"])
                assert (int(x["old_masked"]),int(x["new_masked"]))==(1+int(q>64),1)
                points[k,q,"old"]=float(x["old_us"])
                points[k,q,arm]=float(x["new_us"])
    seq=[]
    for k in DIMS:
        for mode in (["aligned","dense","fixed"] if k=="source" else ["aligned"]):
            kw=dict(family=k,mode=mode,phase="single",stage="causal" if mode=="aligned" else "stride",left=64,right=65)
            x=one("flash_tiles_steps",start="old",end="new",**kw)
            z=one("flash_tiles_steps",start="old",end="narrow",**kw)
            span=lambda r:f'[{fmt(r["excess_lo"],1)}, {fmt(r["excess_hi"],1)}]'
            seq.append((DIMS[k],{"aligned":"补齐","dense":"连续","fixed":"定长"}[mode],
                        fmt(x["jump_start"],1,signed=True),fmt(x["jump_end"],1,signed=True),span(x),
                        fmt(z["jump_end"],1,signed=True),span(z)))
    b.add("mechanism","flash-edge","预填充从 64 到 65 个词元，谁多做了一轮？",f"""
    {pr(3465,"LMDeploy #3465")} 针对长上下文调整注意力的启动参数。固定因果掩码、单个请求、FP16、查询分块 128。旧版每次循环处理 64 个键值，合并版处理 128 个。第 65 个词元到来时，启动网格不变，旧版的掩码循环从一次变两次，合并版仍执行一次。每组输入的相同前缀经过逐字节摘要复核。

    {figure(figures.flash_edge(points),"横轴为查询词元数。三个小图标出查询头数、键值头数和头维度。点在水平方向略微错开。")}

    ### 多一个词元增加的耗时

    {tab("头数和维度|存储|旧|新|旧减新区间|还原|旧减还原区间",seq,"llrrrrr")}

    单位为 μs。还原只把键值宽度改回 64，保留其他新配置。每个增量取后两轮中位时间差的均值。差之差区间用 238 个输入、7 个实现、两种计时与两轮确认的同时界限传播。区间含零时无法区分两次增量。各行都是合成张量。

    补齐按 64 向上取整再加一页，定长将头间距固定到 8448 个词元，连续只分配实际长度。定长对照消除了头间距随长度改变这一因素。{count} / {len(obs)} 个实现与输入检查通过，计时前后的图重放还需复现输出。
    ""","FLASH_TILES.md flash_tiles_grid.csv flash_tiles_checks flash_tiles_summary flash_tiles_steps",kind="dense")

    sample=choose(64)
    where={t["arm"]:t for t in rows("flash_tiles_checks",run=1,index=sample["index"])}
    values=[]
    for k,label in [("old","旧版"),("pipe","只改流水级"),("warp","只改线程束"),("narrow","还原分块"),
                    ("wide","还原线程束"),("new","合并版")]:
        t=where[k]
        def elapsed(q):
            if k=="old":
                return float(choose(q)["old_us"])
            start={"wide":"pipe"}.get(k,"old")
            return float(choose(q,arm=k,base=start)["new_us"])
        values.append((label,t["BLOCK_N"],t["num_warps"],t["num_stages"],t["regs"],t["spills"],
                       *(fmt(elapsed(q),1) for q in (64,65,4096))))
    horizons=[]
    for k in DIMS:
        for ph,name in [("single","单次"),("series","连续")]:
            v=[choose(q,k,phase=ph) for q in (63,64,65,128,129,4096)]
            horizons.append((DIMS[k],name,*(pct(x["ratio"],1) for x in v)))
    b.add("mechanism","flash-params","分块宽度、线程束数和流水级需要一起看",f"""
    实际旧版与合并版同时改了三项配置。下面保持查询几何 8 / 2 / 128，取六种组合。每项单独计时，前面先写 256 MiB 缓冲区。N 是键值分块宽度，末三列是对应词元数下的单次时间，单位为 μs。

    {tab("配置|N|束数|级数|寄存器|溢出报告|64|65|4096",values)}

    资源列取 64 个词元时第一确认轮编译产物的每线程寄存器量与 n_spills 字段。后者是静态报告，不能解读为执行期间的访存次数。区分“只把线程束数改回去”和“一起改回原参数”，两者的工作划分和资源约束不同。

    ### 同组输入，换两种计时

    {tab("头数和维度|方式|63|64|65|128|129|4096",horizons,"llrrrrrr")}

    这里比较合并版相对于旧版的耗时变化。连续模式先运行一次该实现，再连续提交八次取均值。计时前的访问、调用间隙和时间分辨率一起改变。数值均为两轮点估计的均值，不能据一列超过 20% 就判为已确认回归。

    这次实验有七个随机交错的实现，开发筛查中只有旧版、旧版副本和合并版。短调用的差异可能来自上一个实现的影响。对照测量会把前一次调用也固定下来。
    ""","FLASH_TILES.md flash_tiles_checks flash_tiles_summary flash_tiles_runs PREDECESSOR.md",kind="dense")

    edges=(64,128,192,256)
    def steps(mode="aligned",timer="series",arm="new"):
        return rows("flash_tiles_steps",phase=timer,mode=mode,start="old",end=arm,
                    stage="causal" if mode=="aligned" else "stride")
    def pair(kind,i):
        t,=[z for z in steps() if z["family"]==kind and int(z["left"])==i]
        assert int(t["right"])==i+1
        return t
    def signed(v):
        return fmt(v,2,signed=True)
    def bounds(v):
        return f'[{fmt(v["excess_lo"],2)}, {fmt(v["excess_hi"],2)}]'
    shown=[]
    for i in edges:
        z=pair("source",i)
        assert all(pair(typ,i)["direction"]==("above" if i%128 else "below") for typ in DIMS)
        shown.append((f'{i} → {i+1}',signed(z["jump_start"]),signed(z["jump_end"]),bounds(z),
                      bounds(pair("q3",i)),bounds(pair("qwen",i))))
    controls=[]
    for label,mode,arrival in [("补齐","aligned","new"),("定长","fixed","new"),
                              ("连续存储","dense","new"),("旧版副本","aligned","aa")]:
        samples={int(t["left"]):t for t in steps(mode,arm=arrival) if t["family"]=="source"}
        controls.append((label,*(signed(samples[i]["excess"]) for i in edges),
                         f'{sum(t["direction"]!="unresolved" for t in samples.values())} / {len(samples)}'))
    fixed=steps()
    solo=steps(timer="single")
    dup=steps(arm="aa")
    assert len(fixed)==len(solo)==len(dup)==30
    tags=lambda g:sum(t["direction"]!="unresolved" for t in g)
    assert (tags(fixed),tags(solo),tags(dup))==(12,2,0)
    b.add("mechanism","flash-series","四个边界，两种方向",f"""
    设增量为添加一个词元后的时间减去原时间。**旧版增量减去新版增量**为正时，旧版在这一步多付出时间。它回答哪一版对这个变化更敏感。即使差值为正，新版也可能在两个长度上都较慢。

    ### 连续执行，每次调用的时间变化

    {tab("相邻长度|旧增量|新增量|原几何差值区间|Qwen3 几何|Qwen2.5 几何",shown,"lrrlll")}

    单位为 μs。前两列增量只对应原几何，后三列为三种几何的差值区间。先连续执行同一实现八次，再按单次摊分。沿用前页保守界限，跨长度使用各自的区间。原几何为 8 / 2 / 128，模型名只标记合成输入的头数和维度。

    ### 改用相同头间距，方向仍交替

    {tab("原几何对照|64 → 65|128 → 129|192 → 193|256 → 257|可区分",controls)}

    末列覆盖原几何全部十对相邻长度。定长对照将头间距固定为 8448。旧版副本一行比较两份独立捕获的旧版。三种几何的 30 对中，恰好四个边界各三组可区分。其余 18 对与全部 30 对旧版副本的区间都包含零。

    在 64 和 192 后，旧版增加一轮带掩码的循环，新版的次数不变。在 128 和 256 后，两版同时跨过查询分块边界，启动的线程块数也增加。后一类跳变不能单独归因于键值分块。

    > **计时情境会影响可见性**　按原计划的单次测量，在同样 30 对里只有原几何与 Qwen3 几何的 192 → 193 能区分增量。连续执行还改变了前序访问与计时粒度。两套结果都保留。
    ""","FLASH_TILES.md flash_tiles_grid.csv flash_tiles_steps flash_tiles_draws",kind="dense")
