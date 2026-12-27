"""Additional controls on reference choice, tiling and quantized inference."""
from collections import Counter
from statistics import mean,median

from book import TABLES,fmt,one,pct,rows,tab,yes

PLANES=(("evict","单次"),("repeat","重复"))
LOGICAL=((952,"Argmax"),(12858,"All"),(12859,"Any"))
PRECISION=(("float32","FP32"),("float16","FP16"),("bfloat16","BF16"))


def total(group,field):
    return sum(int(t[field]) for t in group)


def value(x,k,precision=2):
    return fmt(x[k],precision) if x.get(k) else "—"


def reduction(b):
    if not (TABLES/"reduce_bounds.csv").is_file():
        return
    data=[]
    for p,name in LOGICAL:
        for prep,label in (("publication","公开值"),("do_bench","原计时器"),*PLANES):
            def row(vs):
                return one("reduction_summary",pr=p,dtype="all",run="" if prep=="publication" else 0,
                           prep=prep,vs=vs)
            torch=row("torch")
            x=row("old") if prep!="publication" else None
            data.append((p,label,torch["valid"]+" / "+torch["total"],fmt(torch["geo"],3),
                         torch["alerts"],torch["joint_gate"],*(("—",)*3 if not x else
                         (fmt(x["geo"],3),x["alerts"],x["joint_gate"]))))
    b.add("changes","reduce-baseline","相对于库的加速，能否证明这次改动更快？",f"""
    FlagGems 的 #952 为 Argmax，#12858 为 All，#12859 为 Any。将三份公开表的 170 个尺寸与类型在本机重建。每组 17 种形状，多维输入沿轴 1 归约，一维取全张量。公开表以 PyTorch 为基准。本机在相同输入上同时测两版和 PyTorch。

    {tab("PR|计时|有效|对库|报警|通过|对父版|报警|通过",data)}

    表中均为几何平均加速。报警指新版对该参照慢逾 20% 的输入数。全部有效、平均达到 1.10 倍且无报警记 1。除原表外使用本机首轮。原计时器复现 Triton do_bench，#952 使用仓库默认参数。单次和重复以 CUDA 图回放同一批张量。

    三个工作都未把自己历史上的父版作为原表分母。这里把研究规则分别施加到原表和重建测量。作者机器、调用入口和原始张量并不完全可知。公开输入有重复使用，未加入独立留出测试。
    ""","REDUCTIONS.md public_reductions.csv reduction_summary reduction_comparators",kind="dense")
    checks=[]
    for p,name in LOGICAL:
        for prep,phase in PLANES:
            for scope,desc in (("normal","原形状"),("all","含变体")):
                if p==952 and scope=="all":
                    continue
                q=one("reduce_bounds",kind="reference",pr=p,prep=prep,scope=scope)
                checks.append((name,phase,desc,q["n"],q["valid"],q["torch_gain"],q["torch_loss"],
                               q["gain"],q["loss"],q["miss"],q["opposite"],q["strict_opposite"]))
    b.add("changes","reduce-matched","同一个输入，更换参照后结论会反转吗？",f"""
    同一张量做两种配对。库快、库慢以 PyTorch 为分母，父快、父慢以两个父版副本为分母。漏指相对父版确认回归，对库未确认回归。反指一边确认加速、一边确认回归，严反还要求通过同时界。

    {tab("算子|准备|输入|数|稳|库快|库慢|父快|父慢|漏|反|严反",checks)}

    含变体行包括原形状，再为 6 个 FP16 张量各加 6 种决定结果的位置分布。全组检查精确输出与父版重复。每种准备各用两个确认进程、每轮 31 个配对块。确认加速要求区间上端低于 1/1.10，回归要求下端高于 1.20。

    **Any 的 8 个反转都来自变体。** 合并版在这 8 个输入上比父版快，却比 PyTorch 慢。单次与重复都能确认。反过来看，表中没有相对父版已确认回归的输入，无法用它来估计漏检率。

    严格检查还覆盖后页所有分块干预。同一进程内假定计时块独立。排除未通过检查的尝试，保留计划数。相对库的成绩与提交造成的变化回答不同的问题。
    ""","REDUCTION_BOUNDS.md reduction_controls reduce_reference reduce_bounds",kind="dense")
    tiles(b)


def tiles(b):
    selected=[]
    for m in (1,16):
        for k in (64,127,128,129,256,512):
            r=one("reduce_axes",phase="noninner",m=m,n=4096,k=k,prep="evict")
            v=[one("reduce_tiles",m=m,n=4096,k=k,prep="evict",arm=f"k{w}n512") for w in (1,4,16,64)]
            selected.append((m,k,r["width"],r["old_grid"],r["new_grid"],value(r,"ratio"),
                             *(value(t,"base_ratio") for t in v)))
    b.add("mechanism","reduce-tile","Argmax 沿中间维归约，改列分块能否消除回归？",f"""
    FlagGems #952 沿中间轴归约连续的 [M, 4096, K] 张量，各输出都有唯一最大值。每次保留原输入，直接调用同一个新内核，相邻四列分别固定每块 1、4、16、64 列。固定每块归约 512 行、4 个 warp。数字是相对父版的耗时倍数。

    {tab("M|K|默认列|旧块|新块|默认比|1 列|4 列|16 列|64 列",selected)}

    **固定 K 为 128。** M 为 1 时，程序数从 128 减到 1，耗时增至父版的 7.50 倍。把每块列数降到 4 并改成每块 512 行，耗时比降到 1.46。把 M 提到 64，默认配置只需父版的 29.5%。

    父版程序数为 ⌈M/4⌉ × K。合并版为 M × ⌈K/默认列⌉。表中用单次图回放。分块还会影响访存方式和每个程序所需资源，单靠程序数不能分解各自贡献。列数 127 和 129 用来核对 128 附近的情况。
    ""","REDUCTIONS.md reduction_tile reduce_axes reduce_tiles",kind="dense")
    totals=[]
    axes=[]
    for prep,label in PLANES:
        for arm in ("k1n512","k4n512","k16n512","k64n512","k128n256"):
            q=one("reduce_bounds",kind="tiles",arm=arm,prep=prep)
            totals.append((label,arm[1:].replace("n"," × "),*(q[k] for k in
                           ("valid","loss","recovered","additional","gain","preserved","strict_recovered"))))
        for tag in ("leading","trailing"):
            q=one("reduce_bounds",kind="axes",phase=tag,prep=prep)
            axes.append((label,"首轴" if tag=="leading" else "末轴",q["n"],q["valid"],q["loss"],q["gain"]))
    b.add("mechanism","reduce-recover","用同一分块处理 52 个输入，得到什么又失去什么？",f"""
    四个 M，三种归约长度，四个 K，另加四个邻近点。各行只计通过对照要求的设置。慢、快指原合并版。消除要求相对合并版加速超过 1.10 倍，且相对两份父版的上界均低于 1.20。新增要求原来可排除 20% 回归而现在确认回归。严列给出同时校正后消除的个数。

    {tab("准备|列 × 行|可比|慢|消除|新增|快|保留|严",totals)}

    **4 × 512 在两种准备下保留全部确认加速点。** 单次消除 17 / 23 个回归，重复消除 14 / 17 个。进一步降到每块 1 列，单次多消除 1 个，却无法确认保留原来的 23 个加速点。

    M 为 1 时，还在相同值上分别调用二维首轴和转置后的末轴入口，排除转置准备。它们给出同样的索引，改变了布局和执行路径。

    {tab("准备|归约轴|设置|可比|慢|快",axes)}
    ""","REDUCTION_BOUNDS.md reduce_bounds reduce_axes reduce_tiles",kind="dense")


def split(b):
    if not (TABLES/"split_counts.csv").is_file():
        return
    assert len(rows("split_summary"))==42*2*20
    controls=[("old","new"),("old","read"),("old","write"),("read","new"),("write","new"),
              ("extracted_old","extracted_new")]
    def cell(dt,h,prep,pair):
        a,z=pair
        return one("split_summary",t=4096,dtype=dt,h=h,offset=0,prep=prep,baseline=a,arm=z)
    def cost(q):
        return fmt(q["ratio"],3)+("↑" if yes(q,"harm") else "↓" if yes(q,"gain") else "") if yes(q,"valid") else "—"
    results=[]
    for dt,name in PRECISION:
        for prep,tag in PLANES:
            for h in (1024,4096):
                q=rows("split_interactions",t=4096,h=h,dtype=dt,offset=0,prep=prep)
                assert len(q)==3
                valid=all(yes(x,"valid") and yes(x,"stable") for x in q)
                gap=mean(float(x["interaction_pp"]) for x in q if x["run"]!="0")
                results.append((name,tag,h,*[cost(cell(dt,h,prep,p)) for p in controls],fmt(gap,1,signed=True) if valid else "—"))
    builds=rows("split_rebuild")
    assert len(builds)==6 and all(t["n"]==t["identical"] for t in builds)
    b.add("mechanism","int8-split","一次合入同时改读和写，谁造成了代价？",f"""
    [vLLM #20331](https://github.com/vllm-project/vllm/pull/20331/files) 同时修改归约读取和对齐后的写回。公开提取任务缺少后者。按 Git 合并版分开这两段改动，得到原版、仅读、仅写、两者都改四个版本。另保留提取任务自己的一对实现。

    {tab("类型|模式|宽|两者|仅读|仅写|加写|加读|提取|交互",results)}

    表中固定 4,096 行、无偏移、对称 INT8 量化。两者、仅读、仅写都对 Git 父版。加写以仅读为基线，加读以仅写为基线。对三轮配对耗时比的中位数再取中位数。↑ 和 ↓ 由后两轮各自确认回归或加速，— 表示不可比。

    **读取改动的方向随精度变化。** 行宽 4,096，单次调用 FP32 仅读版本增时 34.3%，FP16 反而减时 19.8%。两者的仅写版本都在父版附近。

    交互在每个计时块内用两者减仅读再减仅写，加回父版，除以父版，单位为百分点。六个新构建的干预分别在两个目录重编，设备段一致。各行是同一改动的诊断，没有多重比较修正。
    ""","SPLIT.md split_summary split_interactions split_rebuild split_code",kind="dense")
    cards=[]
    for dt,name in PRECISION:
        for h in (1024,4096):
            fields=[("old","new"),("new","width4"),("new","width8"),("new","consecutive"),
                    ("new","striped"),("consecutive","striped")]
            cards.append((name,h,*[cost(cell(dt,h,"evict",p)) for p in fields]))
    counts=[]
    for dt,name in PRECISION:
        for prep,label in PLANES:
            for category,title in (("aligned","可达"),("negative","不可达")):
                q=one("split_counts",dtype=dt,prep=prep,baseline="consecutive",arm="striped",category=category)
                counts.append((name,label,title,q["n"],q["valid"],q["gain"],q["harm"],q["close"]))
    b.add("mechanism","int8-lanes","保持读取线程和元素数，改变索引分配",f"""
    连续版中线程组 i 读取 16i+j，条带版改为 i+jH/16。H 为行宽。两版都显式展开，每个活动读取者均分配 16 个位置。前表为单次调用。原比为 Git 新旧比，4、8、连续和条带各自对合并版。末列直接比较两种映射。

    {tab("类型|宽|原比|4|8|连续|条带|条带/连续",cards)}

    {tab("类型|模式|改动分支|总计|可比|快|慢|界内",counts)}

    可达时条带版单次快于连续版 16 / 24，重复 19 / 24。偏移或不整除使改动不可达，18 个对照在两种准备下均落在 (1/1.05, 1.05) 内。未读取硬件计数器。
    ""","SPLIT.md split_counts split_runs split_summary split_build.py",kind="dense")


def nf4(b):
    if not (TABLES/"bnb/nf4_path.csv").is_file():
        return
    data=rows("bnb/nf4_path")
    eager=rows("bnb/nf4_eager")
    assert len(data)==54 and len(eager)==24
    models={1746:("tiny","qwen"),1949:("tiny","qwen","q3","smol17")}
    def effect(x,a):
        z=x.get(a+"material")
        return pct(x[a+"ratio"],1,unit=False)+{"1":"↑","-1":"↓","0":"","":"?"}[z] if z else "—"
    entries=[]
    def sequence(p,m):
        a=[t for t in data if t["model"]==m and int(t["pr"])==p]
        assert len(a)==9
        sizes={max(int(v["size"]),int(v["batch"])):v for v in a}
        assert sorted(sizes)==[1,2,4,5,16,32,64,128,512]
        return list(v for _,v in sorted(sizes.items()))
    for p in models:
        for m in models[p]:
            a=sequence(p,m)
            entries.append((p,m,a[0]["n"],*[effect(x,"all_") for x in a]))
    summary=[]
    for p in models:
        group=[t for t in data if int(t["pr"])==p]
        for arm,desc in (("first","第一处"),("quarter","四分一"),("half","一半"),("all","全部"),
                         ("two","选两类"),("select","选全部类")):
            counts=Counter(t[arm+"_material"] for t in group)
            summary.append((p,desc,len(group),total(group,arm+"_swapped"),total(group,arm+"_switched"),
                            counts["1"],counts["-1"],counts["0"],counts[""]))
    b.add("models","nf4-choice","局部校准能帮助量化投影的替换决策吗？",f"""
    bitsandbytes [#1746](https://github.com/bitsandbytes-foundation/bitsandbytes/pull/1746) 和 [#1949](https://github.com/bitsandbytes-foundation/bitsandbytes/pull/1949) 分别对自己的父版，重建两套原始调用器。每块七处 NF4 投影，排除语言模型头。表中为整模前向。换位为总替换次数，换路指替换后实际走不同分支的次数。

    {tab("PR|范围|设置|换位|换路|慢|快|其余|缺",summary)}

    两个选择方案只用首轮校准。按矩阵元素数乘以调用次数挑前两类或全部类，单测加速至少 1.05 倍且节约至少 1 µs 才替换这一类。复测输入独立，选择不再改变。

    在 #1949 全换确认变慢的 17 个设置中，选两类后 6 个确认加速，10 个没有换任何位置，1 个替换后未定。全换时确认加速的 11 个中只有 8 个仍确认加速。

    快和慢要求两轮区间越过 ±1%，旧版重复漂移小于 1%。其余包含无法确定，缺为未过数值或漂移要求。#1949 为事后选择的外部案例，不增加原样本数。
    ""","BNB.md bnb/nf4_path bnb_scope.py",kind="dense")
    wall=[]
    for p in models:
        for m in models[p]:
            z=[t for t in eager if t["model"]==m and int(t["pr"])==p]
            a=sorted(z,key=lambda t:max(int(t["size"]),int(t["batch"])))
            assert len(a)==4
            wall.append((p,m,*[effect(t,"") for t in a]))
    b.add("models","nf4-context","同一批 NF4 权重，解码、预填充与同步调用",f"""
    每格为全换后整模耗时变化的百分数。↑ 确认慢，↓ 确认快，— 表示不可比。前表是 CUDA 图。列 1 到 64 指并行解码批量，固定 128 个缓存位置。128 和 512 指批量 1 的提示长度。

    {tab("PR|模型|位置|1|2|4|5|16|32|64|128|512",entries)}

    {tab("PR|模型|解码 1|解码 4|解码 16|预填 128",wall)}

    改动 #1949 在 4 个模型的解码批量 16 和预填 128 上都有相反结果。图回放确认慢，普通调用确认快。两种测量还换了计时方法，尚不能把差异归因于执行方式。

    后表为显式同步的普通调用。tiny、qwen、q3、smol17 分别是 TinyLlama、Qwen2.5‑0.5B、Qwen3‑0.6B 与 SmolLM2‑1.7B。量化前后核对两版的编码、尺度、码本和重建权重。#1746 要求输出完全一致。#1949 用投影和输出各自的相对 L2 容差。量化相对 FP16 的误差另计。
    ""","BNB.md bnb/nf4_eager bnb/nf4_path bnb/nf4_eager_runs",kind="dense")
    nf4_outputs(b)


def nf4_outputs(b):
    out=[]
    for p in (1746,1949):
        for arm,label in (("first","第一处"),("all","全部"),("two","选两类"),("select","选全部类")):
            q=rows("bnb/bnb_scope_checks",pr=p,phase="full",arm=arm)
            n=total(q,"n")
            stats=rows("bnb/bnb_scope_summary",pr=p,phase="full",arm=arm)
            stable=[x for x in stats if yes(x,"valid") and yes(x,"stable_aa")]
            assert len(q)==len(stats) and total(q,"valid")==n
            out.append((p,label,len(q),len(stable),n,total(q,"exact"),total(q,"strict"),
                        fmt(max(float(x["pair_l2"]) for x in q),5),total(q,"predictions"),
                        total(q,"predictions")-total(q,"same_top1")))
    crossed=[]
    for x in rows("bnb/nf4_eager",pr=1949):
        if x["graph_material"]=="1" and x["material"]=="-1":
            v=one("bnb/bnb_scope_checks",pr=1949,phase="full",arm="all",
                  model=x["model"],size=x["size"],batch=x["batch"])
            crossed.append((x["model"],max(int(x["batch"]),int(x["size"])),pct(x["graph_ratio"],1),
                            pct(x["ratio"],1),v["n"],v["exact"],v["same_top1"],v["predictions"]))
    assert len(crossed)==8
    b.add("models","nf4-scores","全换和选择性替换，哪些预测真的一致？",f"""
    每个设置 3 个进程，各 6 个批次。稳指图回放可判，少掉的设置都来自父版漂移。整批最后一步的词表分数要求有限，#1746 要求相同，#1949 允许相对 L2 至多 0.02。完全指全张量相等。较严要求每项误差 ≤ 0.001 × (1 + |父版值|)。L2 列为最大相对误差。末列为首选词不同的次数。

    {tab("PR|范围|设置|稳|批次|完全|较严|L2|预测|异",out)}

    改动 #1949 全换时有 7 次首选词不同。下表单列两种执行方式确认方向相反的八个设置，四个模型各两行。输入 16 为解码批量，128 为预填长度。对相同实现，普通调用与图输出另做核对。

    {tab("模型|输入|图回放|普通调用|批次|完全|同词|预测",sorted(crossed))}

    这八行的首选词一致。其中三行所有批次的分数也完全一致。设置之间复用请求。这里核对的是一次前向，不能推断生成序列相同。
    ""","BNB.md bnb/bnb_scope_checks bnb/bnb_scope_summary bnb/nf4_eager",kind="dense")
