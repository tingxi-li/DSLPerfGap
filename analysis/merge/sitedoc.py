"""How shapes, location, and frequency combine in 19 measured forward settings."""
from statistics import median
from book import fmt, link, one, pct, rows, tab, yes, figure
import figures

BASE="model_baselines"
NAMES={"resnet":"ResNet-50","bit":"BiT","unet":"U-Net","convnext":"ConvNeXt-B","swin":"Swin-B",
       "pythia":"Pythia"}
ORD={v:i for i,v in enumerate(NAMES)}


def full(model, size, batch, arm, op="gn"):
    return one(BASE,study="sites",op=op,model=model,size=size,batch=batch,arm=arm)


def gn(b):
    assert len(rows("model_reversals",model="resnet",arm="first",op="gn",flip_every=1))==3
    b.add("models","gn-scope","从一处变慢到全网变快",f"""
    在带 GroupNorm 的 ResNet-50 上，{link("Liger",1112)} 的公开提取实现共涉及 53 个位置。我们保留同一组预训练权重和 Imagenette 图片。每种设置单独捕获一份全旧的前向，用同样的基线比较换一处、若干处和所有位置。

    {figure(figures.scopes_gn(),"实心点为整模相对变化。短竖线覆盖两轮确认中每条请求对两份旧版分母的比值中位数。按组大小选表示每组不超过 8,192 个元素才用新版，两种设置各换 28 和 42 处。")}

    ### 单换一处，位置就能改变方向

    288 × 288、批量 1 时，旧版前向耗时 8.61 ms。只换首处，耗时增加 246 μs。只换末处，耗时减少 139 μs。全换节省 1.78 ms。4 个分辨率和批量组合中，3 个确认了首处变慢、全换变快。两种方向都超过了 1% 的幅度要求。

    ### 扩大替换范围，耗时可能先增后降

    224 × 224、批量 16 时，前 14 处换成新版会增加约 2.82 ms。继续换到全网，净损失缩小到 196 μs。把相同数量的一处替换从开头移到末尾，在配对计时中节省 924 μs，约为旧版前向的 5.51%。按先导实验固定的组大小规则，可节省 2.10 ms。
    ""","SITES.md POSITION.md model_reversals model_baselines position site_composition")

    a=rows("site_signatures",op="gn",model="resnet",size=224,batch=16,prep="evict")
    assert len(a)==12 and sum(int(x["count"]) for x in a)==53
    table=[]
    for i in (0,2,8,11):
        x=next(x for x in a if x["index"]==str(i))
        table.append((x["shape"].strip("[]").replace(", "," × "),x["width"],x["count"],
                      fmt(x["delta0"],2,signed=True),fmt(x["contribution_pp"],2,signed=True)))
    b.add("models","gn-trace","五次变慢，可以抵消四十二次变快",f"""
    每个设置都包含 12 种不同的 GroupNorm 输入。将形状、步幅、数据类型、分组和参数相同的调用合并，每种只取首次出现的激活做单测。使用筛查轮的 μs 差值，沿着实际前向顺序累加，以确认轮的旧版整模时间归一化。图中的实测点来自不同的进程和图片。

    {figure(figures.trace_gn(),"单测前扫过 256 MiB。测到的前缀是 1、14、27、53 处。折线的中间位置来自估算。绝对差值可逐次相加，不能直接相加各算子的百分比。")}

    ### 224 × 224、批量 16 时，贡献最大的四种输入

    {tab("输入 N × C × H × W|组大小|次数|单次差值 μs|贡献百分点",table)}

    前两种共 5 处，估计多用 2.985 ms。另有 42 处少用 2.803 ms，6 处单测差值为零。相减后预计慢 1.09%，整模确认轮实测慢 1.17%。相同的组大小也可能对应不同的耗时，通道数和空间形状都需要保留。
    ""","SITES.md site_signatures site_composition site_settings site_report.py",kind="dense")


def int8(b):
    table=[]
    for n,k in ((128,1),(1024,4),(2048,2)):
        x=full("pythia",n,k,"all","int8")
        obs=one("site_composition",model="pythia",size=n,batch=k,arm="all",prep="evict")
        assert yes(x,"valid_all")
        table.append((f"{k} × {n}",fmt(float(x["old_us"])/1000,3),fmt(obs["predicted_us"],2),
                      fmt(x["delta"],2),pct(x["ratio"]),pct(x["every_lo"])+" – "+pct(x["every_hi"])))
    checks=rows("sites_checks",model="pythia",phase="full",arm="all")
    assert sum(int(z["same_top1"]) for z in checks)==126 and sum(int(z["stock_top1"]) for z in checks)==113
    assert len(checks)==3 and all(x["n"]==x["exact"]=="18" for x in checks)
    scoped=[]
    for a,label in (("first","只换首处"),("quarter","前 12 处"),("half","前 24 处"),("all","全部 48 处")):
        r=full("pythia",1024,4,a,"int8")
        t=full("pythia",2048,2,a,"int8")
        scoped.append((label,fmt(r["delta"],1,signed=True),pct(r["ratio"],3),
                       fmt(t["delta"],1,signed=True),pct(t["ratio"],3)))
    b.add("models","pythia","同样多了 1.2 ms，为何只在一组超过 1%？",f"""
    在 Pythia-410M 的 24 个前馈模块中，用 {link("vLLM",20331)} 的提取实现为两次线性变换准备 INT8 输入。固定每通道权重量化、整数矩阵乘法与反量化，切换每个 token 的动态对称量化。保留完整前向，输出最后一个位置的 logits。

    {tab("批量 × 长度|旧整模 ms|预计增加 μs|实增 μs|整模变化|区间外沿",table)}

    ### 4 × 1,024 与 2 × 2,048 共用相同的算子尺寸

    展平后都是 4,096 行，宽度分别为 1,024 和 4,096。单测分别多用 11.264 和 37.888 μs，对应慢约 31% 和 34%。各有 24 次，筛查轮预计总计多用 1,179.65 μs。整模测得的绝对损失接近，但两组的旧版耗时差了 26.44 ms。

    {tab("切换范围|4 × 1,024 差值 μs|整模变化|2 × 2,048 差值 μs|整模变化",scoped)}

    上表区间覆盖两轮确认中每个请求的两份分母。前者始终超过 1%，后者均在 ±1% 内。最短输入的点估计超过 1%，但区间跨线。若只关心全换是否多花 1 ms，两个长输入的判断相同。

    **质量边界。** 两条量化路径的输出逐元素相等。与原始浮点模型相比，126 条预测中只有 113 条的最大项位置相同。这里检验的是同一量化系统内的替换，不提供采用量化的精度保证。
    ""","SITES.md sites.py site_signatures site_composition sites_checks model_baselines",kind="dense")


AWQ={"awq05":"2.5-0.5B","awq15":"2.5-1.5B","awq30":"2.5-3B","awq40":"3-4B"}
APPLY="https://github.com/vllm-project/vllm/blob/5a215c27fd761158ba3120415eafe04a2ee5841a/vllm/model_executor/layers/quantization/auto_awq.py#L887-L913"


def awq(b):
    table=[]
    all_rows=rows("awq_metric")
    assert len(all_rows)==28 and all(yes(x,"valid") and yes(x,"exact") for x in all_rows)
    for k,name in AWQ.items():
        x=[one("awq_metric",model=k,op="awq_"+p,size=n) for p,items in (
            ("default",(1,255,256,257,1024)),("explicit",(1,255))) for n in items]
        assert {int(q["dequant"]) for q in x[:2]}=={0}
        table.append((name,x[2]["dequant"],*(pct(q["ratio"],2,unit=False) for q in x)))
    checks=rows("awq_checks",phase="full",arm="all")
    assert sum(int(q["exact"]) for q in checks)==504 and sum(int(q["stock_top1"]) for q in checks)==503
    assert sum(int(q["stock_ok"]) for q in checks)==501
    active=rows("transfer_settings",pr=63590,status="eligible")
    assert len(active)==20 and all(x["one"]=="inside" and x["full"]=="faster" for x in active)
    b.add("models","awq","从 255 到 256，修改的内核才被调用",f"""
    在 {link("vLLM",63590)} 上，原生开发组的反量化几何平均加速 2.62×。将前后实现放到四个公开 Qwen AWQ 模型时，每个 Transformer 块中可能有 7 处调用。但可能调用的次数与实际次数相差很大。

    ### 先固定路由，再测 PR 的净变化

    两个版本共用的[分派逻辑]({APPLY})对展平后的输入行数做判断。默认小于 256 行直接走融合矩阵乘法，达到 256 行才显式反量化。另做对照，只对这个方法设置开关，让小输入也走显式路径。以下数字为整模耗时变化百分比，每格都与同一路径的旧实现比较。

    {tab("Qwen|位置|解码|255|256|257|1,024|强制解码|强制 255",table)}

    解码只处理一个 token，历史为 128。其余列为预填充。位置数为所有投影数。默认前两列的反量化调用次数实际为 0，后五列均等于位置数。批量为 1，保留独立矩阵，模型读取最后一个位置的输出。

    ### 固定 255 个 token，结果也会改变

    Qwen3-4B 默认只变化 −0.02%。显式反量化时，同样 255 个 token 触发 252 次调用，整模减少 34.73%。这接近默认 256 个 token 时的收益。它说明了何时能用上该 PR，不能据此推荐为所有小输入强制开启该路径。

    20 项实际采用修改路径的设置，只换首处都落在 ±1% 内，全换都确认变快。8 项绕开修改路径的设置有 7 项落在 ±1% 内，1 项区间跨线。所有 504 条全换输出与各自旧路径精确相等。与独立解包的密集计算参考相比，501 条满足相对 L2 门槛，503 条最大项一致。
    ""","AWQ.md awq_weights.csv awq_metric awq_checks transfer_settings",kind="dense")

    rows1=[]
    for m,label in AWQ.items():
        a=one("awq_plans",model=m,size=1,op="awq_default",prep="evict",arm="all")
        c=one("awq_plans",model=m,size=1,op="awq_explicit",prep="evict",arm="all")
        assert int(a["actual"])==0 and c["actual"]==c["n"]
        rows1.append((label,fmt(a["predicted_pp"]),fmt(a["active_prediction"]),fmt(a["actual_pp"]),
                      fmt(c["predicted_pp"]),fmt(c["actual_pp"])))
    stats=one("awq_branch",prep="evict",policy="all",k=1,active="False")
    assert fmt(stats["error_pp"])=="59.95" and fmt(stats["active_error_pp"])=="0.16"
    methods=[]
    for rule,name in (("first","先出现"),("minimum","从最小开始"),("maximum","从最大开始"),
                      ("extremes","两端交替"),("boundary","边界优先"),("frequency","调用次数"),
                      ("volume","次数 × 规模"),("uniform","随机期望"),("all","全部形状")):
        r,t,u=[one("awq_branch",prep="evict",policy=rule,k=k,active="True") for k in (1,2,3)]
        methods.append((name,*(fmt(x["error_pp"]) for x in (r,t,u)),fmt(t["calibrate_s"],3)))
    b.add("models","awq-error","一个漏掉的分支，能让预测节省超过总耗时",f"""
    用一条实用估算检验调用路径的价值。对每种反量化形状，取筛查轮测得的时间差乘以调用次数，再除以确认轮旧版时间。先假设每个投影都调用这个内核，然后只计入实际触发的位置。

    {tab("解码模型|默认，按位置|按调用|实测|显式，按位置|实测",rows1)}

    单位均为相对旧整模时间的百分点。Qwen3-4B 直接按位置累加会预测节约 132.66%，在物理上不可能。实际检查显示默认路径绕过反量化。在 8 个这样的设置上，用实际调用数将平均绝对误差从 59.95 降至 0.16 个百分点。零次调用使用零变化预测，无需运行算子计时。

    ### 在确实调用的 20 个设置里，少测几项会怎样？

    {tab("选择规则|测 1 种|测 2 种|测 3 种|两项计时 s",methods)}

    对 20 项等权，前三列为平均绝对误差，最后一列为平均计时墙钟，不含采集、建图和预热。随机行穷举子集。全部形状行始终测 4 或 5 种，作为上限预算参照。规模为已解包的参数量。只在这里，优先测大矩阵的效果好于按次数选。结论限于这个 PR 和这些模型，重复使用的静态权重不会增加独立输入数。
    ""","AWQ.md awq_plans awq_branch awq_rules site_report.py",kind="dense")


def adoption(b):
    masks=[]
    native=[]
    for m,size in (("resnet",224),("resnet",288),("bit",448),("unet",32)):
        for batch in (1,4 if m=="bit" else 16):
            name=f"{NAMES[m]} · {size}"
            p=dict(model=m,size=size,batch=batch)
            v=one("site_settings",**p,op="gn",prep="evict")
            sigs=rows("site_signatures",**p,op="gn",prep="evict")
            use=sum(int(r["count"]) for r in sigs if int(r["width"])<=8192)
            count=f"{use} / {v['n']}"
            def time(a):
                r=full(m,size,batch,a)
                assert yes(r,"valid_all") and yes(r,"stable_aa")
                return pct(r["ratio"])
            masks.append((name,batch,count,v["confirmed_sites"],time("first"),time("all"),
                          time("guard"),time("specialized")))
            def rebase(a,base="stock"):
                r=one("stock_effects",**p,baseline=base,arm=a)
                assert yes(r,"valid") and yes(r,"stable_aa")
                return r
            n=float(rebase("all")["old_us"])/1000
            assert rebase("all","old")["ratio"]==full(m,size,batch,"all")["ratio"]
            native.append((name,batch,fmt(n,2),*[pct(rebase(a)["ratio"])
                          for a in ("old","all","guard","specialized")]))
    compare=rows("stock_effects",baseline="all",arm="guard")
    assert [sum(q["decision"]==tag for q in compare)
            for tag in ("slower","faster","inside","unresolved")]==[4,1,2,1]
    b.add("models","gn-adopt","按组大小切换，在另两个网络上表现如何？",f"""
    把先导实验中“每组至多 8,192 个元素用新版”的条件原样带到 BiT 和 U-Net。BiT 保留组合层里的激活和丢弃操作。U-Net 来自 DDPM CIFAR-10，计一次时间步 999 的去噪器调用。模型级替换采用公开提取的实现。另在新版上同时特化组大小和每组通道数。

    ### 所有变化都相对于这次前向的全旧配置

    {tab("模型 · 边长|批量|命中 / 总数|慢形状|首处|全换|按大小|特化",masks,"lrrrrrrr")}

    命中为按组大小选中的调用次数。慢形状为单测中两轮都超过 20% 的不同输入种数，按调用前扫过缓冲区的计时。一个慢形状可以在前向中调用多次。U-Net 两个设置分别有 18 和 19 种形状，没有一项过线。

    **与全旧相比。** 全换在 7 个设置加速。按组大小选也有 7 个加速，但两个集合不同。它避免了 ResNet-50 在 224、批量 16 下的回归。在 BiT、批量 4 上收益只剩 0.88%。同时特化两项尺寸，8 个设置全都加速。

    **与全换相比。** 用块内配对直接比较守住 8,192 上限和全换，1 项快、4 项慢、2 项落在 ±1% 内、1 项区间横跨门槛。BiT 两项仅替换了 16 处，较全换慢 18.35% 和 22.10%。在特定负载上有效的条件会放弃其他模型的收益。

    上述比较排除了图准备和编译。特化版本具有生成更多代码变体的代价。不能从这些固定分辨率的稳态计时推断动态请求的起始延迟。
    ""","SITES.md STOCK.md site_settings site_signatures model_baselines stock_effects",kind="dense")

    assert sum(q["decision"]=="faster" for q in rows("stock_effects",baseline="stock",arm="all"))==2
    assert all(x["decision"]==x["every"]==x["without_one"] for x in rows("stock_effects",baseline="stock"))
    b.add("models","gn-stock","接受一次优化与采用这套实现，是两个决策",f"""
    已经使用旧版的维护者关心升级效果。首次考虑替换原生 GroupNorm 的用户，起点是未经替换的模型。为回答第二个问题，在同一计时块内直接用原生模型作分母。仍然先算每个请求的中位数，再汇总两轮独立确认。

    ### 以原生前向为分母重新计算

    {tab("模型 · 边长|批量|原生 ms|全旧|全换|按大小|特化",native,"lrrrrrr")}

    **BiT、批量 1。** 全换相对旧版少用 19.28% 时间，但旧版比原生多用 112.79%。实际采用新版会多用 71.82%。同时特化两项尺寸后，仍比原生慢 9.01%。调度策略和特化版都是解释性干预，不属于原 PR。

    **U-Net。** 全旧与原生都在 ±1% 之内。两个批量中，全换相对原生都节省超过 3%。在完整的 8 个设置里，只有这两个使用新版后比原生节约超过 1%。在 ResNet-50 上，四个设置都需要特化这一额外干预，才在表中超过原生。

    ### 为什么能比较这几列

    四种策略、原生和另一次全旧捕获都检查了三轮共 18 个批次。每个设置对旧版及原生都要求元素误差过关，分类还要求首选类别一致。8 个设置的所有对照均通过。所有原生比较的判断在逐一删除请求或取全部请求极值后保持不变。

    这是看到全旧对照后的补充分析。只有全旧有重复捕获。原生分母只有一份，不能用两次原生捕获检验稳定性。不能把这一比较直接外推到数值约定不同的量化流程。
    ""","STOCK.md stock_report.py stock_effects stock_requests sites_checks",kind="dense")
