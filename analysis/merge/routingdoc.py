"""Public and assignment-controlled MoE checks for one repeated change."""
from book import fmt,link,one,rows,tab,yes

D="routing_developer"
G="routing_gates"
A="routing_cases"
X="routing_contrasts"
P="routing_public"
NAMES=dict(maverick="Maverick",r1="R1",coder="Qwen3 Coder",gptoss="GPT-OSS",nano="Nemotron",
           qwenmoe="Qwen MoE",olmoe="OLMoE")
PRS=(29354,39016)
DOC="https://github.com/vllm-project/vllm/blob/a4d5d663e295e3b90a515c79df74048bc715e804/benchmarks/kernels/benchmark_moe.py#L86-L242"


def public(b):
    dev=rows(D)
    assert len(dev)==75 and all(x["inplace_first_old"]==x["inplace_first_new"]=="4" for x in dev)
    assert all(x["same"]==x["gates"]=="100" and yes(x,"valid") for x in dev)
    assert not any(yes(x,"gain") or yes(x,"harm") for x in rows(P))
    gates=[]
    for key,name in (("all","全部"),("anchor","Maverick，1 token"),("m1","四种单 token"),*list(NAMES.items())[:4]):
        data=[one(G,run=i,mode="ratio",scope=key) for i in range(3)]
        mean=one(G,run=0,mode="mean_ratio",scope=key)
        gates.append((name,mean["n"],*(fmt(x["gain"],3) for x in data),
                      fmt(data[0]["worst"],3),fmt(mean["gain"],3)))
    b.add("mechanism","routing-public","专家路由的基准能覆盖哪些输入？",f"""
    {link("vLLM",29354)} 为少量 token 增加一条直接计算专家输出的路径，免去按专家分组。{link("vLLM",39016)} 在模块化实现中重新引入该选择，并引用了前项工作和[中间重构](https://github.com/vllm-project/vllm/pull/36286)。两次比较各取合并前后的源码，保留为同一演化线索。搜索时已知问题背景，不纳入发生率。

    ### 先看被反复使用的输入

    原[测试脚本]({DOC})用未经缩放的随机权重，在同一图内重复调用 10 次。在允许写回输入的本机设置下，25 项几何、3 个进程、前后两版共 150 条轨迹，都在第 4 次首次出现非有限值。舍弃这条轨迹的性能。该现象限于基准中的输入复用，不能外推到模型推理。

    ### 保持输入缓冲区不变，重新计时早期 PR

    {tab("几何|项数|第 0 轮 ×|第 1 轮 ×|第 2 轮 ×|最差 r|均值 ×",gates)}

    对齐四类公开几何，在图内改用独立输出。各轮每项更换 100 组随机路由输入，组内比较 10 次调用。7,500 次比较全部输出一致，路由通过核对。每项每轮第一组还与 FP32 参考比对，相对 L2 最高 {fmt(max(float(x["l2"]) for x in dev),5)}。

    前三列的加速按配对中位数汇总。末两列为第 0 轮最差耗时比、用均值耗时替代中位数后的加速。全表和预选的单 token 输入均未达到 1.10 倍。两轮确认也未见超过主阈值的得失。后期 PR 只参加受控比较。
    ""","ROUTING.md routing_developer routing_public routing_gates moe_design.py",kind="dense")


def controlled(b):
    counts=[]
    for pr in PRS:
        for prep in ("evict","repeat"):
            grid=rows(A,arm="new",pr=pr,prep=prep,tied=0)
            assert len(grid)==120 and all(yes(x,"valid") for x in grid)
            def stat(sub):
                return f'{sum(yes(x,"harm") for x in sub)} / {len(sub)}'
            assert all(x["selected"]=="direct" and yes(x,"harm2") for x in grid if yes(x,"harm"))
            counts.append(("#"+str(pr),"清缓存" if prep=="evict" else "立即重复",
                           stat(grid),
                           *[stat([x for x in grid if cond(int(x["m"]),int(x["p"]))]) for cond in (
                               lambda m,p:p==0,lambda m,p:p==m,lambda m,p:p==1,lambda m,p:1<p<m)],
                           fmt(max(float(x["aa"]) for x in grid)*100,2)+"%"))
    bykey=[]
    for key,name in NAMES.items():
        a,c=[rows(A,pr=pr,arm="new",key=key,prep="evict",tied=0) for pr in PRS]
        q=one(A,pr=29354,arm="new",key=key,prep="evict",m=1,p=1,tied=0)
        bykey.append((name,q["routes"],q["cutoff"],len(a),*(sum(yes(x,"harm") for x in sub) for sub in (a,c)),
                      *(fmt(max(float(x["ratio"]) for x in sub),2) for sub in (a,c))))
    b.add("mechanism","routing-share","随机路由和集中路由的结论不同",f"""
    取 7 种专家尺寸，按阈值附近的 token 数和路由分布配对。两个 PR 分别记为早、晚。旧实现均按专家分组。新实现在 M ≤ ⌊E / (4k)⌋ 时直接计算。M 是 token 数，E 是专家总数，每个 token 选择 k 个专家。我们给出已算好的路由，计时仅含专家计算路径。

    {tab("PR|准备|全部慢|随机|分散|集中|中间|A/A 偏差",counts,"llrrrrrr")}

    保持 token 和路由分数一致。随机按 token 独立抽 k 个专家。其余分组用 P 组互不相交的专家，按顺序循环指派。分散取 P=M，集中取 P=1，中间取 2 或 4 且严格小于 M。M=1 时两端重合，只计时一次。回归均发生在选中直接路径的输入，要求同时增加 2 µs 后全部保留。

    ### 清缓存下的结果

    {tab("几何|k|阈值|项数|早慢|晚慢|早最大 r|晚最大 r",bykey)}

    各 PR 有 87 项选直接路径，另 33 项仍分组。两者的极端损失出现在同一类大尺寸，较小尺寸也有例外。这些构造输入展示可达的损失，不能用集中路由所占比例推算服务请求风险。
    ""","moe_design.py routing.py routing_cases routing_runs",kind="dense")


def tie(b):
    paired=[]
    for key,name in NAMES.items():
        a,c=[one(X,pr=p,key=key,arm="new",prep="evict",tied=1) for p in PRS]
        paired.append((name,a["m"],a["active_a"]+" → "+a["active_b"],
                       *(fmt(x[f],3) for x in (a,c) for f in ("concentrated","dispersed"))))
    stems=[]
    for pr in PRS:
        for m in (32,33):
            def row(base,arm):
                return one(A,prep="evict",pr=pr,key="maverick",m=m,tied=0,p=1,base=base,arm=arm)
            actual=row("old","new")
            forced=row("grouped","direct")
            stems.append(("#"+str(pr),m,"直接" if actual["selected"]=="direct" else "分组",
                          *(fmt(x[f],1) for x in (actual,forced) for f in ("old_us","new_us")),
                          fmt(actual["ratio"],3)))
    b.add("mechanism","routing-tied","保持专家计算的答案完全相同",f"""
    在每个阈值处，将不同专家地址上的权重按组内位置逐位复制。仍只改路由。所有成对答案在同一进程内完全一致。表中比较早、晚两个 PR 在集中和分散两端的新旧耗时比。清缓存后，早期在 5 种几何、晚期在 7 种几何上出现集中时回归、分散时无确认回归。

    {tab("几何|M|活跃专家|早集中|早分散|晚集中|晚分散",paired)}

    **为何集中时会慢？** Maverick 的 32 个 token 都选同一专家时，观察到分组路径填充后只需 2 个行块。每个 token 都选不同专家时需 32 块。直接路径均需 32 块。路由改变也会影响权重读取的局部性，块数只解释工作量的一部分。

    ### 只强制替换分支条件，时间单位 µs

    {tab("PR|M|实际选择|旧|新|强制分组|强制直接|实测 r",stems,"lrlrrrrr")}

    回到独立权重，固定集中路由。在 32 个 token 时强制新版分组能恢复旧版耗时。加到 33 个 token，两个版本都会分组，这时强制直接又能重现损失。两次合并提供一次沿同一代码历史的复查。这里没有推断整模是否出现过这样的路由，后文单独测量。
    ""","routing_cases routing_contrasts routing.py moe_pair.py",kind="dense")
