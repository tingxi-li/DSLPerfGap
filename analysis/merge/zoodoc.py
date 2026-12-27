"""Inference with pinned ONNX Model Zoo exports on the same CUDA provider."""
from book import EXP,fmt,pct,tab,rows,one,yes,load,link

HUB="https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/"
DEPTH="https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/onnxruntime/core/providers/cuda/tensor/onehot.cc"
LABELS={0:"BERT 10",1:"BERT 12 INT8",2:"BERT 12",3:"BERT 8",10:"T5 解码器",
        157:"SSD 10",158:"SSD 12 INT8",159:"SSD 12",160:"SSD 13 QDQ",
        167:"Tiny YOLOv3 11",169:"YOLOv3 10",170:"YOLOv3 12 INT8",171:"YOLOv3 12"}
V="zoo_visibility"
C="zoo_calls"


def reach(b):
    table=rows(V,mode="stock",batch=1)
    index=load(EXP/"zoo_index.csv")
    census=load(EXP/"zoo_census.csv")
    assert len(index)==len(census)==184 and len({x["digest"] for x in index})==181
    assert all(yes(r,"ok") and yes(r,"passed") for r in rows(V))
    cases=[]
    fields=("static","absent","cpu","same","expansion")
    for r in table:
        i=int(r["entry"])
        assert all(x["op"]==("OneHot" if i<3 else "Tile") for x in rows(C,index=r["index"]))
        assert int(r["static"])==sum(int(r[k]) for k in fields[1:])
        cases.append((LABELS[i],"OneHot" if i<3 else "Tile",*(r[k] for k in fields)))
    total=[sum(int(r[k]) for r in table) for k in fields]
    assert total==[51,10,13,4,24]
    cases.append(("总计","",*total))
    b.add("models","visibility","图中有 51 个节点，只有 24 个会走目标路径",f"""
    对 J 组确认回归的三个优化，在 [ONNX Model Zoo 的验证清单]({HUB}ONNX_HUB_MANIFEST.json)里找实际调用者。逐一验证 184 个条目、181 个不同文件的 SHA‑256。13 张图有命中，含 48 个 Tile、3 个 OneHot。未找到 GatherElements。用真实请求逐图执行，记录每个节点是否执行、在哪个设备上执行，以及输出是否扩张。

    {tab("导出图|目标算子|图中|未执行|CPU|等形复制|目标 GPU",cases,"llrrrrr")}

    每个模型用第一条请求，批量 1。末尾数字为导出算子集版本。BERT‑SQuAD 与 T5 长度为 256，SSD MobileNet v1 输入边长 300，YOLO 边长 416。等形复制在两端都直接调用设备复制。最后一列为实际观察到需要扩张的 GPU 节点，下一步才注入历史实现。

    **计数边界。** 多个导出图可能源于同一组权重，24 个节点中 22 个出现在 YOLO 系列。这些是本次输入的执行机会，不能换算成 24 个独立模型或改动。
    ""","ZOO.md zoo_index.csv zoo_census.csv zoo_visibility zoo_calls",kind="dense")

    def get(i,mode="stock",batch=1):
        return one(V,entry=i,mode=mode,batch=batch)
    modes=[]
    for i,change in ((1,"depth 转为 INT64"),(2,"depth 转为 INT64"),
                     (157,"关闭图优化"),(159,"关闭图优化")):
        before=get(i)
        after=get(i,"depth" if i<3 else "unfold")
        assert yes(after,"exact")
        delta=lambda k:before[k]+" → "+after[k]
        modes.append((LABELS[i],change,delta("cpu"),delta("cuda"),delta("expansion"),"是"))
    cases=[]
    for i,batch in ((3,1),(3,32),(10,1),(10,4),(159,1),(159,2),(159,4)):
        r=get(i,batch=batch)
        x=one(C,index=r["index"])
        view=lambda k:" × ".join(x[k][1:-1].split(", "))
        cases.append((LABELS[i],batch,view("shape"),view("repeat"),view("out"),
                      "是" if yes(x,"expansion") else "否"))
    b.add("models","zoo-guards","一个标量的类型就能决定是否调用 GPU",f"""
    用相同模型输入做两类对照。下表对比干预前后目标算子各自的执行次数。末列核对模型全部输出。禁用图优化会改变多个节点，这项干预只用来验证可达性。

    {tab("导出图|干预|CPU|GPU|目标路径|输出相同",modes,"llrrrc")}

    **OneHot。** 两个 BERT 12 导出的索引均为 INT64，表示类别数的单个 depth 为 INT32，输出为 FP32。[CUDA 注册表]({DEPTH})不包含这一组合。仅将 depth 转为 INT64，两者就都切换到 GPU。原图都没有执行 J 组的 GPU 优化。

    **Tile。** SSD 12 关闭图优化后多执行 10 个 GPU Tile。SSD 10 的 10 个同名算子一直在 CPU 上。即使保留原图，只要改变批量，也能使 SSD 12 最后一个 Tile 从直接复制变成实际扩张。

    {tab("导出图|批量|输入|逐轴重复|输出|扩张",cases,"lrlllc")}

    固定 [ONNX Runtime 1.22.0](https://github.com/microsoft/onnxruntime/releases/tag/v1.22.0)，按 CUDA、CPU 顺序选择执行设备。取节点类型和参数，不使用分析器的耗时。
    ""","ZOO.md zoo_graph.py zoo_profile.py zoo_calls zoo_visibility",kind="dense")


T="zoo_transport"
J="zoo_summary"
P="zoo_contrast_summary"
E="zoo_sites"
PR=link("ort",11053,"#11053")
FIX=link("ort",11187,"#11187")


def model_t5(batch,size,arm="new"):
    return one(T,arm=arm,entry=10,batch=batch,size=size)


def matches(b):
    profiles=rows("zoo_profiles")
    checked=rows("zoo_checks")
    assert len(checked)==672 and all(yes(r,"valid") and yes(r,"exact") for r in checked)
    assert len(profiles)==15 and all(yes(r,k) for r in profiles for k in ("same_counts","same_plan","same_order"))
    summary=rows(T,arm="new")
    assert len(summary)==32 and sum(int(t["single_harms"])>0 for t in summary)==26
    assert sum(t["direction"]=="slower" for t in summary)==4
    assert sum(t["direction"]=="inside" for t in summary)==28
    table=[]
    for i in (3,159,167,171,10):
        local=rows(J,entry=i,base="old",arm="new",phase="single")
        g=rows(T,arm="new",entry=i)
        affected=sum(int(t["single_harms"])>0 for t in g)
        strict=sum(int(t["single_robust"]) for t in g)
        table.append((LABELS[i],len(g),g[0]["total"],len(local),affected,strict,
                      sum(t["direction"]=="slower" for t in g)))
    assert sum(t[5] for t in table)==24
    table.append(("合计",32,"",sum(t[3] for t in table),26,24,4))
    b.add("models","zoo-model","26 个配置有局部回归，4 个传到模型",f"""
    从执行过 CUDA Tile 的模型中，取各系列最新的未量化候选和唯一含此节点的 BERT 导出。五张不同图使用相同的 ORT 1.22.0 运行时。在已经观察到的调用点注入 {PR} 的父版本、合并版和历史修复 {FIX}。同一次会话中切换实现，分别测量。

    {tab("导出图|配置|每次调用|位置 × 配置|局部回归|严格回归|模型变慢",table)}

    「每次调用」为一次推理中 Tile 的调用次数。局部回归按有至少一处变慢超过 20% 的配置计，每个受影响的配置恰有一处。严格列还要求 A/A 稳定、同时下界和 2 μs 绝对门槛。32 项中含 1 项不扩张对照。**全部替换时，4 项明确超过 1%，28 项的区间完整落在 ±1% 内。** 仅 T5 出现前者。

    ### 把一次调用放回模型

    每个配置用三组各 7 个请求，每请求 21 个交错计时块，测同步返回前的墙上时间。模型装载、编译、分词、绑定及外部缓冲区分配在计时之外。后两组按请求重采样，各自的区间和旧版自比都须达标。局部则用该配置首个请求的真实数据回放，每进程 31 块。相同配置下该节点的输入摘要不随请求变化。

    15 次跟踪中，其他算子的数量与设备、目标调用顺序均吻合。672 条请求记录全部通过检查，各历史实现与原图输出一致。五张图、32 个配置都属于同一条优化历史。
    ""","ZOO_REPLAY.md zoo_profiles zoo_sites zoo_checks zoo_summary zoo_transport",kind="dense")
    partial=[x for x in rows(T) if x["arm"] in ("first","half","last")]
    assert len(partial)==18 and all(t["direction"]=="inside" for t in partial)
    panel=[]
    for i in (3,159,167,171):
        for t in rows(T,entry=i,arm="new"):
            panel.append((LABELS[i],t["batch"],t["size"],fmt(t["single_worst"]),
                          fmt(t["single_delta"],1,signed=True),fmt(float(t["old_us"])/1000,1),
                          pct(t["ratio"],3)))
    b.add("models","zoo-dilute","BERT 的单次复制慢了十倍，整图多用约 0.05%",f"""
    BERT‑SQuAD 输入来自 672 个不同段落和对应问题，每条序列 256 个词元。SSD 和 YOLO 取 Imagenette 验证图像。下表给出全部替换后的结果。每行都相对同一运行时里的旧代码。

    {tab("图|批量|长度或边长|最慢一处 ×|局部和 μs|旧图 ms|整图变化",panel)}

    **局部和**把单次缓存准备后每个位置的新旧耗时差相加。BERT 批量 32 时，扩张一个标量到 8,192 个元素，局部增加约 71 μs，模型增加约 65 μs。相对于约 139 ms 的完整推理，局部差值只占万分之五。只看倍数会高估优先级。

    YOLO 两图分别有 4 和 6 处调用。再做只换第一处、前半及最后一处的 18 个配置，整图区间仍全在 ±1% 内。SSD 只有批量大于 1 时才发生扩张，三个配置均未检出局部回归。多个位置本身不能确保发生可观的累积。
    ""","ZOO.md ZOO_REPLAY.md zoo_requests.csv zoo_sites zoo_transport zoo_processes",kind="dense")


def decoder(b):
    from book import figure
    import figures
    placements=rows(E,entry=10)
    assert {t["node"] for t in placements}=={"Tile_31"}
    assert sum(yes(v,"harm") for v in rows(J,entry=10,arm="new",base="old",phase="single"))==19
    focus=[]
    for batch in (1,4):
        for n in (1024,2048):
            t=model_t5(batch,n)
            focus.append((batch,f"{n:,}",fmt(float(t["old_us"])/1000,2),
                         fmt(float(t["single_delta"])/1000,3),fmt(float(t["delta"])/1000,3),
                         pct(t["lower"],3)+" 至 "+pct(t["upper"],3)))
    b.add("models","t5-decoder","一处 Tile 足以使 T5 解码器慢 1% 以上",f"""
    T5 只有一个目标节点。较长的输入使循环内的复制次数增多，但模型其他部分的开销也会上升。整模变化取决于两者之比。20 个配置中 19 个出现 20% 以上的局部回归，4 个通过解码器 1% 变慢门槛。

    {figure(figures.t5_decoder(),"同一输入下，菱形为单算子投影，圆点为完整解码器实测。细线为后两组区间的外包络，部分短于标记。每行是离散测试，未在各长度之间做插值。")}

    {tab("批量|长度|旧版 ms|单算子增量 ms|解码器增量 ms|整体变化区间",focus)}

    从 84 篇 MultiFieldQA 英文长文中取相邻窗口，编码器与解码器长度相同。预先运行未改动的编码器，计时覆盖参考续文的完整解码器打分。长序列用于压力测试。这里不包含在线服务、编码器延迟或逐步采样。
    ""","ZOO.md ZOO_REPLAY.md zoo_sites zoo_pairs zoo_processes zoo_transport",kind="dense")

    contrasts=[t for t in rows(P,arm="new") if t["contrast"]!="equal_elements"]
    assert len(contrasts)==8 and all(t["positive"]=="14" and float(t["adjusted"])<.005 for t in contrasts)
    assert all(t["direction"]=="unresolved" for t in rows(P) if t["arm"]!="new")
    table=[]
    for r in contrasts:
        table.append((r["b2"],r["t2"],r["t1"],fmt(r["single"],1),fmt(r["model_delta"],1),
                      fmt(r["model_delta_lo"],1)+" 至 "+fmt(r["model_delta_hi"],1)))
    equal=[]
    for t in rows(P,arm="new",contrast="equal_elements"):
        equal.append(("1 × "+t["t1"],"4 × "+t["t2"],f'{int(t["t1"])**2:,}',
                    fmt(t["single"],1,signed=True),fmt(t["model_delta"],1,signed=True),
                    dict(unresolved="未定",positive="增加",negative="减少")[t["direction"]]))
    b.add("models","t5-edges","多一个词元，优化的额外代价反而可以下降",f"""
    先在同一请求和长度内计算合并版减去父版本的时间。再用中心长度的差值减去相邻长度的差值。这样比较代码改动的影响，不能直接解读成一个词元的推理成本。每列的时间单位为 μs。

    {tab("批量|中心|邻点|算子差值之差|解码器差值之差|解码器区间",table)}

    8 组比较中，每组 14 个确认请求都在中心处承受更大的代价。按 36 次比较校正，双侧符号检验的 p 值均为 0.0044。请求共用进程，检验只作敏感性分析。估计规则在看过部分首轮结果后确定。修复版和旧版自比的对应比较均未确认方向。

    ### 保持 Tile 输出元素总数相同

    {tab("原批量 × 长度|新批量 × 长度|输出数|算子 μs|解码器 μs|判断",equal,"llrrrl")}

    末行从两个输入块变为一个块，循环次数翻倍，解码器多付出约 1.08 ms。控制只匹配复制量。模型的其余工作和另外三篇文档可以不同。
    ""","ZOO_CONTRASTS.md zoo_contrast_requests zoo_contrast_runs zoo_contrast_summary zoo_sites",kind="dense")


def repair(b):
    changes=rows(T,arm="new")
    fixed=rows(T,arm="fix")
    assert all(t["direction"]=="inside" and int(t["single_harms"])==0 for t in fixed)
    assert len(fixed)==32 and len(rows(J,phase="model",base="new",arm="fix",direction="faster"))==4
    table=[]
    for margin in (.1,.25,.5,1,1.5,2):
        def counts(group):
            ok=lambda t:yes(t,"stable")
            harm=sum(ok(t) and float(t["lower"])>1+margin/100 for t in group)
            inside=sum(ok(t) and float(t["lower"])>=1-margin/100 and float(t["upper"])<=1+margin/100 for t in group)
            return harm,inside,len(group)-harm-inside
        table.append((str(margin)+"%",*counts(changes),*counts(fixed)))
    anomaly=one(J,entry=159,phase="model",base="stock",arm="old",batch=1)
    assert anomaly["direction"]=="faster"
    b.add("models","zoo-fix","历史修复后，32 个配置均回到 ±1% 内",f"""
    把 {FIX} 放回同一个图。相对 {PR} 合并后的实现，修复使之前明确变慢的 4 个配置全部加快超过 1%。再回到最初的父版本基线，所有位置均未检出超过 20% 的局部回归，32 个模型配置均在 ±1% 内。

    ### 换一条模型判定线，结论会怎样变？

    {tab("门槛|合并后慢|带内|未定|修复后慢|带内|未定",table)}

    两列组均以最初的父版本为基准。带内要求完整区间落在正负门槛之间。T5 批量 4、长度 512 的算子耗时为旧版 {fmt(model_t5(4,512)["single_worst"])} 倍，解码器增加 {pct(model_t5(4,512)["ratio"],3)}。门槛降到 0.5% 时，该项也会被判为回归。2% 则漏掉所有达到 1% 的变化。

    ### 适配器和未改动图的差别

    原图另建会话，采用运行时自带的 Tile。29 个旧实现配置与原图之差的区间在 ±1% 内。其余 3 个均来自 SSD。即使是批量 1 的等形复制，适配后的旧图也比原图快 {fmt(100*(1-float(anomaly["ratio"])))}%。这个偏差比若干待测效应更大。

    因此历史实现之间使用同一改图、相同缓冲区和同一适配器。上述修复结论限于这些配对。不能把它解释为一次完整运行时升级的收益，也不能推断原维护者客户的结果。
    ""","ZOO_REPLAY.md rollback_build.py zoo_bridge.cpp zoo_profiles zoo_summary zoo_transport",kind="dense")

def split(b):
    from book import figure,TABLES
    import figures
    if not (TABLES/"spread_summary.csv").is_file():
        return
    sample=rows("spread_checks")
    assert len(sample)==189 and all(yes(t,"exact") and yes(t,"same") for t in sample)
    assert sum(yes(t,"in_replay") and yes(t,"same_hidden") for t in sample)==168
    site=rows("spread_summary",phase="site",arm="split128")
    assert len(site)==9 and all(yes(t,"robust") for t in site)
    assert sum(yes(t,"robust") for t in rows("spread_summary",phase="site",arm="scalar"))==5
    by_id={(t["phase"],t["batch"],t["size"],t["arm"]):t for t in rows("spread_summary")}
    q=[]
    for t in site:
        batch,n=t["batch"],t["size"]
        get=lambda a,d:by_id[a,batch,n,d]
        plain=get("site","scalar")
        network=get("model","split128")
        assert get("model","aa")["direction"]=="inside"
        q.append((batch+" × "+n,t["base_vector"],t["base_blocks"],fmt(t["old_us"],1),
                  fmt(plain["new_us"],1),fmt(t["new_us"],1),fmt(network["delta"],1,signed=True),
                  pct(network["ratio"],3)+" "+("↓" if network["direction"]=="faster" else "")))
    b.add("models","t5-work","相同向量宽度，分摊复制工作就能减少 2 毫秒",f"""
    把合并版作为本页的基线。批量 4、长度 1,024 时，256 个线程恰好处理 1,024 个输入数，每线程一次取四个，循环写出 4,096 次。限宽后线程块增多。另一种实验保留原宽度，让 P 组分担循环，每组重读相同输入，写出总量不变。

    {figure(figures.t5_spread(),"横纵轴均为对数。P=1 引入分组代码，用于检查附加开销。右侧三种对照保持原来的循环分配。")}

    {tab("批量 × 长度|宽|原块数|合并版|标量|128 组|解码器差值|解码器变化",q)}

    算子三列为耗时，最后两列比较 128 组与合并版。时间均为 µs。9 项的 128 组都通过局部加速的严格判据，3 项在解码器中快过 1%（↓）。奇数长度本来就走标量路径，单独禁用向量化几乎没有影响。

    189 次请求均得到相同输出。与前一实验重合的 168 次，输入与编码器输出摘要均相同。分组干预也改变读入量和指令，不能据此推断利用率。上游正式修复使用另一种路径。
    ""","SPREAD.md spread_summary spread_checks spread_runs spread_build.py",kind="dense")
