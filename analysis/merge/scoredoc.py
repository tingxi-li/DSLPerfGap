"""Two historical Softmax changes on real language-model inputs and native SDPA."""
from collections import Counter
from math import ceil
from statistics import median

from book import TABLES,figure,fmt,pct,rows,one,tab,yes
from figures import Canvas,pos,INK,GREY,BLUE,RUST,TEAL
from softdoc import FIRST,NEXT,pr

TAG={FIRST:"a",NEXT:"b"}
MODES={"prefill":"整段","chunk":"分块","decode":"解码"}
SCOPE={"first":"首层","half":"前半","new":"全部","restore":"复原"}
P70=((1024,1024),(1025,1025),(1025,128),(1025,1),(1028,1028),(1152,1152))


def exists(stem):
    return (TABLES/(stem+".csv")).is_file()


def total(group,k):
    return sum(yes(t,k) for t in group)


def change(t,field="ratio",digits=1,key="eligible"):
    return pct(t[field],digits) if yes(t,key) else "排除"


def slim(t,key="ratio",digits=1):
    return fmt(100*(float(t[key])-1),digits,signed=True)


def counts(b):
    data=rows("score_path_scenarios",dtype="bf16")
    main=[]
    valid=[]
    for p,h in TAG.items():
        cells=[v for v in data if int(v["pr"])==p]
        checks=rows("score_path_checks",phase="full",dtype="bf16")
        assert len(cells)==38
        for mode,label in MODES.items():
            trials=[v for v in cells if v["mode"]==mode]
            g=[t for t in trials if yes(t,"eligible")]
            sums=[total(g,k) for k in ("kernel_slow20","operator_slow20","full_slow2","full_fast2","full_near2")]
            main.append((p,label,len(trials),len(g),*sums,len(g)-sum(sums[2:])))
        for endpoint,cn in (("old","旧版"),("new","新版"),("restore","复原")):
            tests=[t for t in checks if t["arm"]==h+"_"+endpoint]
            assert len(tests)==38*9
            both=[t for t in tests if yes(t,"valid")]
            valid.append((p,cn,len(tests),len(tests)-total(tests,"stock_valid"),
                          len(tests)-total(tests,"old_valid"),len(both),total(both,"strict"),
                          len(both)-total(both,"argmax")))
    b.add("models","score-effects","相同的核回归，能传到多少个显式注意力配置",f"""
    两项 Softmax 修改各测 38 个 BF16 配置。仅当 9 条请求上的核、含类型转换的算子和所有层替换都通过对应数值检验，才纳入第一张表的效果计数。每行的分母按配置计算，不能将共享模型与文本的样本看作独立。

    {tab("改动|输入|总计|纳入|核慢|算子慢|整模慢|快|等效|待定",main,"rlrrrrrrrr")}

    核慢和算子慢以耗时多 20% 为界。整模慢、快和等效分别使用 1.02、1/1.02 或两者之间的区间，其余记作待定。达到局部阈值与达到整模阈值的配置可以不同。

    {tab("改动|版本|请求数|未过原库|未过旧版|通过|过严检|首选变",valid,"rlrrrrrr")}

    第二表逐条检查整模输出。BF16 的分量容差为 0.5 加 0.02 倍参考绝对值，相对 L2 上限 0.025。先与当前库的显式前向及对应旧版分别比较，两项都过才计通过。两种失败可重叠。严检把上限减半。末列在通过项中再次核对下一词元选择。即便新旧相同偏离参考，原规则仍排除这一对。
    ""","SCORE_PATH.md score_path_scenarios score_path_cells score_path_checks score_path_runs",kind="dense")


def p70plot():
    data={(p,n,q,a):one("score_path_cells",model="p70",n=n,q=q,dtype="bf16",phase="full",
                         base=h+"_old",arm=h+"_"+a)
          for p,h in TAG.items() for n,q in P70 for a in SCOPE}
    bound=max(abs(float(t[k])-1)*100 for t in data.values() for k in ("ratio_lo","ratio_hi") if yes(t,"eligible"))
    step=max(1,ceil(bound/15))*5
    c=Canvas("score-p70","同一长度下的替换范围与整模时间",328)
    c.text(3,19,"前向增量  /  %",15,INK,700)
    shapes=[(BLUE,"square"),(GREY,"diamond"),(RUST,"circle"),(TEAL,"cross")]
    for j,((a,cn),(col,shape)) in enumerate(zip(SCOPE.items(),shapes,strict=True)):
        x=224+j*119
        c.point(x,14,col,4.7,shape)
        c.text(x+12,19,cn,15,col,700)
    c.text(3,49,"总长 / 新输入",15,INK,700)
    for i,p in enumerate(TAG):
        left=143+i*329
        c.mid(left+142,49,"#"+str(p),16,INK,700)
        x=pos(-3*step,3*step,left,left+282)
        c.xaxis(x,[k*step for k in range(-3,4)],59,294)
        for j,(n,q) in enumerate(P70):
            y=79+39*j
            if not i:
                c.text(3,y+5,f"{n:,} / {q:,}",15,INK,700 if n==1025 else 400)
            for k,(a,(col,style)) in enumerate(zip(SCOPE,shapes,strict=True)):
                t=data[p,n,q,a]
                h=y-12+k*8
                if not yes(t,"eligible"):
                    c.text(left+2,h+3,"×",11,col,700)
                    continue
                c.line(x(100*(float(t["ratio_lo"])-1)),h,x(100*(float(t["ratio_hi"])-1)),h,col,2)
                c.point(x(100*(float(t["ratio"])-1)),h,col,3.7,style)
    return c.finish()


def p70(b):
    block=[]
    for p in TAG:
        for n,q in P70[:4]:
            z=one("score_path_scenarios",model="p70",pr=p,n=n,q=q,dtype="bf16")
            v=one("score_path_cells",model="p70",pr=p,n=n,q=q,dtype="bf16",phase="full",
                  base=TAG[p]+"_old",arm=TAG[p]+"_new")
            display=lambda key: change(z,key,1,key+"_eligible")
            block.append((p,n,q,fmt(z["full_old_us"],0),change(z,"kernel_ratio"),change(z,"operator_ratio"),
                          display("first"),change(z,"full_ratio"),display("restore")))
            assert z["full_ratio"]==v["ratio"]
    b.add("models","score-scope","同样是 1,025 个键，分块和解码改变了净影响",f"""
    Pythia 70M 显式调用 FP32 Softmax，再转回 BF16。四个检测点分别在第一层、前三层和全部六层换入新实现，另在全部六层执行干预。各自以同一 PR 的全旧模型为基线。

    {figure(p70plot(),"横轴为整模耗时变化。点为请求中位数，线为第 2 到第 8 个顺序统计量。左边缘的小叉号表示排除。")}

    {tab("改动|总长|新增|旧 µs|核|含转换|首层|全部|复原",block)}

    核与含转换两列取首层分数，余列为整模。复原在 {pr(FIRST)} 恢复线程块大小，在 {pr(NEXT)} 撤销两项分支更改。两列分别使用各自的父版本。前一项整段 1,025 虽通过容差，仍有 1 条请求的首选词元改变。
    ""","SCORE_PATH.md score_path_cells score_path_scenarios score_path_nodes",kind="dense")


def errors(b):
    out=[]
    for p in TAG:
        for scope,label in SCOPE.items():
            g=[t for t in rows("score_path_errors",pr=p,scope=scope,dtype="bf16") if yes(t,"eligible")]
            assert g
            med=lambda k,d=2:fmt(median(float(t[k]) for t in g),d)
            mr=lambda k:fmt(median(abs(float(t[k])) for t in g))
            out.append((p,label,len(g),med("share"),med("mae"),fmt(max(float(t["mae"]) for t in g)),
                        mr("raw_error"),mr("error"),sum(int(t["same_sign"])==9 for t in g)))
    other=[]
    for p in TAG:
        subset=[q for q in rows("score_path_scenarios",pr=p,dtype="bf16") if yes(q,"eligible")]
        for field,caption in (("slow20","慢"),("fast10","快")):
            chosen=[q for q in subset if yes(q,"kernel_"+field)]
            other.append((p,"核"+caption,len(chosen),total(chosen,"operator_"+field),
                          *(total(chosen,"full_"+s+"2") for s in ("slow","near","fast"))))
    b.add("models","score-estimate","把首层的时间差乘以层数，误差有多大",f"""
    对每条 BF16 请求，用首层含转换的独立算子时间差乘以替换层数，预测整模时间差。旧占比也以这一算子的时间和层数估算。保留每个替换范围自己的数值门槛。

    {tab("改动|范围|纳入|旧占比 %|中位误差|最差|核 µs|含转换 µs|同号",out,"rlrrrrrrr")}

    先对同一配置 9 条请求的绝对误差取中位数，单位为相对旧模型的百分点，再列出配置间中位与最大值。两个微秒列先在每个配置内取有符号残差的中位数，再取绝对值的中位数。末列要求每条请求的预测和实测同号。

    {tab("改动|局部信号|配置|含转换保留|整模慢|等效|快",other,"rlrrrrr")}

    第二张表追踪全换后的去向。先按裸核变慢超过 20% 或加速超过 1.10× 筛选，再检查含转换结果能否越过同一门槛，以及整模能否越过 2% 门槛。末三列未列区间待定项。观察与估计来自同批请求，不作独立预测验证。
    ""","score_path_forecast score_path_errors score_path_scenarios score_path_cells SCORE_PATH.md",kind="dense")


def main(b):
    if exists("score_path_cells"):
        counts(b)
        p70(b)
        strict_prompts(b)
        errors(b)
    if exists("score_fp_series"):
        precision(b)
        route(b)
    if exists("sdpa_internal_cells"):
        internal(b)


def precision(b):
    ids=rows("score_fp_matched_ids")
    assert len(ids)==38*9 and total(ids,"fp32_reuse")==45
    stats=[]
    details=[]
    for p,h in TAG.items():
        for scope,cn in SCOPE.items():
            g=rows("score_fp_paired",phase="full",base=h+"_old",arm=h+"_"+scope)
            assert len(g)==38
            joint=[t for t in g if yes(t,"eligible")]
            vb=total(g,"bf16_eligible")
            vf=total(g,"fp32_eligible")
            arrows=[]
            for dtype in ("bf16","fp32"):
                arrows.append(" / ".join(map(str,(total(joint,dtype+"_"+x+"2") for x in ("slow","fast","near")))))
            duplicate=median(float(t["fp32_aa_abs"]) for t in g)
            stats.append((p,cn,vb,vf,len(joint),*arrows,fmt(duplicate*100,2)))
        for cn,mode in (("整段","prefill"),("分块","chunk"),("解码","decode")):
            group=rows("score_fp_series",pr=p,mode=mode)
            g=[t for t in group if yes(t,"eligible")]
            details.append((p,cn,len(group),len(g),sum(t["source"]=="K3b" for t in g),
                            total(g,"kernel_slow20"),total(g,"full_slow2"),total(g,"full_fast2"),
                            total(g,"full_near2")))
    b.add("models","score-precision","改用 FP32 诊断数值排除，保留原 BF16 结论",f"""
    预检发现部分 BF16 对照未通过。对齐 38 个配置每个 9 条请求，核对全文与后缀编号摘要。两组原有 FP32 配置各保留一次，补测另 36 个。下表分列各自通过数与共同通过数，仅对共同纳入的配置比较两种精度的效果。

    {tab("改动|范围|BF16|FP32|共同|BF 慢 / 快 / 平|FP 慢 / 快 / 平|复测 %",stats,"rlrrrrrr")}

    判定以 2% 为界，平表示区间落在等效带内。末列为 FP32 重复旧版的绝对偏离中位数。FP32 分量容差为 0.005 加参考绝对值的 0.0005 倍，相对 L2 上限为 0.001。

    {tab("改动|FP32|配置|纳入|原有|核慢|整模慢|快|平",details,"rlrrrrrrr")}

    第二表独立汇总 FP32 全换。改精度也改变前缀、投影和部分内核。Qwen3 的五个长前缀配置因显存不足复用了 KV 拼接目标，每臂都与独立分配对照逐元素核验。结果只能说明配置敏感性。
    ""","SCORE_FP.md SCORE_MEMORY.md score_fp_paired score_fp_series score_fp_matched_ids score_fp_cells",kind="dense")


def route(b):
    nodes=rows("score_path_nodes",phase="full")+rows("score_fp_nodes",phase="full")
    cells=rows("score_path_cells",phase="full")+rows("score_fp_cells",phase="full")
    assert not any(int(t["explicit"]) for t in nodes if t["arm"].startswith("default"))
    z=[]
    for k,name in (("p70","Pythia 70M"),("pythia","Pythia 410M"),("qwen","Qwen2.5"),("q3","Qwen3")):
        for d in ("bf16","fp32"):
            group=[t for t in nodes if t["model"]==k and t["dtype"]==d]
            default=[t for t in group if t["arm"]=="default" and t["run"]=="0"]
            g=[t for t in cells if t["model"]==k and t["dtype"]==d and t["arm"]=="default_new"]
            assert len(g)==len(default) and all(t["argmax"]=="9" for t in g)
            hit=Counter(v["mode"] for v in default if not yes(v,"bypass"))
            mismatch=sum(not yes(v,"same_other") for v in group)
            z.append((name,d.upper(),len(g),*(hit[m] for m in MODES),total(default,"bypass"),
                      total(g,"near2"),mismatch))
    n=sum(val[6] for val in z)
    present=sum(val[2]-val[6] for val in z)
    assert (n,present)==(64,12)
    both=[v for v in cells if v["arm"]=="stock"]
    default=[v for v in cells if v["arm"]=="default_new"]
    comp=[v for v in both if yes(v,"eligible")]
    info=[]
    for dtype in ("bf16","fp32"):
        g=[v for v in comp if v["dtype"]==dtype]
        h=[v for v in default if v["dtype"]==dtype]
        info.append((dtype.upper(),len(h),len(g),sum(t["argmax"]=="9" for t in g),
                     fmt(median(float(x["ratio"]) for x in g)) if g else "—",
                     fmt(max(float(x["aa_abs"]) for x in h)*100)))
    b.add("models","score-route","上层接口没有调用，图里仍有独立 Softmax",f"""
    对 76 个输入配置切回默认 SDPA。两次给显式 Softmax 接口指定不同实现，都未命中该接口。按 3 个进程逐图核对调度，{n} 个配置没有检测到独立 Softmax 核，{present} 个配置仍能看到对应的设备符号。

    {tab("模型|精度|配置|整段有|分块有|解码有|无核|等效|图异",z,"llrrrrrrr")}

    前三项“有”按输入类型列出检测到符号的配置数。等效列检验同一个默认路径上的两种钩子设置是否落入 2% 带内。图异统计本组所有整模图与对应基线相比，移除 Softmax 后其他启动信息的摘要有几次不同。即便相同，也不保证每次访存一致。

    {tab("精度|默认对照|显式与默认通过|首选全同|显式 / 默认|最大噪声 %",info)}

    第二张表直接比较当前库的两条路径。只对数值通过的配置给出耗时比中位数。最大噪声取默认路径两次设置在各请求上的绝对偏离中位数，再取配置间最大值。两条路径还有其他实现差别，不能把比值归因于 Softmax 改动。
    ""","SCORE_PATH.md SCORE_FP.md score_path_nodes score_fp_nodes score_path_cells score_fp_cells",kind="dense")


def native_rows():
    definitions=[v for v in rows("sdpa_internal_nodes",run=0,arm="a_new")]
    assert len(definitions)==8
    return sorted(definitions,key=lambda v:int(v["index"]))


def native_cell(v,p,arm="new",base="old"):
    h=TAG[p]
    return one("sdpa_internal_cells",pr=p,index=v["index"],base=h+"_"+base,arm=h+"_"+arm)


def mode(v):
    return "展开" if yes(v,"expand") else v["dtype"].upper()


def internal(b):
    data=[]
    for t in native_rows():
        data.append((mode(t),t["n"],t["q"],t["keys"],t["masked"],t["calls"],
                     *(change(native_cell(t,p)) for p in TAG)))
    direct=[v for v in native_rows() if int(v["hits"])]
    controls=rows("sdpa_internal_checks",arm="stock",expand=1)
    group=rows("sdpa_internal_nodes")
    actual=rows("sdpa_internal_nodes",arm="stock")
    changed=len(group)-total(group,"same_other")
    reached=sum(int(t["hits"]) for t in actual)
    assert len(actual)==24
    b.add("models","score-native","把替换移到 SDPA 内部，核对每一层实际调用",f"""
    根据前两轮的图选取 Qwen2.5 做追踪。保持模型默认注意力实现，在捕获时仅接管 ATen 的 CUDA Softmax 注册。保留安全掩码、缩放和默认后端选择。上层显式接口一直未命中。下面逐配置核对原库图内的启动数与实际拦截数，两项 PR 仍各自对比自己的旧版。

    {tab("配置|总长|新增|KV 头|有掩码|命中层|#122970|#144679",data)}

    末两列为全层替换的前向时间变化。零命中保留两次分配的计时，输出必须与原库完全相同。有掩码指显式传入掩码矩阵。整段输入也可通过因果标志限制可见范围。

    **控制。** 1,025 整段输入的展开组仅关掉 Transformers 的原生分组查询开关，沿用其 KV 头重复逻辑。切换表示可能改变多个核。此组未修改的库与默认表示在 {total(controls,"native_valid")}/{len(controls)} 条请求上通过相同输出门槛。两种表示各自配对计时。

    8 个设置中 {len(direct)} 个能替换到独立核，3 个进程的原库图里共观测到 {reached} 次这种启动。{len(group)} 张图中，移除目标符号后的其余启动摘要有 {changed} 张与本设置原库不同。这是按已知路径选出的诊断，不扩大模型调查的分母。
    ""","SDPA_INTERNAL.md sdpa_internal_nodes sdpa_internal_checks sdpa_internal_cells sdpa_internal.py",kind="dense")
    native_detail(b)


def native_detail(b):
    entries=[]
    for p in TAG:
        for v in native_rows():
            if not int(v["hits"]):
                continue
            x=native_cell(v,p)
            impact=change(x,"ratio",2)
            bounds=" ~ ".join(pct(x[k],1) for k in ("ratio_lo","ratio_hi")) if yes(x,"eligible") else "—"
            entries.append((p,v["n"],v["q"],fmt(x["old_us"],0),change(native_cell(v,p,"first")),
                            impact,bounds,change(native_cell(v,p,"restore")),x["valid"]))
    meta=[]
    for p in TAG:
        t,=[x for x in native_rows() if x["n"]==x["q"]=="1025" and x["dtype"]=="fp32" and not yes(x,"expand")]
        for a,c,j in (("first","old","首层 / 旧"),("new","old","全换 / 旧"),
                      ("new","first","全换 / 首层"),("restore","new","复原 / 全换")):
            z=native_cell(t,p,a,c)
            sense=lambda margin:next((s for k,s in (("slow","慢"),("fast","快"),("near","平")) if yes(z,k+margin)),"待定") if yes(z,"eligible") else "排除"
            meta.append((p,j,change(z,"ratio",2),*(sense(i) for i in ("1","2","5")),z["strict"],z["argmax"],fmt(100*float(z["aa_abs"]),2)))
    note=""
    extra=""
    if exists("sdpa_matched"):
        g=rows("sdpa_matched")
        w=[v for v in g if not yes(v,"expand")]
        assert len(g)==54 and len(w)==45
        note=(f'与上一组 SDPA 对照重叠的 54 条输入，文本编号与词元摘要一致，{total(g,"prefix_match")} 条前缀缓存摘要也一致。'
              f'排除显式展开对照后，45 条中原库路径的独立核数量有 {total(w,"route_match")} 条相同，'
              f'输出逐位相同的有 {total(w,"output_match")} 条。')
        extra=" sdpa_matched sdpa_link.py"
    b.add("models","score-native-effect","同一默认路径内，比较首层、全换与恢复调度",f"""
    第一张表仅看默认路径中命中底层替换的设置。旧为全旧前向的微秒数。首层、全换、复原都与它比较。区间为全换的第二至第八个请求顺序统计量。有效列计全换通过的请求数。

    {tab("改动|总长|新增|旧 µs|首层|全换|区间|复原|有效",entries)}

    ### FP32 整段 1,025 个词元

    {tab("改动|比较|变化|1%|2%|5%|严检|首选同|重复 %",meta,"rlrcccrrr")}

    第二表在相同计时块中直接比较两个范围。复原为干预版与全换版之比。三档以请求区间和三个进程的中位数共同判定。严检和首选同各以 9 为分母，重复为旧版对照的绝对偏差中位数。

    {note}
    ""","SDPA_INTERNAL.md sdpa_internal_cells sdpa_internal_runs sdpa_internal_checks sdpa_internal_records"+extra,kind="dense")


def strict_prompts(b):
    if not exists("score_path_scenarios"):
        return
    from collections import defaultdict
    tests=defaultdict(list)
    for v in rows("score_path_checks",phase="full",dtype="bf16"):
        tests[v["model"],v["index"],v["arm"]].append(v)
    def check(v,h,keys,arms=("old","new")):
        chosen=[tests[v["model"],v["index"],h+"_"+arm] for arm in arms]
        assert all(len(g)==9 for g in chosen)
        return all(yes(t,k) for g in chosen for t in g for k in keys)
    outcomes=[]
    for p,h in TAG.items():
        accepted=rows("score_path_scenarios",dtype="bf16",pr=p,eligible=1)
        for title,keys in (("原容差",()),("加预测",("argmax",)),("半容差",("strict",)),
                          ("两项都加",("argmax","strict"))):
            z=[v for v in accepted if check(v,h,keys)]
            outcomes.append((p,title,len(z),*(total(z,k) for k in
                             ("kernel_slow20","operator_slow20","full_slow2","full_fast2","full_near2"))))
    ratios=[]
    for q,label in [(1025,"整段"),(128,"分块"),(1,"解码")]:
        filters=dict(model="p70",dtype="bf16",n=1025,q=q,pr=NEXT)
        z=one("score_path_scenarios",**filters)
        a=one("score_path_cells",**filters,phase="full",arm="b_new",base="b_old")
        repeat=one("score_path_cells",**filters,phase="full",arm="b_restore",base="b_old")
        assert check(z,TAG[NEXT],("argmax","strict"),("old","new","restore"))
        assert all(yes(z,k) for k in ("first_eligible","half_eligible","eligible","same_other"))
        assert yes(repeat,"near2") and float(a["aa_worst"])<.01
        assert yes(a,"slow2" if q==1 else "fast2")
        ratios.append((label,q,*(slim(z,k,2) for k in
                            ("kernel_ratio","operator_ratio","first","half","full_ratio","restore"))))
    b.add("models","score-strict","固定 1,025 个 token，整段加速与解码回归并存",f"""
    PyTorch {pr(NEXT)} 改了 Softmax 的分支选择。把两份历史实现接到 Pythia‑70M 的显式注意力上，在同样 9 篇会议记录上测 BF16 前向。改变已有前缀与本次新增长度，计时只含新增部分。旧前缀用原生实现预先构造。

    {tab("输入|新增|裸核|含转换|首层|前三层|全部六层|复原",ratios)}

    表中均为耗时变化 %。全换在整段和解码时方向相反，三轮均支持超过 2% 的差异。复原同时回到旧的 1,024 分界并关闭新增寄存器路径。三项的复原都在 2% 带内。全旧、全换与复原均通过半容差，下一词元均一致。旧实现副本偏差小于 1%。

    ### 回到四个模型，为每项修改保留全部 38 个 BF16 配置

    {tab("改动|附加要求|可比|裸核慢|含转换慢|全换慢|快|带内",outcomes,"rlrrrrrr")}

    原判据要求算子、核与整模数值有效。另查整模的两个端点，要求 9 条请求均保持首选词元，或将各数值容差减半。核与含转换慢要求多耗时 20%，整模用 2% 乘法界限。首选词元一致无法保证后续生成一致。这里只测显式注意力，默认后端需另查实际调用。
    ""","SCORE_PATH.md SOFT.md score_path_scenarios score_path_cells score_path_checks",kind="dense")
