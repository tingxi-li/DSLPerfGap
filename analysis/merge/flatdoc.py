"""K2. Architecture census and deployment experiments."""
from collections import Counter
from statistics import median
from book import EXP,TABLES,fmt,pct,rows,one,tab,load,yes
from atendoc import pr,REPO

SOURCE=REPO+"/blob/a1cb3cc05d46d198467bebbb6e8fba50a325d4e7/torch/nn/utils/convert_parameters.py"
NAMES=dict(swint="Swin‑T",swins="Swin‑S",swin="Swin‑B",swin2t="SwinV2‑T",maxvit="MaxViT‑T",convnext="ConvNeXt‑B")


def census(b):
    matrix=one("flat_census",scope="all")
    assert [int(matrix[k]) for k in ("n","constructed","supported","relevant","exposed","sites","exposed_sites")]==[
        1062,1061,1053,472,57,22178,857]
    examples=load(EXP/"flat_sites.csv")
    model=[x for x in examples if x["model"]=="swint"][:5]
    labels=["图像切块后","第 1 块的第一处","第 1 块的第二处","第 2 块的第一处","第 2 块的第二处"]
    data=[(label,q["width"],q["gamma"],q["beta"],q["wmod"],"两次" if yes(q,"exposed") else "一次")
          for label,q in zip(labels,model,strict=True)]
    scans=rows("flat_registry",eligible=1)
    count=Counter((x["hit"],x["sorted_hit"]) for x in scans)
    assert count=={("0","0"):412,("1","1"):53,("1","0"):4,("0","1"):3}
    b.add("mechanism","flat-start","形状相同，权重起点也会改变 LayerNorm 的执行路径",f"""
    {pr(107287,'PyTorch #107287')} 把缩放量与偏置也改为一次读四个元素。旧实现只检查输入和输出的地址，新实现还要求两组仿射参数的地址都对齐。对本页所列宽度，当输入输出满足条件时，任一参数不满足检查就会从一个向量化核转到两个核，先求统计量，再执行仿射变换。

    这种布局如何产生？用 PyTorch 的[参数转向量及回写函数]({SOURCE})把模型权重按注册顺序放进一段连续存储。回写按元素数切分，中间没有对齐填充。下表用 Swin‑T 的真实权重，偏移单位为元素。

    {tab("LayerNorm 位置|宽度|缩放量起点|偏置起点|起点除 4 余数|预计启动",data,"lrrrrc")}

    在第一个 Transformer 块里，注意力的相对位置偏置表有 507 个元素。它让本块第二处 LayerNorm 的两个起点都移到余 3 的位置。这两处宽度同为 96。若只重新生成同形状张量，两个参数通常会重新对齐。

    ### 改变打包顺序也能改变检查结果

    在 472 个可分析架构里，按注册顺序打包有 57 个架构至少一处满足上述触发条件。按名称排序后有 56 个。两个集合相差 7 个架构，原有的 4 个退出，另外 3 个进入。潜在触发位置从 857 处增至 1,097 处。

    > **测例复现**　保留形状、步幅和参数值以外，还要记录各个实参的地址余数。只记录输入张量的余数会漏掉这里的条件。
    ""","FLAT_CATALOG.md flat_models.csv flat_sites.csv flat_census flat_registry flat_potential",kind="dense")
    families=[(r["scope"].split(".")[-1],r["relevant"],r["exposed"],r["sites"],r["exposed_sites"])
              for r in rows("flat_families",families_hit=1)]
    totals=[int(matrix[k]) for k in ("relevant","exposed","sites","exposed_sites")]
    families.append(("其他 27 类",*[v-sum(int(r[i+1]) for r in families) for i,v in enumerate(totals)]))
    families.append(("总计",*totals))
    b.add("mechanism","flat-census","在 38 类模型实现中，11 类有潜在的地址触发点",f"""
    从 timm 1.0.20 中有预训练标签的全部 1,689 个名称出发。合并相同架构的标签后得到 1,062 个默认定义。CPU 成功构造 1,061 个，1 个 EVA 配置因构造参数不兼容失败。排除 8 个共享参数的 CoaT 配置，剩 1,053 个中有 472 个注册了满足筛选条件的 LayerNorm。

    {tab("Python 实现类|可分析架构|有触发点|候选位置|触发位置",families)}

    要求模块名为 LayerNorm、继承对应 PyTorch 类、有缩放和偏置，归一化长度能被 4 整除且不超过 2²⁴。假设基址与激活张量对齐。候选位置按模块注册计数，尚未要求在目标前向中实际调用。模块名指类名，LayerNorm2d 等子类另计。

    **选样边界。** 最早检查的 8 个架构有 4 个命中。去掉这 8 个，另有 53/464 个命中。架构名与 Python 类都不能当作独立的 PR。这里没有测量服务采用无填充打包的频率，也无法用 57/472 估计线上回归率。
    ""","flat_architectures.csv flat_catalog.py flat_families flat_census flat_matching FAMILY_SELECTION.md",kind="dense")


def trial(model,batch,layout="packed",arm="new",dtype="fp32",phase="full",base="old"):
    return one("flat_models",model=model,dtype=dtype,batch=batch,layout=layout,phase=phase,
               base=base,arm=arm)


def present(u,k="ratio"):
    if not yes(u,"valid"):
        return "排除"
    if not yes(u,"stable"):
        return "漂移"
    sign={"inside":"·","unresolved":"?","slower":"↑","faster":"↓"}
    return pct(u[k],2,unit=False)+sign[u["direction"]]


def eligible(z):
    return yes(z,"valid") and yes(z,"stable")


def names():
    for k,t in NAMES.items():
        for n in (1,16):
            yield k,n,t


def exposed():
    for k,n,t in names():
        if int(trial(k,n)["affected"]):
            yield k,n,t


def main(b):
    if not (TABLES/"flat_models.csv").exists():
        return
    examples=rows("flat_models",phase="full",base="old",arm="new")
    assert len(examples)==80 and len(rows("flat_checks"))==448*21
    trace=rows("flat_placements",arm="new")
    assert len(trace)==240
    p=[]
    controls=[]
    altered=[]
    for k,n,tag in names():
        z=trial(k,n)
        base=trial(k,n,"native")
        effects=["—","—"]
        if int(z["affected"]):
            effects=[present(trial(k,n,m)) for m in ("restored","isolated")]
            altered.append(z)
        else:
            controls.append(z)
        p.append((tag,n,f'{z["affected"]} / {z["sites"]}',fmt(float(z["old_us"])/1000),
                  present(base),present(z),*effects))
    b.add("models","flat-layout","把缩放与偏置移回原址，损失还在吗",f"""
    {pr(107287,'PyTorch #107287')} 将 LayerNorm 的缩放与偏置改为一次读四个元素。此改动未达到本研究的开发门槛，单独检验机制。先检查参数地址，再接回已训练的网络，每次只改变目标 LayerNorm 的新旧实现。表内均为 FP32，前向计算至 1,000 类分数，每个百分比以**相同布局**下的旧实现为基线。打平指按注册顺序无填充打包。

    {tab("模型|批量|变路 / 总数|打平旧 ms|原位|打平|恢复|只移",p)}

    **恢复**在打平后，只把触发地址判断的缩放与偏置移回原址。**只移**从原生布局出发，只把这些参数移到打平后的位置。变路指一个向量化核变成两个核的调用位置。两个未变路模型不做额外干预。{sum(yes(u,"rest_identical") for u in trace)} / {len(trace)} 张全新图与各自旧图的其余节点摘要一致。

    箭头表示两轮区间均慢于 1% 或快于 1%，· 在 ±1% 内，? 未决。打平后，变路模型的 {sum(t["direction"]=="slower" for t in altered)} / {len(altered)} 个设置确认整模变慢，未变路的 {sum(t["direction"]=="slower" for t in controls)} / {len(controls)} 个确认变慢，其中 {sum(t["direction"]=="unstable" for t in controls)} 个因对照漂移未判定。设置按模型、批量计，不能视为不同 PR。
    ""","FLAT.md aten_gates flat_models.csv flat_sites.csv flat_placements flat_models flat_numeric",kind="dense")
    contrasts(b)
    scopes(b)
    precision(b)
    forecasting(b)


def contrasts(b):
    output=[]
    results=[]
    for k,n,name in exposed():
        def lookup(contrast,arm="new"):
            return one("flat_contrasts",model=k,dtype="fp32",batch=n,phase="full",base="old",
                       arm=arm,intervention=contrast)
        def interval(t):
            if not eligible(t):
                return t["direction"]
            return " – ".join(fmt(t[f],1) for f in ("lower","upper"))
        a=lookup("packed-restored")
        d=lookup("isolated-native")
        results.extend([a,d])
        output.append((name,n,fmt(a["estimate"],1,signed=True),interval(a),
                       fmt(d["estimate"],1,signed=True),interval(d)))
    controls=[t for t in rows("flat_contrasts",phase="full",dtype="fp32",arm="aa")
              if t["intervention"] in ("packed-restored","isolated-native")]
    assert len(controls)==len(results)==16
    extra=[]
    for move in ("packed-restored","isolated-native"):
        for k,g in (("优化",results),("重复旧版",controls)):
            a=[v for v in g if v["intervention"]==move]
            ct=Counter(x["direction"] for x in a)
            extra.append(("打平 − 恢复" if move=="packed-restored" else "只移 − 原位",k,len(a),
                          ct["positive"],ct["negative"],ct["unresolved"],ct["unstable"]+ct["ineligible"]))
    b.add("models","flat-address","只移动触发位置，算两次新旧差分",f"""
    同一个位置可能在一种布局中加速，在另一种布局中回归。为排除其他权重换址的直接影响，做两组正反操作。每组内只改变触发模块的仿射参数地址。先在每个布局内算新版前向减旧版前向，再对同一张图像跨布局相减。

    {tab("模型|批量|打平 − 恢复|复测区间|只移 − 原位|复测区间",output)}

    单位为微秒。正值表示权重错开时优化带来的额外开销增加。两个布局分别计时，按相同请求编号配对。每轮取七个请求的中位数，区间对七个请求做精确经验重抽样。两个确认进程取区间包络，方向以零为界。

    {tab("对比|两版|设置|正|负|未决|排除",extra,"llrrrrr")}

    对应的重复对照保持两次计算都用旧版。这些对比共享图像、模型和实现。即便控制了所有其他参数的位置，中间激活分配也可能不同。检验对象限于给定前向和部署布局，不据此估计线上损失率。
    ""","FLAT.md flat_contrasts flat_times flat_placements",kind="dense")


def scopes(b):
    table=[]
    for k,n,name in exposed():
        def get(a):
            return trial(k,n,arm=a)
        whole=get("new")
        table.append((name,n,whole["affected"],*(present(get(t)) for t in
                     ("first","half","offset","aligned","new"))))
    q=rows("flat_subsets",phase="full",dtype="fp32")
    residual=[abs(float(t["residual_us"])) for t in q if eligible(t)]
    assert len(q)==8
    sites=rows("flat_local",model="swint",batch=16,dtype="fp32",phase="single",layout="packed")
    lead=sorted(sites,key=lambda u:int(u["first"]))[:4]
    demo=[(int(t["first"])+1,t["wmod"],t["bmod"],t["path"],fmt(t["ratio"],3),fmt(t["delta"],2)) for t in lead]
    b.add("models","flat-sites","替换哪些位置可以预先从地址判断",f"""
    只看 FP32 打平后的四个变路模型。分别捕获只换首处、换前半、只换触发位置、只换其余位置和全换五张图。触发位置按前向开始前已知的缩放与偏置地址确定。每一格都是与全旧相比的整模变化百分比。箭头需越过 ±1%。

    {tab("模型|批量|触发处|首处|前半|只换触发处|只换其余|全换",table)}

    一个直接例子是 Swin‑T，批量 16。按调用顺序列前四种输入，余数以元素计。表内是单次 LayerNorm，包括转连续布局，计时前覆盖 256 MiB 临时存储。“two”表示旧版的一个向量化核在新路径分成两个核。

    {tab("首次位置|缩放余数|偏置余数|新路径|新 / 旧|差 µs",demo)}

    全换的时间差减去两个互补子集各自的时间差，所得残差绝对值在 {len(residual)} 个可比设置中最大为 {fmt(max(residual),1)} µs。各图实际运行，未假定两个子集费用相加必定等于总变化。这里的选择在捕获前完成，尚未计入线上动态判断的开销。
    ""","FLAT.md flat_models flat_subsets flat_local flat_signatures",kind="dense")


def precision(b):
    table=[]
    def same(z):
        return z["argmax"]+" / "+z["examples"]
    for k,n,name in names():
        identity=dict(model=k,batch=n,arm="new",layout="packed")
        fp16=one("flat_numeric",dtype="fp16",**identity)
        fp32=one("flat_numeric",dtype="fp32",**identity)
        q=trial(k,n,dtype="fp16")
        table.append((name,n,present(trial(k,n)),same(fp32),present(q),same(fp16),fmt(fp16["old_max"],4)))
    values=[]
    for d,t in (("fp32","FP32"),("fp16","FP16")):
        for l,label in (("native","原位"),("packed","打平"),("restored","恢复"),("isolated","只移")):
            g=rows("flat_models",dtype=d,phase="full",layout=l,base="old",arm="new")
            values.append((t,label,len(g),*(sum(yes(u,k) for u in g)
                          for k in ("valid","native_agree","strict","same_class")),
                          sum(yes(u,"same_class") and u["direction"]=="slower" for u in g)))
    b.add("models","flat-numeric","通过数值门槛与类别完全一致需要分开核对",f"""
    打平权重。表中比较全新与全旧模型。每个设置三轮各七个请求，表内分类相同数按图像计。批量 1 取自对应 16 张中的首张，同一图像跨设置复用。百分比单位省略。末列是 FP16 下新旧分类分数的最大绝对差。

    {tab("模型|批|FP32|分类相同|FP16|分类相同|最大差",table)}

    {tab("精度|地址|设置|有效|原生|更严|同类|同类且慢",values)}

    有效要求两端逐一通过同布局的旧版和框架实现检查。绝对与相对容差在 FP32 各取 0.001，FP16 各取 0.03，各位置用两项之和判定。原生另比较原始存储下的框架前向。更严将两项均改为 0.0001。同类要求与同布局旧版的每张图片预测类别一致。没有使用真实标签判定准确率。
    ""","FLAT.md flat_call.py flat_numeric flat_models flat_checks",kind="dense")


def forecasting(b):
    meters=[]
    for k,n,name in names():
        a=trial(k,n)
        z=trial(k,n,phase="host")
        def read(phase):
            return one("flat_forecast",model=k,dtype="fp32",layout="packed",phase="full",base="old",
                       batch=n,arm="new",local=phase)
        x=read("single")
        y=read("steady")
        def estimate(f,unit):
            return fmt(f[unit],1,signed=True) if eligible(f) else "—"
        meters.append((name,n,present(a),present(z),estimate(x,"delta"),estimate(x,"first_us"),
                       estimate(x,"predicted_us"),estimate(y,"predicted_us")))
    groups=[]
    for layout,tag in (("native","原位"),("packed","打平")):
        for metric,display in (("single","单次"),("steady","连续")):
            q=rows("flat_forecast",dtype="fp32",phase="full",base="old",arm="new",layout=layout,local=metric)
            z=[v for v in q if eligible(v)]
            assert len(q)==12
            error=lambda u:fmt(median(100*float(v[u])/float(v["old_us"]) for v in z),2) if z else "—"
            groups.append((tag,display,len(z),error("first_error"),error("unique_error"),error("error")))
    b.add("models","flat-forecast","用首处、每种形状和实际次数重建模型代价",f"""
    FP32 下按注册顺序打平权重。前两列用整次前向比较全新和全旧的耗时，单位 %。图内重放每个请求 21 轮。主机计时做 11 轮，包括同步和公共 Python 逻辑，排除预先指定用哪种实现的步骤。后四列是 CUDA 图的时间差与估计，单位 µs。

    {tab("模型|批|图内|主机|实测|首处|单次|连续",meters)}

    **首处**把第一种调用的算子差值乘次数。**单次**先按形状、步幅、三个地址余数和 epsilon 去重，分别测量并按调用次数求和。算子计时前覆盖 256 MiB。**连续**改用每图 16 次连续执行的平均代价。下表另加一种求和时每类只计一次的版本，报各设置的绝对误差中位数，单位为相对旧前向的百分点。

    {tab("布局|算子计时|可比|首处|每类一次|计入次数",groups,"llrrrr")}

    所有估计采用两轮复测的耗时差，检验事后能重建多少开销。没有先用模型结果挑选计时方式。该核对只评价当前模型。
    ""","FLAT.md flat_models flat_local flat_forecast flat_runs",kind="dense")


def budget(b):
    if not (TABLES/"flat_budgets.csv").exists():
        return
    p=[("uniform","随机"),("minimum","最小"),("maximum","最大"),("extremes","两端"),("earliest","最早"),
       ("frequent","次数"),("volume","总量"),("changed","变路")]
    table=[]
    for k,label in p:
        r=[one("flat_budgets",phase="single",policy=k,budget=n) for n in (1,2,3,5)]
        table.append((label,*(fmt(t["located"],2) for t in r),fmt(r[1]["model_hit"],2),
                      fmt(r[1]["model_false"],2),fmt(r[1]["seconds"],2)))
    t,s=[one("flat_budgets",phase=m,policy="uniform",budget=2) for m in ("single","steady")]
    x=[]
    for k,name in (p[0],p[2],p[3],p[-2],p[-1]):
        q=one("flat_budgets",phase="steady",policy=k,budget=2)
        x.append((name,*(fmt(q[f],2) for f in ("hit","located","model_hit","model_false","seconds"))))
    b.add("testing","flat-policy","知道地址判断后，两次调用测试能覆盖什么",f"""
    在同一个 LayerNorm 改动的 6 个模型、两种批量、原位与打平两种布局中比较，共 24 个设置。FP32。对每个设置内实际执行的不同调用类型按同样配额补测。重放第 0 轮，发现耗时超过 1.20 倍即停。随机为无放回抽样的精确期望。变路优先选会由一个核转成两个核的位置，再按元素数乘调用次数排序。

    {tab("选法|定位 1|定位 2|定位 3|定位 5|模型报对|多报|秒",table)}

    单次计时下，{t["eligible"]} 个局部可比设置中 {t["harm"]} 个有确认慢点。定位要求第一条报警本身被复测确认。末三列用两项预算。{t["resolved"]} 个整模有结论，{t["slower"]} 个慢过 1%。多报为其余设置上出现的局部报警。费用是补测总秒数，计入激活验证和两种计时，排除模型加载与调用追踪。

    {tab("连续调用|局部报对|定位 2|模型报对|多报|秒",x)}

    以每图连续 16 次为计时单位，{s["harm"]} 个设置有确认慢点。局部报对只要求报警设置确有确认慢点。一个局部真回归也可能是一次模型多报。变路规则利用本次改动的源码信息，未证明对其他改动也有效。
    ""","FLAT.md flat_policy.py flat_policy flat_budgets flat_local",kind="dense")
