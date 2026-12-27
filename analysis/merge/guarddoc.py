"""K4. Compare the same input and actual placement across two GroupNorm PRs."""
from collections import Counter
from book import EXP,fmt,pct,rows,one,tab,yes,load,link
from atendoc import pr

TORCH=pr(46170)
LIGER=link("Liger",1112,"Liger #1112")


def method(b):
    data=load(EXP/"joint_grid.csv")
    assert Counter(t["stage"] for t in data)=={"replicate":7,"edge":96,"rows":24}
    cases=[]
    for t in data:
        if (t["stage"]=="edge" and t["dtype"]=="fp32" and t["boundary"]=="512"
            and int(t["per_group"]) in (1,16,64)):
            cases.append((t["per_group"],t["spatial"],t["width"],512,t["bx"],t["tile"]))
    b.add("mechanism","joint-design","同一组输入，两个项目在边界的两侧切换",f"""
    将 PyTorch {TORCH} 和 {LIGER} 放到相同张量上，各与自己的父版本比较。同一个维度的相邻输入，在两套代码里检验的是不同假设。

    {tab("每组通道 D|每通道 H|组宽 W|旧线程数|新线程数|Liger 分块",cases)}

    **左侧。** 组宽 W = D × H。PyTorch 合并版将 W < 512 的归约交给单个 warp，W 达到 512 时恢复到 512 个线程。对同一新版 CUDA Graph，在实例化前只改归约节点的线程数，从 32 到 512 逐次翻倍。核对宽度、ε、三个指针和其他启动属性。线程数会同时改变内部分支、循环次数与求和顺序。

    **右侧。** Liger 两版都在超过 512 时改变分块。在新版强制选择两种分块。PyTorch 旧版在 H 达到 256 时还会切换末尾的逐元素计算，单列记录。

    96 个主对照覆盖每组 1、4、16、64 个通道和 256、512、1,024 三个中心，FP32 另测 8,192 和 16,384。相邻输入共用数据前缀。另有 24 个批量对照和 7 个 K 组原输入。该设计参考了 K 的首轮时间，不扩大独立 PR 数。
    ""","JOINT.md joint_grid.csv joint_design.py joint_block.py joint.py",kind="dense")


def deployment(b):
    menu=load(EXP/"guard_sites.csv")
    requests=load(EXP/"guard_requests.csv")
    assert len(menu)==1024 and len(requests)==420
    vals=[]
    for k,name in (("resnet","ResNet‑50 GN"),("bit","BiT R50"),("unet","DDPM U-Net")):
        cases=[t for t in menu if t["model"]==k and t["batch"]=="1"]
        for i in sorted({int(r["index"]) for r in cases}):
            g=[r for r in cases if int(r["index"])==i]
            v=g[0]
            w=Counter(int(t["span"]) for t in g)
            vals.append((name,v["height"]+" × "+v["width"],len(g),f"{min(w):,}",
                         sum(c for u,c in w.items() if u<512),w[512],sum(yes(t,"focus") for t in g)))
    assert len(vals)==10
    b.add("models","guard-design","多一列像素，5 个位置共同切换归约路径",f"""
    从三个预训练网络的默认实现中先提取 GroupNorm 的真实形状。每组宽度 W 小于 512 时，PyTorch {TORCH} 会改变第一步归约的线程数。对同样的输入也测试 {LIGER}，保留两端自己的旧基线。下表每种尺寸各测批量 1 和 8。

    {tab("模型|高 × 宽|调用|最小 W|W < 512|W = 512|跟踪位置",vals,"llrrrrr")}

    **自然输入。** 分类器保留各自登记的分辨率。U-Net 在扩散步 999 接受初始噪声，一次前向有 15 处低于门槛，另有 7 处正好位于边界。这里没有测多步生成。

    **诊断输入。** 从归一化后的图像中裁出相同的 160 × 193 窗口，保留左侧 191、192 或 193 列。宽度从 192 加到 193 时，两个分类器末段的 5 个位置都从 5 × 6 变成 5 × 7 特征图，每组 16 个通道，W 从 480 变成 560。它们在自然尺寸中也单独跟踪。

    只换这组位置，再换同等数量的其他位置。另在全网新版上直接恢复线程数，并对宽 193 的 5 处强制切回单 warp。由此分开测量输入尺寸、改动范围和启动配置的作用。三轮使用 21 组请求，跨尺寸配对。
    ""","GUARD.md guard_sites.csv guard_requests.csv guard_design.py guard_call.py",kind="dense")


def show(t,key):
    if not yes(t,key+"_valid"):
        return "排除"
    sign="↑" if yes(t,key+"_harmed") else "↓" if yes(t,key+"_gain") else ""
    return fmt(t[key+"_ratio"],3)+sign


def joint(b):
    from book import TABLES
    if not (TABLES/"joint_shared.csv").exists():
        return
    cases=[]
    for study,tag,center in [("edge","主组",n) for n in (256,512,1024,8192,16384,0)]+[
        ("rows","批量",0),("replicate","原输入",0)]:
        z=one("joint_overview",phase="evict",stage=study,boundary=center)
        cases.append((tag+" "+(str(center) if center else "全部"),z["n"],z["valid"],z["pt_harmed"],
                      z["lg_harmed"],z["both"],z["disagree"],z["opposite"],z["pt_robust"],z["lg_robust"]))
    causal=[]
    for mode,title in (("evict","单次"),("repeat","连续")):
        for side,tag in (("left","左"),("right","右")):
            sub=rows("joint_edges",stage="edge",phase=mode,side=side)
            assert len(sub)==32
            n=lambda col:sum(yes(x,col) for x in sub)
            causal.append((title,tag,n("change_block"),n("change_tile"),n("parent_switch"),
                           n("pt_crossing"),n("lg_crossing"),n("pt_flip"),n("lg_flip")))
    q=rows("joint_checks")
    bad=[v for v in q if not yes(v,"valid")]
    a=one("joint_overview",phase="repeat",stage="edge",boundary=0)
    b.add("mechanism","joint-agreement","相同输入在两项 GroupNorm 改动上是否都回归",f"""
    两个实现逐项使用相同输入，各自比较新旧。PT 为 PyTorch {TORCH}，LG 为 {LIGER}。单次重放前覆盖 256 MiB。共 {len(q):,} 个逐输出检查，{len(bad)} 个不通过，涉及 {len(set(v["index"] for v in bad))} 个输入。只在两边都通过时比较回归集合。

    {tab("系列与中心|输入|可比|PT 慢|LG 慢|都慢|异判|相反|严 PT|严 LG",cases)}

    慢要求两个复测区间下界均超过 1.20。异判指仅一边慢。相反还要求另一边加速超过 1.10×。严格计数另外要求两种重复对照稳定、多重比较校正及绝对差超过 2 µs。改成连续八次的平均时间后，主组 {a["valid"]} 个可比输入中 {a["disagree"]} 个异判。

    {tab("计时|侧|PT 换块|LG 换块|PT 旧换路|PT 过线|LG 过线|PT 反转|LG 反转",causal,"llrrrrrrr")}

    主组 32 个三元组。左侧由中心减 D 移到中心，右侧由中心移到中心加 D。过线要求一端确认回归，另一端上界不超过 1.20。反转还要求另一端确认加速。PT 旧换路为父版本也切换了逐元素实现。不能仅从相邻点的相对比值判断哪个版本变慢。
    ""","JOINT.md joint_overview joint_edges joint_checks joint_records joint_cells",kind="dense")
    intervention(b)


def joint_example():
    pts=rows("joint_shared",stage="replicate",phase="evict")
    assert len(pts)==7
    return sorted(pts,key=lambda t:int(t["index"]))


def intervention(b):
    a=joint_example()
    table=[]
    for v in a:
        table.append((v["dtype"].upper(),v["per_group"],v["width"],fmt(v["pt_old_us"],2),
                      show(v,"pt"),show(v,"force"),show(v,"restore"),show(v,"lg")))
    detail=[]
    for dtype,d in (("fp32",1),("fp32",64),("fp16",16)):
        for shift in (-1,0,1):
            pt=one("joint_shared",phase="evict",stage="edge",dtype=dtype,per_group=d,boundary=512,shift=shift)
            cols=[]
            for size in (32,64,128,256,512):
                t=one("joint_cells",index=pt["index"],phase="evict",before="old",after=f"b{size}")
                cols.append(fmt(t["ratio"],3) if yes(t,"valid") else "排除")
            detail.append((dtype.upper()+" / "+str(d),pt["width"],pt["bx"],*cols,show(pt,"lg")))
    b.add("mechanism","joint-reverse","只把新版归约恢复到 512 线程，再反向强制为 32",f"""
    表一在原来的单点开发输入与两个回归输入附近复测，D 为每组通道数。PT 旧版给出单次图重放的 µs。其他均为修改后除以各自旧版的耗时比。↑ 为确认回归，↓ 为确认加速。32、512 两列均保持 PT 新版的核与参数，只指定归约线程数。

    {tab("精度|D|组宽|PT 旧 µs|PT 新|32 线程|512 线程|LG 新",table)}

    在另设的共同输入中固定 16 个样本、12 个组。下表依次取 FP32 的最小和最大 D，以及 FP16 的 D 为 16。五种块大小都实际执行。每次都在图实例化之前改动一个节点。末列给出相同数据下另一个项目的独立比值。

    {tab("精度 / D|组宽|默认|32|64|128|256|512|LG 新",detail)}

    同一形状下能双向改变结果，才支持线程块选择引发额外时间。由一个 warp 变为多个也改变了循环、归约分支和求和次序。这些干预无法拆出某条指令或单独的硬件瓶颈。
    ""","JOINT.md joint_block.py joint_nodes joint_shared joint_grid.csv joint_cells",kind="dense")
    reversal(b)


def crossed(stage,phase):
    return [z for z in rows("joint_shared",stage=stage,phase=phase,boundary=512)
            if not (stage=="replicate" and z["parent"]=="0")]


def reversal(b):
    data=[]
    for phase,tag in (("evict","单次"),("repeat","连续")):
        for stage,name in (("edge","主组"),("rows","批量"),("replicate","原输入")):
            z=crossed(stage,phase)
            for side,label in ((-1,"左"),(0,"中"),(1,"右")):
                g=[q for q in z if int(q["shift"])==side]
                sample=[t for t in g if all(yes(t,k+"_valid") for k in ("pt","force","restore","swap"))]
                count=lambda k:sum(yes(t,k) for t in sample)
                data.append((tag,name,label,len(sample),count("pt_harmed"),count("force_harmed"),
                             count("restore_harmed"),count("swap_gain"),count("swap_benefit"),
                             sum(yes(x,"force_harmed") and yes(x,"restore_safe") for x in sample)))
    b.add("mechanism","joint-block","在线程分支的两边都做干预，结果能重复多少次",f"""
    限于以 512 为中心的三元组。每行比较相同输入、相同输出要求、同一新版的两种强制线程块。左、中、右分别为组宽 512 − D、512、512 + D。前三个慢是 PT 新版默认、强制 32 和强制 512 分别相对 PT 旧版的时间比。

    {tab("计时|样本|点|有效|默认慢|32 慢|512 慢|加速|严加速|双向",data,"lllrrrrrrr")}

    加速直接比较两个新版本的启动，即强制 512 对强制 32 的加速超过 1.10×。严加速还要求同时校正、重复对照稳定且至少节省 2 µs。双向要求同一输入上强制 32 确认回归，强制 512 时两个复测区间的上界都不超过 1.20。只是未确认回归不满足后一项要求。

    左侧原本使用 32 线程，中、右原本使用 512。批量组保持 D 为 16，另测批量 1、4、64、256。原输入不复用相邻数据前缀，独立列出。
    ""","JOINT.md joint_shared joint_cells joint_runs joint_design.py",kind="dense")


NETWORK={"resnet":"ResNet","bit":"BiT","unet":"U-Net"}


def scope(k,index,arm):
    return one("guard_scopes",model=k,index=index,arm=arm)


def view(z):
    sign=dict(inside="·",slower="↑",faster="↓",unresolved="?",invalid="排除",unstable="漂移")[z["direction"]]
    return sign if len(sign)>1 else pct(z["ratio"],unit=False)+sign


def cases():
    for model,name in NETWORK.items():
        for t in sorted(rows("guard_scopes",model=model,arm="new"),
                        key=lambda q:(int(q["stress"]),int(q["batch"]),int(q["width"]))):
            yield model,name,t


def deployment_results(b):
    from book import TABLES
    if not (TABLES/"guard_scopes.csv").exists():
        return
    readings=[]
    for k,name,t in cases():
        y=scope(k,t["index"],"l_new")
        v=t["width"]
        if t["stress"]=="1":
            v="160 × "+v
        readings.append((name,v,t["batch"],t["warp"],t["evict_harmed"],view(t),y["evict_harmed"],view(y)))
    assert len(readings)==20
    a=[z for z in rows("guard_scopes") if z["arm"] in ("new","l_new")]
    b.add("models","guard-replay","相同的三个模型，两次 GroupNorm 修订",f"""
    在同一套预训练权重、图片或噪声上，分别比较 PyTorch 和 Liger 的两份历史实现，每项使用自己的全旧基线。局慢为单测确认回归的调用次数。整模用全部替换后的前向耗时变化，单位 %。32 列为 PT 新版将归约改用一个 warp 的调用数。单个边长代表正方形。

    {tab("模型|图像|批|32|PT 局慢|PT 全换|LG 局慢|LG 全换",readings,"llrrrrrr")}

    ↑、↓ 表示两轮区间均在 ±1% 外，· 在带内，? 未决。{sum(yes(z,"valid") for z in a)}/40 组通过各自的数值要求，另有 {sum(yes(z,"valid") and not yes(z,"stable") for z in a)} 组数值有效但重复旧版不稳。两端值相对各自的基线，不能用两列的百分比判断哪套库绝对更快。
    ""","GUARD.md guard_cells guard_slots guard_scopes guard_checks",kind="dense")
    placements(b)
    crops(b)
    policy(b)


def placements(b):
    data=[]
    fixed=[]
    for k,name,z in cases():
        focus=lambda a:scope(k,z["index"],a)
        t=focus("focus")
        m=focus("control")
        assert t["used"]==m["used"]
        entry=(name,z["width"],z["batch"],view(t),view(m),view(focus("omit")),view(z),
               view(focus("reset")),view(focus("pin")))
        (data if yes(z,"stress") else fixed).append(entry)
    titles="模型|宽|批|目标|等量|其余|全部|复原|指定"
    b.add("models","guard-sites","固定替换数量与输入，再改变归约线程数",f"""
    只看 PyTorch {TORCH}。各列都是相对全旧的整次模型前向变化，单位 %。分类器目标为五个组宽最小的位置，U‑Net 为 15 个组宽小于 512 的位置。等量取目标以外最先调用的同等数量。其余指换遍所有非目标位置。

    {tab(titles,data)}

    上表固定高 160，宽 191、192 时目标组宽为 480，193 时为 560。复原仅把全新版所有归约改回 512 线程。指定在五个位置用 32 线程，其他保持新版。指定在前两个宽度是重复条件，在 193 列才是真正的反向干预。

    {tab(titles,fixed)}

    下表用完整的方形输入。在 U‑Net 中，指定让 7 个组宽恰为 512 的位置也使用 32 线程。在自然尺寸的两种分类器中没有启动变化。保留分支未变的对照有助于检查编辑 CUDA 图本身的影响。
    ""","GUARD.md guard_design.py guard_nodes guard_scopes guard_cells",kind="dense")


def crops(b):
    data=[]
    paired=[]
    for k,name in list(NETWORK.items())[:2]:
        for size in (1,8):
            for l in (191,192):
                def get(a):
                    return one("guard_edges",model=k,batch=size,arm=a,left=l)
                def show(a):
                    q=get(a)
                    s={"positive":"↑","negative":"↓","unresolved":"?","invalid":"排除","unstable":"漂移"}[q["direction"]]
                    return s if len(s)>1 else fmt(q["change"],1,signed=True)+s
                data.append((name,size,str(l)+"→"+str(l+1),*(show(a) for a in
                                ("new","focus","omit","reset","pin","l_new"))))
                if l==192:
                    for a,label in (("new","PT"),("l_new","LG")):
                        q=get(a)
                        paired.append((name,size,label,fmt(q["prior"],2),fmt(q["later"],2),show(a),
                                       fmt(q["shifted"],2),q["negative"]+" / "+q["n"],fmt(q["adjusted"],4)))
    b.add("models","guard-crops","多一列以后，两版的耗时差改变了多少",f"""
    对同一请求先分别算每个宽度的新版减旧版，再用后一宽度减前一宽度，单位 µs。宽度 191 到 192 是末段特征图不变的对照。192 到 193 使两个分类器各 5 处从组宽 480 变为 560。↑、↓ 在本页表示两个复测区间均大于或小于零。仅末列使用 Liger 的实现与基线。

    {tab("模型|批|宽度|全换|目标|其余|复原|指定|LG 全换",data)}

    只看 192 到 193，逐组核查两次 PR 的全换。前后两列是同宽下修订的时间差。变化列由逐请求的配对差得到，不必等于两个中位数相减。相对变化按同一请求的耗时比之差计百分点。

    {tab("模型|批|实现|前 µs|后 µs|变化 µs|相对变化|负向请求|校正 p",paired,"lrlrrrrrr")}

    符号检验用两轮合计 14 个请求，乘以全部 56 个对比数并截在 1。请求会跨批量和方案复用，不能推断新模型的表现。整模尺寸也会改变其他位置的计算量，需结合相同输入上的图内线程干预来解释。
    ""","GUARD.md guard_edges guard_pairs guard_requests guard_report.py",kind="dense")


def scores(pr,regime,method,num=2,prep="evict"):
    return one("guard_policy_summary",pr=pr,regime=regime,prep=prep,strategy=method,budget=num)


def policy(b):
    from site_time_doc import METHODS
    for p,title,extra in [(46170,"调用位置的选法能转到另一项 GroupNorm 修改吗",
            "分支优先使用这项修订的源码，先测 32 线程路径，再测 512 线程路径，各自先选总元素量最大的类型。未触发前一条路径时，退回按总量排序。"),
                          (1112,"原来参与选择规则的 Liger 改动，换一批请求表现如何",
            "这次 Liger 使用两份历史 Git 模块，既有研究已使用过同一 PR。这里检验新请求和诊断输入上的稳定性，不能再算作独立验证。")]:
        methods=dict(METHODS)
        if p==46170:
            methods["guard"]="分支"
        data=[]
        a,beta=scores(p,"registered","uniform"),scores(p,"stress","uniform")
        def v(q,k,d=2,scale=1):
            return fmt(scale*float(q[k]),d) if q[k] else "—"
        for method,label in methods.items():
            def cells(regime):
                return [v(scores(p,regime,method,n),"error_pp") for n in (1,2,3,5)]
            data.append((label,*cells("registered"),*cells("stress")))
        confidence=[]
        for regime,tag in (("registered","方形"),("stress","裁剪")):
            for method in (["uniform","extremes","volume"]+(["guard"] if p==46170 else [])):
                q=scores(p,regime,method)
                r=scores(p,regime,method,prep="repeat")
                confidence.append((tag,METHODS.get(method,"分支"),q["error_pp_n"],v(q,"calibrate_s",3),
                                   v(q,"material_correct",1,100),q["located_n"],v(q,"located",1,100),
                                   v(r,"error_pp")))
        b.add("testing","guard-policy-"+str(p),title,f"""
        {pr(p,"PyTorch #46170") if p==46170 else LIGER}。{a["eligible"]}/{a["n"]} 个方形设置与 {beta["eligible"]}/{beta["n"]} 个裁剪设置可用于主分析。误差为全换的耗时预测与实测之差的绝对值，单位百分点。聚合同模型的设置后对模型等权。数字 1 至 5 是允许单测的类型数。零变化与全部测试为固定参照。

        {tab("排序|方 1|方 2|方 3|方 5|裁 1|裁 2|裁 3|裁 5",data)}

        {extra} 取第 0 轮每种形状第一次出现时的真实激活。未测类型的时间差记零，测过的按调用次数相加，最后除以后两轮的旧模型时间。不因首报提前停止。

        {tab("输入|排序|可比|计时秒|方向 %|有慢点|定位 %|连续误差",confidence,"llrrrrrr")}

        这里固定两项配额。计时秒含所选类型的八个交错方案，排除建图与追踪。方向按变慢、变快、带内三类。有慢点与定位只看可比较且至少一处局部回归的设置。无此项用横线。连续误差改用同一张图连续重复八次的均摊时间。
        ""","GUARD_POLICY.md guard_policy.py guard_policy_summary guard_policy site_report.py",kind="dense")
