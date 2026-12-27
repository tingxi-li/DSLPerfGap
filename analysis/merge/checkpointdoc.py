"""K2d and K2e. Actual weight files, CPU addresses and selective CUDA placement."""
from book import EXP,TABLES,fmt,one,pct,rows,tab,yes,load

NAMES={"g05p":"CAFormer‑S36","g09n":"TinyViT‑21M","g09p":"TinyViT‑5M",
       "g10p":"ViT‑SRelPos‑S","g11n":"VOLO‑D2"}
D="checkpoint_forward_"


def hub(k):
    u,=[t for t in load(EXP/"family_weights.csv") if t["model"]==k and t["file"]=="model.safetensors"]
    return "["+NAMES[k]+"]("+u["url"].split("/resolve/")[0]+"/tree/"+u["revision"]+")"


def changed():
    return sorted(t["model"] for t in rows("checkpoint_pairs",mode="payload",all_flip=1))


def mapping(b):
    if not (TABLES/"checkpoint_totals.csv").exists():
        return
    a=load(EXP/"checkpoint_files.csv")
    c=load(EXP/"checkpoint_coordinates.csv")
    e=rows("checkpoint_sites")
    m=rows("checkpoint_totals")
    assert len(c)==2*len(e)==1706 and len(a)==27
    assert all(t["status"]=="mapped" and t["default"]=="0" and yes(t,"shared")
               and t["source_mod"]==t["assign"]==t["file"] for t in c)
    def total(mode,k):
        return sum(int(t[k]) for t in m if t["mode"]==mode)
    def head(mode,name):
        return (name,*(total(mode,k) for k in
                      ("complete","eligible","registration","exposed","added","missing","same_set")))
    files=[v for v in a if v["status"]=="inspected"]
    special=changed()
    assert set(special)==set(NAMES)
    cells=[]
    for k in special:
        t=one("checkpoint_pairs",model=k,mode="payload")
        cells.append((hub(k),*(t[f] for f in ("sites","registration","exposed","added","missing"))))
    b.add("mechanism","checkpoint-offset","同一组发布权重，换存放顺序会命中另一批调用",f"""
    在前两组模型使用的 27 个检查点中，{len(files)} 个发布了 safetensors 文件。逐一核实 853 个 LayerNorm 的缩放量与偏置，包括文件内的字节区间、检查点加载器交给模型的向量，以及数值是否完全相同。另两份 GCViT 的权重为其他格式，未纳入。此页只检查 FP32 起点与四元素对齐的关系。

    {tab("布局|完整模型|可比处|注册命中|本列命中|新增|消失|位置同",
         [head("default","默认加载"),head("assign","引用文件"),head("payload","仅数据区")])}

    参照物按模块注册顺序将权重打平。命中表示不满足向量化的地址要求。新增和消失是每个可比位置相对注册顺序的变化。位置同要求整个模型可比且所有命中位置完全相同。

    **默认加载**把值复制到原有 CPU 参数。**引用文件**用 assign=True，{len(c):,} 个地址除以 16 的余数都与文件物理位置吻合。{sum(int(t["header"])%4!=0 for t in files)} 个文件的数据起点连四字节都未对齐，剔除因此不适用的 {total("assign","unaligned_element")} 处。**仅数据区**从 16 字节对齐的新起点复制整个数据区，保留每个张量的相对偏移。两次构造按相反顺序加载模型，逐行记录一致。

    {tab("所有位置均改变判定的模型|总处数|注册命中|数据区命中|新增|消失",cells)}

    此处没有将文件起点当成实际 CUDA 地址。即便值与形状完全相同，加载过程也可能重新分配存储。五个模型的干预按所有位置均改变判定这一条件选择。
    ""","CHECKPOINT_LAYOUT.md CHECKPOINT_HEADER.md checkpoint_files.csv checkpoint_coordinates.csv checkpoint_pairs checkpoint_totals",kind="dense")


def direction(t):
    return {"faster":"↓","slower":"↑","inside":"·","unresolved":"?","ineligible":"排除","unstable":"波动"}[t]


def direct(t):
    label=direction(t["direction"])
    if label in ("排除","波动"):
        return label
    return pct(t["ratio"],2)+label


def models(b):
    if not (TABLES/(D+"effects.csv")).exists():
        return
    checks=rows(D+"checks")
    nodes=rows(D+"graphs")
    assert len(checks)==840 and len(nodes)==120
    selected=changed()
    z=[]
    u=[]
    for k in selected:
        copies=[]
        for l in ("reg","payload"):
            a=one(D+"effects",model=k,layout=l,base="old",arm="new")
            q=one(D+"effects",model=k,layout=l,base="old",arm="select")
            trace=rows(D+"graphs",model=k,arm=l+"_new")
            assert len(trace)==3
            observed={t["changed"] for t in trace}
            assert len(observed)==1
            copies.append((observed.pop(),direct(a),direct(q)))
        z.append((hub(k),*(v for col in copies for v in col)))
        differences=[]
        for a in ("new","aa","select"):
            g=one(D+"effects",model=k,layout="interaction",arm=a,base="old")
            effect=fmt(g["delta"],1,signed=True)
            if g["direction"] in ("ineligible","unstable"):
                effect=direction(g["direction"])
            differences.append(effect)
            if a=="new":
                band=fmt(g["delta_lo"],1)+" – "+fmt(g["delta_hi"],1)
                predicted="增" if g["expected"]=="higher" else "减"
        u.append((NAMES[k],predicted,differences[0],band,*differences[1:]))
    f=rows(D+"effects",layout="interaction",base="old",arm="new")
    b.add("models","checkpoint-impact","将发布权重的偏移带到 A100，只移动缩放量和偏置",f"""
    在所有位置均改变判定的五个模型上，将文件数据区完整复制至显存。只让目标 LayerNorm 的两组参数分别采用注册打平或文件数据区的位置。其他参数沿用相同地址。模型、权重和图像不变。FP32、批量 1，三个进程各 7 张图，21 轮配对计时。按已有布局结果追加本实验，仅考察 PyTorch #107287。

    {tab("模型|注册多核|全换|选换|数据区多核|全换|选换",z)}

    多核指从一个向量化核变成两个核的调用次数。全换与选换均在各自布局下和全旧整模比较。选换在权重起点不合要求的位置保留旧版。↑ 和 ↓ 表示复测区间越过 ±1%，· 在范围内，? 未决。

    {tab("模型|预计|差分 µs|复测区间|重复旧版|选换差分",u)}

    每个计时块内先求全新减全旧，再用文件数据区减注册打平。新增多核调用的布局预计更慢。{sum(yes(t,"match") for t in f)} / 5 个模型的两轮区间均支持该方向。重复旧版与选换沿用相同差分法。其他节点记录在 {sum(yes(t,"native_other") for t in nodes)} / {len(nodes)} 张图中与注册布局旧图一致。

    {sum(yes(t,"valid") for t in checks)} / {len(checks)} 个前向结果通过三种参考的数值门槛，{sum(yes(t,"top") for t in checks)} 个的最高分类均相同。控制实验不代表应用默认保留文件布局。
    ""","CHECKPOINT_FORWARD.md checkpoint_forward_checks checkpoint_forward_graphs checkpoint_forward_effects",kind="dense")
