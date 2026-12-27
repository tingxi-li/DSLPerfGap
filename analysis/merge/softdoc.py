"""K3. Within-change launch and model controls."""
from book import EXP,TABLES,load,fmt,pct,rows,one,tab,yes
from atendoc import pr
FIRST=122970
NEXT=144679


def method(b):
    binaries=load(TABLES.parent/"soft_sections.csv")
    assert len(binaries)==306 and all(t["old_hash"]==t["adapted_hash"] for t in binaries)
    cases=load(EXP/"soft_grid.csv")
    assert len(cases)==260
    data=[]
    for n in (1024,1025,1028,1152,9216,12256):
        q,=[v for v in cases if int(v["pr"])==FIRST and v["stage"]=="sweep" and int(v["n"])==n and v["dtype"]=="fp32"]
        def show(s):
            route,block,mem=s.split("/")
            if route=="persistent":
                return "行内并行"
            return ("通用" if route=="general" else "共享")+f" · {block}"
        data.append((n,*(show(q[k]) for k in ("old","wide","new","small","small_generic"))))
    b.add("mechanism","soft-design","Softmax 的分块和共享内存路径可以分开检验",f"""
    对 {pr(FIRST)} 和 {pr(NEXT)}，我们固定各自的 GPU 指令，只在 CPU 侧修改计算分支和启动参数。分别抽取三个对照库的 84、90 和 132 段设备代码，逐段核对字节，与对应原版全部相同。每个 PR 各有 130 个输入，跨宽度、行数、精度与地址偏移。

    ### 同一个线程块变化，在两份代码中各做一次

    下表是 {pr(FIRST)} 的 FP32 预期路径。数字是每个线程块的线程数。共享表示整行放入共享内存，通用路径仍可占用少量归约空间。对 1024 列及以下的输入，保留原有的按行归约。

    {tab("列数|旧版|旧版扩大块|新版|新版恢复块|再禁止整行缓存",data,"rlllll")}

    若旧版只扩大线程块也会变慢，而新版还原原块大小就不再回归，支持块大小的解释。若切换到不同的核，需要在两端固定使用通用核再比较。另在新版的大块上关闭整行缓存，分离这部分成本。

    **靠近容量上限时，两个因素会联动。** 12,256 个 FP32 值占 49,024 字节。新版 1,024 线程需要 128 字节归约空间，两项之和恰好达到 49,152 字节，未满足严格小于上限的条件。512 线程只需 64 字节，检查结果随之改变。预检中据此修订了一个启动标签，保留了原始记录。

    {pr(NEXT)} 的对照单独恢复长度 1,024 的原分支上限、关闭新增寄存器分支，再同时恢复两者。这里的两次历史改动有中间提交，不能视为直接相邻的版本。
    ""","SOFT.md SOFT_CUTOFF.md soft_grid.csv soft_build.py soft_design.py",kind="dense")


def deployment(b):
    models=load(EXP/"score_path_models.csv")
    docs=load(EXP/"score_path_docs.csv")
    assert len(models)==4 and len(docs)==9 and len({v["context_sha"] for v in docs})==9
    names={"p70":"Pythia 70M","pythia":"Pythia 410M","qwen":"Qwen2.5 0.5B","q3":"Qwen3 0.6B"}
    t=[]
    for v in models:
        k=v["model"]
        url="https://huggingface.co/"+v["repo"]+"/tree/"+v["revision"]
        t.append((f'[{names[k]}]({url})',v["layers"],v["heads"],v["kv"],
                  f'{int(v["heads"])*1025:,}',6+7*int(k in ("qwen","q3"))+int(k in ("p70","qwen"))))
    assert sum(g[-1] for g in t)==40
    b.add("models","soft-deploy","先检查注意力路径是否还会调用 Softmax",f"""
    用 PyTorch {pr(FIRST)} 和 {pr(NEXT)} 的两对历史 CUDA 实现，重放四个语言模型的真实注意力分数。每次只处理一条请求。在 Hugging Face 的显式注意力路径中，记录第一层实际传给 Softmax 的张量，再测相同位置、前半和全部层的替换。

    {tab("预训练模型|层|查询头|KV 头|整段 1,025 时行数|配置",t)}

    **从一个节点到整个模型。** 先测已转为 FP32 的归一化，再计入原精度转入与转出。整模返回最后一个位置的完整词表分数，要求命中指定层数。切回模型的 SDPA 路径，保留同一组替换钩子，检验其是否还调用目标实现。

    **同一总长，改变这次处理的长度。** 1,025 个词元分别一次输入、末段输入 128 个、仅输入 1 个。后两种在计时外用原始 SDPA 模型建立 KV 前缀。缓存拼接保留在前向里。每个配置使用 9 篇 QMSum 会议上下文，按文档及全文摘要排除早前用过的材料。

    Qwen 追加长上下文，覆盖 9,215、9,216 和 9,217。主体使用 BF16，另有两项 FP32 对照。这里研究已有前缀下的调用，未让被测实现生成此前的缓存。为录制计算图，掩码中的标量零使用同类型的设备填充，逐条对照原模型。

    **判定。** 每次先合并同一请求内的 31 对算子或 15 对模型计时。9 份请求在三个进程中各占 3 份，取第二至第八顺序统计量形成描述区间，另要求每个进程的中位数也支持该方向。整模主判定要求所有请求通过数值检验。此处的请求数和估计方法与上一节不同。
    ""","SCORE_PATH.md SCORE_MASK.md score_path_models.csv score_path_docs.csv score_path_design.py",kind="dense")


def effects(b):
    if not (TABLES/"soft_effects.csv").exists():
        return
    labels={"small":"还原块","small_generic":"还原并禁缓存","warp1024":"还原上限","no_reg":"关寄存器",
            "both":"两者都做"}
    totals=[]
    for arm,title in labels.items():
        for phase,name in (("evict","单次"),("repeat","连续")):
            z=one("soft_summary",arm=arm,phase=phase,subset="all")
            assert int(z["harmed"])==sum(int(z[k]) for k in ("rescued","remains","unresolved"))
            totals.append((title,name,z["valid"],z["harmed"],z["rescued"],z["remains"],z["unresolved"],
                           z["robust"],z["strong"],z["penalty"]))
    checks=[]
    for phase,tag in (("evict","单次"),("repeat","连续")):
        for arm in ("small","small_generic"):
            x=one("soft_summary",phase=phase,arm=arm,subset="all")
            checks.append((tag,labels[arm],x["harmed"],x["sufficient"],x["same_removed"],x["same_both"]))
    b.add("mechanism","soft-evidence","只改启动配置，多少个已确认的回归能消失",f"""
    每项修改各有 130 个输入。前两种干预用于 {pr(FIRST)}，余下三种用于 {pr(NEXT)}。单次计时前读写 256 MiB，连续计时前刚刚执行过相同的调用。每轮 31 个随机配对块。先找出实际版本中确认变慢的输入，再干预新版，旧版作为共同基线。

    {tab("干预|计时|有效|回归|解除|仍慢|未决|严慢|严解|代价",totals,"llrrrrrrrr")}

    解除要求干预后的两个区间上界都 ≤ 1.20。严慢再要求多重比较校正、重复旧版稳定且增加超过 2 µs。严解除此之外，还要求干预后相对旧版同时上界 ≤ 1.20，且相对新版加速超过 1.10×。代价是原先确认加速，干预后反而确认回归的输入数。

    {tab("计时|第一项干预|回归|仅放大也慢|同路径解除|两者都有",checks,"llrrrr")}

    第二张表在 {pr(FIRST)} 的回归输入上问两个问题。旧实现只放大线程块能否引起回归？新版干预在保持同一核路径时能否消除回归？“两者都有”要求同一个输入同时满足两项。只有“还原块”行只撤除一项改动。
    ""","SOFT.md soft_summary soft_effects soft_cells soft_runs",kind="dense")
    soft_widths(b)


def soft_widths(b):
    a,c=[],[]
    paths={"persistent":"行内","general":"通用","shared":"共享","register":"寄存"}
    def item(p,n,after="new",before="old"):
        return one("soft_cells",pr=p,n=n,dtype="fp32",stage="sweep",phase="evict",before=before,after=after)
    def show(u):
        if not yes(u,"valid"):
            return "排除"
        return fmt(u["ratio"],3)+("↑" if yes(u,"harmed") else "↓" if yes(u,"gain") else "")
    def path(v):
        return paths[v.split("/")[0]]
    for n in (1024,1025,1028,1152,1280,2048,9216,12256):
        get=lambda name,base="old":item(FIRST,n,name,base)
        z=get("new")
        a.append((f"{n:,}",path(z["target"]),show(z),show(get("wide")),show(get("small")),
                  show(get("small_generic")),show(get("generic","wide")),show(get("new","wide"))))
    for n in (1024,1025,2048,2049,9215,9216,9217):
        get=lambda name:item(NEXT,n,name)
        z=get("new")
        c.append((f"{n:,}",path(z["source"]),path(z["target"]),*(show(get(k)) for k in
                  ("new","warp1024","no_reg","both"))))
    b.add("mechanism","soft-crossed","相邻列数上的路径、线程块与核实现",f"""
    FP32、1,024 行，单次图重放。数字为三轮配对中位数的中位数，↑、↓ 分别为两轮复测都确认回归或加速。对 {pr(FIRST)}，前四个数以旧版为基线。放大为只把旧线程块增至 1,024。恢复为新版采用旧大小。再禁缓存指还禁止按整行缓存。

    {tab("列数|新路径|新版|放大|恢复|再禁缓存|核差异|含分派",a,"rlrrrrrr")}

    **最后两列**改以放大块的旧实现为分母。核差异让两边都走通用核，含分派则让新版在条件允许时自行选共享内存核。1,024 列处都保留行内并行。分支选择同时受对齐、整除和动态共享内存上限影响。

    {tab("列数|旧路径|新路径|新版|还原上限|关寄存器|两者都做",c,"rllrrrr")}

    第二张表换为 {pr(NEXT)}，分母全为该 PR 的父版本。将行内并行上限从 2,048 降回 1,024 与禁用寄存器分支是两个不同操作。二者有先后次序。9,216 列对应每个线程至多九个元素，增加一列就越过寄存器分支的上限。
    ""","SOFT.md SOFT_CUTOFF.md soft_cells soft_nodes soft_grid.csv",kind="dense")


def retention(p,ph,arm):
    old={t["index"]:t for t in rows("soft_cells",phase=ph,pr=p,before="old",after="new")}
    after={t["index"]:t for t in rows("soft_cells",phase=ph,pr=p,before="old",after=arm)}
    assert len(old)==130 and old.keys()==after.keys()
    gain=lambda group:{k for k,v in group.items() if yes(v,"gain")}
    harm=lambda group:{k for k,v in group.items() if yes(v,"harmed")}
    assert all(yes(v,"valid") for group in (old,after) for v in group.values())
    x,y=gain(old),gain(after)
    s,t=harm(old),harm(after)
    return len(s),len(t),len(x),len(y&x),len(x-y),len(y-x),len(y)


def tradeoffs(b):
    if not (TABLES/"soft_cells.csv").exists():
        return
    out=[]
    variants=[(FIRST,"small","还原块"),(FIRST,"small_generic","再关整行缓存"),
              (NEXT,"warp1024","还原上限"),(NEXT,"no_reg","关寄存器"),(NEXT,"both","两者都做")]
    for p,arm,name in variants:
        for ph,k in (("evict","单次"),("repeat","连续")):
            out.append((name,k,*retention(p,ph,arm)))
    q=retention(FIRST,"evict","small")
    v=retention(NEXT,"evict","both")
    assert q==(47,0,22,11,11,14,25) and v==(19,0,49,0,49,0,0)
    pairs=[]
    for ph,label in (("evict","单次"),("repeat","连续")):
        first={t["index"]:t for t in rows("soft_cells",phase=ph,pr=FIRST,before="old",after="new")}
        second={t["index"]:t for t in rows("soft_cells",phase=ph,pr=NEXT,before="old",after="new")}
        assert first.keys()==second.keys() and len(first)==130
        info=lambda group,s:{k for k,t in group.items() if yes(t,s)}
        for key,state in (("harmed","慢"),("gain","快")):
            g=info(first,key)
            a,d=[len(g&info(second,u)) for u in ("harmed","gain")]
            pairs.append((label,state,len(g),a,d,len(g)-a-d))
    b.add("mechanism","soft-retention","消除一次回归，会保留原先的收益吗？",f"""
    在同一组 130 个输入上，比较原始修改和干预版本各自相对旧版的时间。另数干预前后都确认加速、只在干预前加速以及只在干预后加速的输入数。门槛与上一页相同。前两项用于 {pr(FIRST)}，后三项用于 {pr(NEXT)}。

    {tab("干预|计时|原慢|仍慢或新增|原快|保留|失去|新增|现快",out,"llrrrrrrr")}

    **同一条操作建议有不同代价。** 第一次修改恢复块大小后，单次执行的 47 个慢点全部解除，原有 22 个快点中保留 11 个。第二次同时恢复两项调度，19 个慢点消失，49 个快点也全部消失。失去一项确认加速，不一定导致确认回归。

    {tab("计时|前一改动|输入|后一项慢|后一项快|其余",pairs,"llrrrr")}

    后一项另有自己的旧基线。三轮输入逐项核对摘要。第二表展示先前确认有方向的输入在后一次修改上的表现，不能视为同一旧版本下两个候选实现的排名。
    ""","SOFT.md soft_records soft_cells soft_summary soft_effects",kind="dense")
