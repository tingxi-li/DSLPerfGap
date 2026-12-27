"""Matched heads and stride controls inside vLLM #16828."""
from book import TABLES,fmt,one,pct,rows,tab,yes

P="prompt_geometry_"
SOURCE="https://github.com/vllm-project/vllm/commit/01c22335baa03dbbc3ae662c76a089ff1c5b5742"


def sample(n=8192):
    s=rows(P+"width",length=n)
    return sorted(s,key=lambda t:(int(t["heads"]),int(t["grouping"])))


def time(t,k,d=2):
    return fmt(float(t[k])/1000,d)


def read(t,d,name,kind="summary"):
    return one(P+kind,case=t["case"],d=d,contrast=name)


def rate(t,k,d=3):
    return fmt(t[k],d) if yes(t,"stable") else "排除"


def label(t):
    return t["heads"]+" / "+t["kv"]


def width(b):
    if not (TABLES/(P+"width.csv")).exists():
        return
    x=rows(P+"checks")
    assert len(x)==3*384
    wide=[u for u in x if u["d"]=="128"]
    table,extra=[],[]
    cases=sample()
    for a in cases:
        table.append((label(a),*(time(a,key+str(d)) for d in (64,128) for key in ("old_us","new_us")),
                      rate(a,"ratio64"),rate(a,"ratio128"),rate(a,"relative")))
        y=one(P+"width",heads=a["heads"],kv=a["kv"],length=2048)
        extra.append((label(a),rate(a,"width_old"),rate(a,"width_new"),
                      f'{rate(a,"lower")} – {rate(a,"upper")}',time(a,"absolute_us"),
                      rate(y,"ratio64"),rate(y,"ratio128")))
    b.add("mechanism","prompt-width","头宽的作用来自哪一边",f"""
    从同一批有效数据出发。把 16 个查询头和 2 个 KV 头分别复制，维持每个查询访问的键和值不变。从 64 维扩大到 128 维时补零。两边都以 1 / 8 缩放。旧版和合入版分别记为旧、新。实际启动规模由各自实现计算。下表为空历史的 8,192 个词元，前四个计时列单位为毫秒。

    {tab("Q / KV|旧 64|新 64|旧 128|新 128|比 64|比 128|比之比",table)}

    每个宽度计算新除以旧。末列取同一轮内两组比值相除，128 作分子。它也等于新代码的扩宽代价除以旧代码的扩宽代价。下表另列比之比的复测包络、两宽度下绝对时间差的变化量，以及总长 2,048 的对照。

    {tab("Q / KV|旧扩宽|新扩宽|比之比区间|差分 ms|短 64|短 128",extra)}

    三轮 {sum(yes(t,"valid") for t in x):,} / {len(x):,} 次检查通过。宽版去掉补零后，与同条件 64 维输出逐值一致 {sum(yes(t,"narrow") for t in wide)} / {len(wide)} 次。该实验由长提示结果启发。相同数学输出下的表示变化，不能直接解释两个独立模型的全部差距。
    ""","PROMPT_GEOMETRY.md prompt_geometry_width prompt_geometry_effects prompt_geometry_checks",kind="dense")
    old_side(b)
    new_side(b)


def old_side(b):
    t=one(P+"width",heads=32,kv=32,length=8192)
    data=[]
    for d in (64,128):
        for arm,name,comp in (("old","原始","change"),("u1","展开 1","vs_unroll"),
                              ("m64","块高 64","vs_row"),("m64u1","共同","vs_joint")):
            g=rows(P+"checks",case=t["case"],arm=arm,d=d)
            a=g[0]
            assert all(len({y[k] for y in g})==1 for k in ("registers","stack","ldl","stl"))
            row=read(t,d,comp)
            data.append((d,name,a["registers"],a["stack"],a["ldl"],a["stl"],time(row,"old_us"),
                         rate(row,"ratio")))
    change=[]
    for a in sample():
        pairs=[read(a,d,k) for d in (64,128) for k in ("unroll","row","joint")]
        change.append((label(a),*(rate(v,"ratio") for v in pairs)))
    x=rows(P+"checks")
    changed=[a for a in x if not yes(a,"exact")]
    b.add("mechanism","prompt-old","空历史上的旧版为何对头宽敏感",f"""
    固定 8,192 个提示词元。旧版先处理提示，再经过一个解码分派。将第一段缓存循环的展开参数从 4 调到 1，或把查询块高从 128 改成 64。即使空历史下没有缓存词元需要读取，参数也可能改变同一个内核里的其余代码。下表固定 32 / 32。耗时指带写入的整次调用。

    {tab("宽|旧版设置|寄存器|栈字节|LDL|STL|旧 ms|新 / 旧",data)}

    表中寄存器与栈取自第一段的编译结果。LDL 和 STL 是反汇编中两种局部内存指令的静态计数，不能当成执行次数。下表直接将每种调整与未经更改的旧版比较。共同指同时调两个参数。比值小于 1 表示旧实现用时减少。

    {tab("Q / KV|展开 64 维|块高|共同|展开 128 维|块高|共同",change)}

    调整参数还会改变生成代码的其他部分。{len(changed)} / {len(x):,} 项结果未与对应原版逐值重合。相对 FP32 参考，全部检查中最大相对 L2 为 {fmt(max(float(z["l2"]) for z in x),6)}。保留原本的 0.002 数值判据。
    ""","PROMPT_GEOMETRY.md prompt_geometry_summary prompt_geometry_checks prefill.py",kind="dense")


def new_side(b):
    table=[]
    for a in sample():
        for d in (64,128):
            r=[rate(read(a,d,k),"ratio") for k in ("k","v","kv","causal","all","vs_old_bound")]
            v=read(a,d,"stride","effects")
            table.append((label(a),d,*r,time(v,"delta")))
    ch=[v for v in rows(P+"checks") if v["arm"] in ("key","value","both","skip","bound")]
    g=[z for z in rows(P+"effects",length=8192,contrast="stride") if yes(z,"stable")]
    b.add("mechanism","prompt-strides","只改变缓存步幅的已知信息",f"""
    合入后的 K、V 缓存最后一维步幅均为 1。保持内存排列、编译器版本与输入不变，依照[上游的两处参数修改]({SOURCE})，将最后一维步幅分别或共同声明为编译期常量。另看只限制因果边界和两类修改同时生效。仍计一次预填充的缓存写入和注意力。

    {tab("Q / KV|宽|只 K|只 V|K 和 V|只限制|合用|合用 / 旧|交互 ms",table)}

    五个改动列都以 #16828 合入版为分母。合用 / 旧以 #16828 之前的版本为分母。交互取同一计时轮中“两项共同 − 只 K − 只 V ＋ 两项均不改”的时间，用毫秒表示。{len(g)} 个有效条件中有 {sum(z["sign"]=="higher" for z in g)} 个区间全为正，{sum(z["sign"]=="lower" for z in g)} 个全为负。

    两种长度中，{sum(yes(t,"exact") for t in ch)} / {len(ch)} 次干预与合入版逐值相同。这里检验两行声明在 #16828 上的效果。不能把后续快照的全部变化归于该修改。该提交不加入主样本。
    ""","PROMPT_GEOMETRY.md prompt_geometry_design.py prompt_geometry_summary prompt_geometry_effects prompt_geometry_checks",kind="dense")
