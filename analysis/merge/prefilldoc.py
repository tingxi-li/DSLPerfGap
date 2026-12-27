"""Static launch metadata, controlled geometry and re-paired baselines."""
from book import rows,one,fmt,pct,tab,yes,figure
from figures import Canvas,INK,BLUE,RUST,GREY,TEAL,GBG,RBG,LINE,pos
from kvdoc import OLD

G="prefill_grid"
F="prefill_full"
C="prefill_checks"
B="prefill_denominator"
Q="q25_3"
T="tiny"
MODELS=((Q,"Qwen2.5-3B"),(T,"TinyLlama"))
ARMS={"aa":"旧版复本","u1":"展开 1","u2":"展开 2","w8":"8 warps","m64":"64 行",
      "m32":"32 行","m16":"16 行","m64u1":"64 行，展开 1","value":"仅换 V","new":"合并版","hybrid":"新算法旧 V"}


def grid(arm,c=2,h=16,kv=2,d=128):
    return one(G,arm=arm,chunk=c,d=d,heads=h,kv_heads=kv,length=2048,prep="evict")


def pair(model,chunk,base):
    return one(B,model=model,chunk=chunk,base=base,arm="new")


def time(model,chunk,arm):
    return one(F,model=model,chunk=chunk,arm=arm)


def baseline():
    c=Canvas("prefill-baseline","保持合并版不变，改用另一个参照实现",302)
    x=pos(-90,65,175,572)
    c.text(4,20,"模型",16,INK,700)
    c.end(148,20,"查询",16,INK,700)
    c.point(188,14,BLUE,5)
    c.text(200,20,"原始父提交",16,BLUE,700)
    c.point(329,14,RUST,6,"diamond")
    c.text(342,20,"父提交仅改循环展开",16,RUST,700)
    c.end(669,20,"原始",16,BLUE,700)
    c.end(772,20,"干预后",16,RUST,700)
    c.rect(x(-90),34,x(0)-x(-90),213,GBG)
    c.rect(x(0),34,x(65)-x(0),213,RBG)
    c.xaxis(x,[-80,-60,-40,-20,0,20,40,60],34,247)
    c.line(4,140,772,140,LINE,1.3)
    for i,(model,name) in enumerate(MODELS):
        for j,q in enumerate((1,2,128)):
            y=53+i*109+j*33
            if not j:
                c.text(4,y+5,name,16,INK,700)
            a,b=[pair(model,q,base) for base in ("old","u1")]
            c.end(148,y+5,q,16,INK,500)
            xp,xq=(x(100*(float(r["ratio"])-1)) for r in (a,b))
            c.line(xp,y-4,xq,y+4,GREY,1.8)
            for item,xx,yy,color,kind,col in ((a,xp,y-4,BLUE,"circle",669),(b,xq,y+4,RUST,"diamond",772)):
                c.point(xx,yy,color,5,kind)
                c.end(col,y+5,pct(item["ratio"]),16,color,700)
    c.mid(372,294,"合并版相对耗时变化（%）",15,GREY)
    return c.finish()


def mechanism(b):
    data=[]
    assert len(rows(G))==len(rows(G,valid=1,strict=1,same_code=1))==1584
    for d in (64,128):
        for c in (1,2,128):
            def groups(arm):
                return rows(G,d=d,chunk=c,arm=arm,prep="evict")
            def rate(arm):
                return " / ".join(str(sum(yes(r,k) for r in groups(arm))) for k in ("gain","harm"))
            z=[float(r["ratio"]) for r in groups("new")]
            assert len(z)==12
            data.append((d,c,fmt(min(z),3)+" – "+fmt(max(z),3),
                         *(rate(a) for a in ("new","value","hybrid","u1"))))
    b.add("mechanism","prefill-grid","为何多个查询有时能加速将近十倍？",f"""
    固定一条请求，改变查询头数 16 或 32，每个 KV 头共享 1、2 或 8 个查询头，总长 512 或 2,048。把这 12 种几何与两个头维 d 和三种查询长度交叉。相同形状从同一张量取值，在两个维度之间共享前 64 个特征。以下为清缓存后的只读计时，单位是输入个数。

    {tab("d|查询|合并版 r 范围|合并快 / 慢|换 V|恢复 V|展开 1",data)}

    末四列均相对父提交，按 1.10 倍加速和 1.20 倍耗时分别报告确认快、慢的项数。“换 V”指保留旧算法改用新 V。“恢复 V”指在新算法上还原旧 V。“展开 1”只改旧算法的一项启动参数。

    **单 token 损失可以由布局解释。** 换 V 在 24 项全部引入损失，恢复 V 在这 24 项都消除确认损失。旧预填充路径从未启动，修改其循环展开没有明显效果。

    **多 token 收益依赖头维。** 头维 128、查询 2 时，只改 V 的耗时变化不足 3%。此时仅修改旧预填充的展开参数就能在全部 12 项上产生很大收益。头维 64、查询 128 时，新算法反而在 9 项上确认回归。

    三个进程中各点首个核的二进制摘要稳定。与密集 FP32 参考比较，所有候选的相对 L2 均不超过 0.001。两种缓存准备、全部 72 个输入上，确认进程 A/A 比例偏差最大 {fmt(max(float(r["aa"]) for r in rows(G))*100,2)}%。控制实验在看到初始大效应后设计。
    ""","PREFILL.md prefill_grid prefill_runs prefill_static",kind="dense")

    table=[]
    for arm,name in ARMS.items():
        a=grid(arm)
        table.append((name,a["regs"],a["stack"],a["ldl"],a["stl"],
                      fmt(a["new_us"],1),fmt(grid(arm,128)["new_us"],1),"是" if yes(a,"exact") else "否"))
    b.add("mechanism","prefill-static","旧预填充的启动配置足以改变比较结果",f"""
    使用 Qwen2.5-3B 的几何，16 个查询头、2 个 KV 头、头维 128、总长 2,048。父提交[启动参数]({OLD}attention/ops/prefix_prefill.py#L844-L900)为 128 行、64 列、4 个 warp、缓存循环展开 4。中间七行沿用旧算法，只改所列参数。

    {tab("配置|寄存器|栈 B|LDL|STL|查询 2 µs|查询 128 µs|同值",table)}

    在计时外追踪实际启动的函数。前四列数值来自首个核的机器码和静态资源记录，寄存器和栈按线程计。两列时间包含全部读取调用。同值指查询 2 时输出与本算法原版逐位相等，合并版及新算法旧 V 取合并版为参照。

    从展开 4 到 1，栈由 5,856 B 减至 688 B，同时每个线程占用更多寄存器，静态局部加载与存储指令也大幅减少。查询 2 的读取从约 3,183 µs 降至约 349 µs。另改为 8 个 warp 也可以得到很大收益。

    **解释边界。** 改动启动参数会同时改变编译产物的多个属性。能定位到旧路径对启动配置的敏感性。没有硬件计数器，不能把指令条数当作运行时局部访存次数，也无法把收益完全归于某一种资源。
    ""","PREFILL.md prefill.py prefill_static prefill_grid",kind="dense")


def models(b):
    times=[]
    checks=[]
    for model,label in MODELS:
        for chunk in (1,2,128):
            u=pair(model,chunk,"u1")
            new=time(model,chunk,"new")
            other=pair(model,chunk,"old")
            assert all(new[k]==other[k] for k in ("lower","upper","ratio"))
            assert u["base_exact"]=="18" and yes(new,"stable_aa")
            times.append((label,chunk,fmt(float(new["old_us"])/1000),
                          *(fmt(float(time(model,chunk,a)["new_us"])/1000) for a in ("u1","m64","m64u1","new")),
                          pct(u["ratio"])))
            checks.append((label,chunk,pct(u["lower"])+" 至 "+pct(u["upper"]),
                           u["same_top1"]+" / 12",pct(u["min_same_top1"]),pct(u["max_same_top1"])))
    b.add("models","prefill-model","同一个合并版，换参照后收益还剩多少？",f"""
    重测两种模型，总长 2,048，全部层切换，保留页写入。只在旧版的预填充分支改缓存循环展开，每条请求内重新计算合并版相对调整后旧版的耗时比。这个比较用于解释之前的大幅加速，不改变 PR 的历史结果。

    {figure(baseline(),"同一图回放实验中，每个标记代表合并版相对一种旧版的耗时变化。未改时展开 4，干预后展开 1。")}

    {tab("模型|查询|旧 ms|展开 1|64 行|两者|合并 ms|对展开 1",times)}

    Qwen 查询 2 时，合并版相对原始父提交减少约 102 ms。仅降低旧版展开就能得到类似收益。合并版相对这一参照反而增加 3.25%。查询 128 时增加 38.16%。TinyLlama 查询 2 时仍然少用 5.92%。

    查询 1 的代码根本不执行预填充。此时多个对照之间仍有小幅差别，图捕获和地址等因素会影响计时。所有设置的两轮确认 A/A 中位数偏差均小于 1%。
    ""","PREFILL.md prefill_full prefill_denominator prefill_compare.py",kind="dense")
    audit=[]
    for model,label in MODELS:
        for chunk in (1,2,128):
            results=[one(C,model=model,chunk=chunk,arm=a) for a in ("old","new","u1","m64")]
            assert all(x["valid"]=="18" for x in results)
            audit.append((label,chunk,*(fmt(x["stock_l2"],5) for x in results[:2]),
                          *(x["exact"]+" / 18" for x in results[1:])))
    b.add("models","prefill-agreement","数值相符到什么程度，哪些对照能支撑结论？",f"""
    以下为合并版对旧版展开 1 的比较。保留相同图和请求，先在每个计时块内直接取比值，再取请求中位数。每个进程有 6 篇文档，每篇 11 个计时块。区间覆盖两次确认中按文档重采样的 95% 区间。两个比较使用同一批观测，属于看到初步结果后的解释性分析。

    {tab("模型|查询|耗时变化区间|同首选|最小变化|最大变化",checks)}

    “同首选”只保留两个实现对最后位置的首选 token 都与原生参考相同的确认请求。最后两列是保留请求的范围。在 6 个设置中，限制到这些请求没有改变方向。

    ### 参考误差和相对于父提交的逐位一致性

    {tab("模型|查询|旧 L2|新 L2|合并同值|展开 1 同值|64 行同值",audit)}

    L2 为三轮中相对原生 SDPA 的最大相对误差。所有参照均通过 0.005 门槛，但逐元素绝对与相对容差各 0.001 的检查未通过。仅改展开的 108 次输出均与旧版逐位相等。Qwen 更改行数后，多 token 输入不能满足这一强条件。

    这些证据只覆盖同一历史下的一次前向，无法推出生成文本相同。这里的“同值”以父提交为准，与只读表中按各自算法核对的口径不同。
    ""","prefill_checks prefill_paired prefill_denominator graph_report.py",kind="dense")
