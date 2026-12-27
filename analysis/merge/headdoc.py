"""M2e. Hold content fixed while changing the representation of attention heads."""
from book import TABLES,figure,fmt,one,rows,tab,yes
from deploydoc import pr
from figures import Canvas,BLUE,INK,TEAL,GREY,PALE,pos

MODES=("compact","fixed")
SIZES=(64,65,256)
HEADS=[(14,2,64)]+[(16,k,d) for k in (2,4,8) for d in (64,128)]


def full(m,h,k,d):
    return f"{m}-{h}-{k}-{d}"


def value(n,m,h,k,d,contrast="balance"):
    return one("decode_heads_summary",n=n,code=full(m,h,k,d),contrast=contrast)


def difference(t):
    if t["sign"] in ("invalid","unstable"):
        return "排除"
    return fmt(t["delta"],3,signed=True)+("" if t["sign"] in ("higher","lower") else "?")


def comparison():
    c=Canvas("headcompare","同一注意力内容在七种头配置、两种步幅和三种长度下的分区成本差",354)
    c.text(4,21,"B  /  µs",16,INK,700)
    for j,(tag,col,shape) in enumerate([("紧凑",TEAL,"circle"),("固定步幅",BLUE,"square")]):
        c.point(280+100*j,15,col,5,shape)
        c.text(292+100*j,21,tag,16,col,700)
    c.text(4,56,"H / K / D",15,GREY,700)
    for i,dims in enumerate(HEADS):
        y=83+38*i
        if i%2==0:
            c.rect(0,y-17,776,35,PALE,.7)
        c.text(4,y+5," / ".join(map(str,dims)),15,INK,700 if i==0 else 400)
    for j,n in enumerate(SIZES):
        origin=136+j*215
        x=pos(-1.5,1,origin,origin+186)
        c.mid(origin+93,56,f"{n} 词元",16,INK,700)
        c.xaxis(x,[-1.5,-1,-.5,0,.5,1],66,328)
        for i,dims in enumerate(HEADS):
            for m,offset,col,shape in (("compact",-6,TEAL,"circle"),("fixed",6,BLUE,"square")):
                t=value(n,m,*dims)
                a,b,d=[float(t[k]) for k in ("lo","delta","hi")]
                assert -1.5<=a<=b<=d<=1
                y=83+i*38+offset
                ok=t["sign"] not in ("invalid","unstable")
                c.line(x(a),y,x(d),y,col if ok else GREY,2.5)
                c.point(x(b),y,col if ok else GREY,4,shape if ok else "cross")
    return c.finish()


def heads(b):
    if not (TABLES/"decode_heads_crossed.csv").exists():
        return
    chk=rows("decode_heads_checks")
    assert len(chk)==630
    count=lambda f:sum(yes(v,f) for v in chk)
    pairs=[]
    for k in (2,4,8):
        for m in MODES:
            a=value(65,m,16,k,64)
            z=value(65,m,16,k,128)
            t=one("decode_heads_crossed",source=a["code"],target=z["code"],n=65)
            pairs.append((k,"紧凑" if m=="compact" else "固定",difference(a),difference(z),
                          difference(t),f'[{fmt(t["lo"],3)}, {fmt(t["hi"],3)}]'))
    b.add("mechanism","lm-heads","同样的注意力内容，哪一种分区开销更大？",f"""
    对 {pr(3510)} 的第一段，把每个 KV 头的程序数 G 从 4 增到 64。对第二段，把归约项数 R 从 4 增到 64。两个内核始终各调用一次。用 **B = T(64, 4) − T(4, 64)** 比较两种代价。B 为正表示只增加 G 更贵，为负表示只增加 R 更贵。图中横线覆盖十份确认请求的组内差中位数，点是两轮中位数的平均。

    {figure(comparison(),"首行为 Qwen2.5 原始输入。其余六行重复已有的头或对向量补零。H 为查询头数，K 为 KV 头数，D 为头宽。")}

    ### 固定 65 个词元和 16 个查询头，把头宽加倍

    {tab("K|步幅|B₆₄|B₁₂₈|配对变化|变化范围",pairs,"rlrrrr")}

    单位 µs。? 表示范围含零。投影回原来的 14 个头后，{count("valid")} / {len(chk)} 项通过数值检查，{count("projected_exact")} 项与原始结果逐值一致。时间变化来自输入的表示方式。此处没有切换模型权重或估算整模延迟。
    ""","DECODE_HEADS.md HEAD_RECORD.md decode_heads_summary decode_heads_crossed decode_heads_checks",kind="dense")
    contrasts(b)


def contrasts(b):
    tests=rows("decode_heads_crossed")
    assert len(tests)==87
    groups=[]
    for axis,label in (("query","查询头 14 → 16"),("kv","KV 头 2、4、8 两两比较"),
                       ("width","头宽 64 → 128"),("combined","从原始到 16 / 8 / 128"),
                       ("layout","紧凑 → 固定步幅")):
        g=[t for t in tests if t["axis"]==axis]
        def hits(f,x):
            return sum(v[f]==x for v in g)
        def above(code):
            return f"{hits(code,'higher')} / {hits(code,'lower')}"
        groups.append((label,len(g),above("sign"),above("half"),
                       sum(v["sign"] in ("invalid","unstable") for v in g)))
    grid=[]
    for h,k,d in HEADS:
        z=[difference(value(65,"compact",h,k,d,tag))
           for tag in ("grid_4","grid_8","grid_16","grid_32","grid_at64","read_at64")]
        grid.append(("/".join(map(str,(h,k,d))),*z))
    b.add("mechanism","lm-head-size","改变头数、头宽和步幅，分别能解释多少？",f"""
    取 15 份会议文本的首层。把两组各 7 个查询头的最后一个头各复制一次，每个 KV 头分别保留 1、2、4 份连续副本，保证每个查询仍看到完全相同的键值。头宽 128 时新增维度填零，缩放仍为 1/8。复用各个张量的首地址。固定步幅时全部按 16 / 8 / 128 预留空间，部分结果每项占 130 个单精度数。

    {tab("哪项变化|对数|B 增 / 减|超过 0.5 µs|排除",groups)}

    在同一计时组内先求 B，再求下一个配置减前一个配置。第三列要求十份确认请求同号，第四列再要求全部超过绝对门槛。末列包括数值不合格或旧图重复漂移。其余项没有分清方向。各对复用同一批请求。

    ### 固定总长 65、紧凑步幅和 R = 64，逐次加倍 G

    {tab("H/K/D|4 → 8|8 → 16|16 → 32|32 → 64|4 → 64|增 R",grid)}

    单位 µs，正数表示该步更慢。问号表示十份请求或重复图无法一致分清方向。“增 R”固定 G = 64 并把 R 从 4 增到 64。每列单独配对汇总，不要求各步相加恰好等于全程。增加 KV 头数还改变分组比例、可调度任务数量和数据量。增加头宽也改变每份部分结果中标量的位置。上述干预无法进一步指认某级缓存。
    ""","DECODE_HEADS.md decode_heads_design.py decode_heads_changes decode_heads_pairs decode_heads_times",kind="dense")


def numerical(b):
    if not (TABLES/"head_exact_widths.csv").exists():
        return
    tests=rows("head_exact_widths")
    docs=rows("head_exact_documents")
    keep=[x for x in tests if yes(x,"all_eligible")]
    scoped=[x for x in tests if all(yes(x,k) for k in ("enough","valid","stable","subset_stable"))]
    assert scoped
    change=lambda k:max(abs(float(q[k+"_shift"])) for q in scoped)
    shifts=max(change("wide"),change("narrow"))
    req=[]
    for n in SIZES:
        z=rows("head_exact_documents",n=n)
        assert len(z)==15
        req.append((n,*(sum(yes(v,"all_exact") for v in z if int(v["run"])==i) for i in (0,1,2)),
                    sum(int(v["exact"]) for v in z),sum(int(v["same"]) for v in z),
                    fmt(max(float(x["max_l2"]) for x in z),7)))
    values=[]
    for n in SIZES:
        for k in (2,4,8):
            def selector(m):
                x=one("head_exact_widths",n=n,k=k,layout=m)
                return (fmt(x["difference"],3),fmt(x["difference_exact"],3) if x in scoped else "—",
                        "全" if x in keep else "部分")
            values.append((n,k,*selector("compact"),*selector("fixed")))
    b.add("mechanism","lm-exact","只保留恢复原头后逐值相同的请求",f"""
    先按每次投影检查能否与 14 头结果逐值相同，再单独检查字节摘要。前三列给出五份请求中全部 14 个配置都逐值相同的请求数。逐值和字节列分别以 210 为分母。末列为投影对原注意力输出的最大相对 L2 误差。

    {tab("总长|首轮|复测一|复测二|逐值|字节|最大误差",req)}

    ### 把头宽从 64 增至 128，B 的变化量是否依赖原容差？

    {tab("总长|K|紧凑|取交集|覆盖|固定|取交集|覆盖",values,"rrrrcrrc")}

    单位 µs，H = 16。覆盖为“全”时，原来每项比较的两种头宽在 15 份文档中都逐值相同，共 {len(keep)} / {len(tests)} 项。取交集时，同一长度下的所有配置都只使用共同满足逐值条件的请求，各轮至少三份，重新核对两端重复图漂移。{len(scoped)} 项保留。B 的点估计至多移动 {fmt(shifts,3)} µs，B 的配对变化至多移动 {fmt(change("difference"),3)} µs。

    这是看到前两轮输出后增加的敏感性分析。原判据要求所有复测请求方向一致，因此删去部分请求后仍同号不构成新的复现。
    ""","HEAD_EXACT.md head_exact.py head_exact_widths head_exact_documents decode_heads_checks",kind="dense")
