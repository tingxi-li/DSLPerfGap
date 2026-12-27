"""Public developer data, functional tests and bit-width interventions in CUB."""
from collections import Counter
from statistics import geometric_mean,median

from book import one,rows,tab,link,fmt,pct,yes,figure,EXP,load
from figures import Canvas,pos,GREY,INK,LINE,PALE,GBG,RBG,TEAL,BLUE,RUST

URL="https://github.com/NVIDIA/cccl/"
P=URL+"pull/12763"
GIT=URL+"blob/00fbdafb98550d9218848be90c358aaf7f17153d/"
ACT=URL+"actions/runs/45151859883"
TEST=GIT+"cub/test/catch2_test_device_radix_sort_keys.cu#L114-L162"
HEAD=GIT+"cub/cub/device/dispatch/tuning/tuning_radix_sort.cuh"
S="radix_summary"
G="radix_grid"
L="scaled_length"
J="scaled_joint"
C="scaled_cells"
U="scaled_interactions"


def count(series,key):
    return sum(yes(z,key) for z in series)


def controlled(k,b,n=2**20):
    return one(G,panel="controlled",phase="direct",k=k,v=0,n0=n,last=b)


def contrast(k,z,n=2**20,table=C):
    return one(table,source="bounded",k=k,last=5 if k==8 else 8,end=z,v=0,phase="direct",arm="new",n0=n)


def scaled(i,s,phase="direct",window="window"):
    return one(J,source=s,index=i+{"original":0,"prefix":36,"million":72}[s],phase=phase,range=window)


def render_steps():
    c=Canvas("radix-steps","排序的请求位数和新旧耗时比",275)
    y=pos(.68,1.5,212,36)
    c.text(3,19,"新旧耗时比",15,INK,700)
    for j,(k,x0,d) in enumerate(((8,69,26),(16,338,26))):
        left=x0-d/2
        right=x0+(k-.5)*d
        c.mid((left+right)/2,19,f"有符号 {k} 位键",16,INK,700)
        c.rect(left,y(1.5),right-left,y(1.2)-y(1.5),RBG)
        c.rect(left,y(1/1.10),right-left,y(.68)-y(1/1.10),GBG)
        for v in (.8,1,1.2,1.4):
            c.end(left-8,y(v)+5,fmt(v,1),14,GREY)
            c.line(left,y(v),right,y(v),GREY if v==1 else LINE,1.6 if v==1 else 1,"3 3" if v==1.2 else "")
        for b in range(1,k+1):
            r=controlled(k,b)
            x=x0+(b-1)*d
            value=float(r["ratio"])
            tint=RUST if yes(r,"harmed") else TEAL if yes(r,"gain") else GREY
            c.line(x,y(1),x,y(value),tint,2.5)
            c.point(x,y(value),tint,5.5,"square" if yes(r,"harmed") else "circle")
            c.mid(x,230,b,14,INK,700 if b in ((5,6) if k==8 else (8,9)) else 400)
    c.mid(400,262,"从最低位起，请求参与排序的位数",16,INK)
    return c.finish()


def plot_scale():
    c=Canvas("radix-length","同一功能测试，短输入、扩长输入和全键对照",355)
    c.point(25,15,BLUE,4.5)
    c.text(37,20,"原长度",16,BLUE,700)
    c.point(174,15,RUST,5,"square")
    c.text(187,20,"扩到 1,048,576",16,RUST,700)
    c.point(411,15,TEAL,5,"diamond")
    c.text(426,20,"同一长输入，全键",16,TEAL,700)
    c.end(770,20,"升序与降序分行",14,GREY)
    for side,k in enumerate((8,16)):
        x0=397*side
        x=pos(.49,1.45,x0+97,x0+365)
        c.mid(x0+43,50,f"I{k} 位段",15,INK,700)
        c.rect(x(1.2),61,x(1.45)-x(1.2),259,RBG)
        for v in (.6,.8,1,1.2,1.4):
            c.mid(x(v),50,fmt(v,1),14,INK,700 if v==1 else 400)
            c.line(x(v),61,x(v),320,GREY if v==1 else LINE,1.6 if v==1 else 1,"4 3" if v==1.2 else "")
        for u in range(18):
            j=u+18*side
            a=scaled(j,"original")
            d=scaled(j,"million")
            f=scaled(j,"million",window="full")
            y=67+14.4*u
            if u%2==0:
                c.text(x0+3,y+12,f'[{a["first"]}, {a["last"]})',14,INK)
            else:
                c.line(x0+2,y+7,x0+365,y+7,PALE)
            c.end(x0+83,y+4,"↓" if u%2 else "↑",13,GREY)
            c.line(x(a["ratio"]),y,x(d["ratio"]),y,LINE,2)
            c.point(x(d["ratio"]),y,RUST,4.6,"square")
            c.point(x(a["ratio"]),y,BLUE,3.8)
            c.point(x(f["ratio"]),y,TEAL,4.5,"diamond")
    c.mid(388,349,"新旧耗时比，虚线为 1.20",15,INK)
    return c.finish()


def evidence(b):
    trials=rows(S,panel="reported",arm="new",phase="direct")
    assert len(trials)==count(trials,"valid")==208 and count(trials,"gain")==202 and count(trials,"stable")==207
    assert count(trials,"harmed")==0
    table=[]
    for key,role in ((8,"keys"),(8,"pairs"),(16,"keys"),(16,"pairs"),("","both")):
        subset=[t for t in trials if not key or (int(t["k"])==key and (role=="keys")==bool(t["v"]=="0"))]
        assert subset
        cells=[one("radix_gates",width=key,role=role,source=s,subset="all")
               for s in ("reported","ratio0","ratio1","ratio2")]
        assert all(yes(x,"admitted") and not int(x["slower"]) for x in cells)
        label=("I"+str(key)+("　键值对" if role=="pairs" else "　仅键")) if key else "全部"
        table.append((label,len(subset),*(fmt(x["gain"],3) for x in cells),
                      fmt(cells[1]["worst"],3),count(subset,"gain")))
    jobs=load(EXP/"radix_jobs.csv")
    check=[{job["job"] for job in jobs if job["target"].endswith(f"_keys.lid_{i}.key_bits_{k}")}
           for k in (8,16) for i in range(4)]
    assert len(set.union(*check))==7

    b.add("changes","cub-public","有公开性能表和测试记录的一次合并",f"""
    **扩展 G。** {link("CUB",12763,"NVIDIA CCCL #12763")} 调整 SM80 上基数排序的[算法选择]({HEAD})。它在评论里给出 A100 的[仅排序键]({P}#issuecomment-7097351859)和[键值对]({P}#issuecomment-7097366372)对比。我们有意选取这份受支持的成功案例。它独立于前面的项目，不能用来估计回归发生率。

    ### 先核对开发基准

    从公开的 488 行中，取涉及本次策略变化的 8 位和 16 位有符号键，保留全部 208 项。每项从低位到高位排完整个键。覆盖 4 种长度、两种偏移宽度、不同熵和 5 种值宽。表中用各行新旧时间比的几何平均取倒数。最差列为第 0 轮最大的 r，越小越好。

    {tab("种类|项数|公开 ×|第 0 轮|第 1 轮|第 2 轮|最差 r|确认快",table)}

    本地三轮的 **208 项逐项都更快**，全部通过正确性检查。确认快要求两轮上界均低于 1 / 1.10。另有 1 项 A/A 偏差超过 5% 且至少 2 µs。去掉它，确认快从 202 变为 201，第 0 轮平均加速仍有 1.467×。本地对应维度和熵分组，随机数生成器、内存分配与事件计时独立于项目。

    ### 还知道哪些测试真的跑过

    [Actions 记录]({ACT})和[其中一条日志]({ACT}/job/137664260321)给出任务级证据。7 个任务的 CTest 成功条目涉及这两种键宽。它们支持项目执行过功能测试的判断，无法证明某个具体随机种子、一次 A100 功能测试或一个合并时强制执行的性能门槛。

    下一步从测试程序直接取出输入，检查公开表是否遗漏某种合法调用。
    ""","RADIX.md radix_public.csv radix_jobs.csv radix_gates radix_summary",kind="dense")

    cases=rows(G,panel="functional",phase="direct")
    assert len(cases)==36 and count(cases,"gain")==4 and not count(cases,"harmed")
    assert count(cases,"full_gain")==36
    selected=[]
    for i in (2,3,4,5,20,21,22,23):
        r=one(G,index=i,panel="functional",phase="direct")
        selected.append((f'I{r["k"]}',f'[{r["first"]}, {r["last"]})',
                         "降序" if yes(r,"descending") else "升序",fmt(r["full_ratio"],3),
                         *(fmt(r["ratio"+str(j)],3) for j in range(3)),fmt(r["lower"],3)))
    f=one("radix_policies",phase="direct",strategy="low_bits",budget=2)
    seconds=sum(float(t["seconds0"]) for t in cases)
    assert f["inputs"]=="[2, 20]" and count(cases,"alarm")==0
    b.add("changes","cub-tests","功能测试覆盖位段，计时能发现遗漏吗？",f"""
    [上游 Catch2 测试]({TEST})允许只按键的一段二进制位排序。记 [a, b) 为从最低位起的第 a 位到第 b − 1 位。空区间保留输入顺序。每种键宽有 9 个区间，各含升序和降序两种调用。先原样抽取长度和键值，在同一块内交错测该区间和完整键。

    ### 三个种子，三个独立进程

    实际抽到 155,779、181,832、156,358 个元素。每一轮分别运行改动前后两个测试程序，要求两端输入及输出字节一致，并用 NumPy 独立校验符号位处理与稳定排序。下表列出从 0 开始的全部非空位段。全键列是三轮中位 r，末列为两次确认的较小下界。

    {tab("键|位段|顺序|全键|第 0 轮|第 1 轮|第 2 轮|下界",selected)}

    **使用全键，36 / 36 确认更快。使用原位段，仅 4 / 36 确认更快，0 / 36 确认回归。** 其中 16 个空区间是保留输入顺序的对照。事先选的 I8 低两位和 I16 低五位没有报警。

    ### 这次不能算作一次漏报

    36 项第 0 轮直接测量用 {fmt(seconds,2)} 秒，前两项为 {fmt(f["seconds"],3)} 秒，均含同块的对照调用。另计 3 轮测试程序和输入捕获共 {fmt(sum(float(x["elapsed"]) for x in rows("radix_unit")),2)} 秒，排除编译。此处没有已知的正例，无法用它估计策略召回率。后面的扩长测试单独标记为事后实验。
    ""","RADIX.md radix_unit radix_grid radix_checks radix_policies",kind="dense")


def mechanism(b):
    grid=rows(G,panel="controlled",phase="direct")
    assert len(grid)==count(grid,"valid")==464 and count(grid,"harmed")==22 and count(grid,"strict")==20
    assert count(rows(G,panel="controlled",phase="graph"),"harmed")==20
    assert all(int(x["n0"])>=1048576 for x in grid if yes(x,"harmed"))
    raw=[]
    for k,z in ((8,5),(8,6),(16,8),(16,9)):
        x=controlled(k,z)
        raw.append((f'I{k}',f'[0, {z})',fmt(x["old_us"],1),fmt(x["new_us"],1),
                    x["base_kernels"],x["new_kernels"],fmt(x["ratio"],3),fmt(x["merge_ratio"],3)))
    b.add("mechanism","cub-digit","同一批键，为什么多排一位能改变方向？",f"""
    **扩展 G。** {link("CUB",12763)} 改了算法选择。先保持输入不变，从最低位起，逐一增加参与排序的位数。下图取 1,048,576 个随机有符号整数，升序，只排键，32 位计数。图中每一点都是独立的排序请求。

    {figure(render_steps(),"红方块为确认回归，绿色圆点为确认加速，灰色为其余结果。两幅图的纵轴相同。")}

    {tab("键|位段|旧 µs|新 µs|旧核数|新核数|PR 比|合并比",raw)}

    ### 旧算法与新算法的分界不同

    [旧版多趟排序]({URL}blob/f5f3aedcd4c898359b677b27618be48e90004177/cub/cub/device/dispatch/dispatch_radix_sort.cuh) 对 I8 每趟最多处理 5 位，对 I16 最多 7 位。每趟有向上扫描、桶计数扫描、向下分配三个核。新版 Onesweep 每趟处理 8 位，另有初始化和直方图等固定工作。

    I8 从 5 到 6 位跨过旧算法的边界，旧侧多一趟。I16 从 8 到 9 位跨过新算法的边界，新侧多一次扫描。表内耗时为直接调用的各自中位数，r 为配对比的中位数。核数来自另一次图捕获，只数核节点。PR 基线到提交和第一父提交到合并的两组比较方向一致。
    ""","RADIX.md radix_grid radix_nodes results/radix_builds.csv",kind="dense")

    table=[]
    for k,v in ((8,0),(8,32),(16,0),(16,32),(32,0),(32,32)):
        c,g=[one("radix_groups",panel="controlled",phase=t,k=k,v=v,bits="all") for t in ("direct","graph")]
        table.append((f"I{k}","仅键" if not v else "值 32 位",c["rows"],c["gain"],
                      c["harmed"],g["harmed"],c["strict"],fmt(c["worst"],3)))
    cache=rows(G,panel="controlled",phase="direct",harmed=1)
    assert count(cache,"stable")==len(cache)
    b.add("mechanism","cub-grid","同一策略改动在多大范围内有损失？",f"""
    单个有利于解释的例子可能掩盖不受影响的调用。把键宽、是否携带 32 位值、输入长度和排序位段组合成完整检查表。I8 和 I16 从最低位开始遍历所有位宽，I32 只检查 1、5、7、8 和 32 位。源代码对 I32 的算法选择没有变化。

    {tab("键|数据|项数|直接快|直接慢|图慢|严判慢|最差 r",table)}

    在 464 项中，有 22 项直接调用确认回归，全部通过 A/A 和 +2 µs 对照，并在合并提交对上复现。再要求两对版本各自的单侧秩界都超过 1.20，保留 20 项。调整覆盖同组的 464 项和两次确认。两项未保留的都是携带值的 I8。图回放检出 20 项。

    ### 哪些输入没出问题

    {tab("元素个数|配置数|确认慢|直接计时最差 r",[
    (f"{n:,}",len(d),count(d,"harmed"),fmt(max(float(z["ratio"]) for z in d),3))
    for n in sorted(set(int(a["n0"]) for a in grid)) for d in [[x for x in grid if int(x["n0"])==n]]])}

    4,864 是[单块路径]({GIT}cub/cub/device/dispatch/dispatch_radix_sort.cuh#L1111-L1157)的边界。在它前后各加一项没有触发回归。损失集中在最大的两个长度。项目的性能表已经包含大长度，功能测试已经包含窄位段，接下来把这两个维度交叉。
    ""","radix_groups radix_grid radix_summary radix_report.py",kind="dense")


def scaled_tests(b):
    changes=rows(L,source="original",phase="direct",range="window")
    unit=rows("scaled_checks",source="original",phase="initial")
    assert len(unit)==count(unit,"prefix_equal")==count(unit,"offset_equal")==108
    assert not count(changes,"short_harm") and count(changes,"long_harm")==14
    assert all(yes(x,"positive") for x in changes if yes(x,"long_harm"))
    m=rows(J,source="million",phase="direct",range="window")
    assert count(m,"adjusted")==count(m,"harm2")==count(m,"harmed")==count(m,"alarm")==14
    assert not any(yes(q,"harmed") for q in rows(J,range="full"))
    assert all(yes(q,"valid") and yes(q,"stable") for q in rows(J))
    assert count(rows(J,source="million",phase="graph",range="window"),"adjusted")==12
    assert sum(int(x["shared"]) for x in rows("scaled_rebuild"))==638

    b.add("mechanism","cub-scale","把功能测试放大到公开基准的长度",f"""
    **事后对照。** 在看到长度和位宽的交互后，换三个新种子，重新运行[原测试]({TEST})。再编译一份测试程序，保留生成器的调用，只将抽取长度替换为公开表的第二个规模 1,048,576。保持原来的偏移、排序方向、位段、64 位长度类型和检查。两个版本的原程序、扩长程序都通过。

    {figure(plot_scale(),"每一行是一个位段与排序方向。蓝圆与红方块分别为短输入和扩长输入的原测试，绿菱形在同一个长输入上排完整个键。显示 PR 两侧直接调用的三轮中位比。符号可重合。")}

    ### 长度与位段缺一不可

    这次原程序抽到 222,973、164,160、248,302。108 对短输入都与扩长输入的等长前缀逐字节一致，临时区偏移也相同。另把长输入截短复测，仍然 0 / 36 确认回归。**扩长后原位段有 14 / 36 确认回归**，I8 有 6 项、I16 有 8 项。完整键仍是 0 / 36。

    所有长输入回归在 PR 和合并两对版本上都成立，图回放也有 14 项。一次成功的功能检查和一次成功的全键性能测试，可能同时遗漏这类组合。这里的 14 项共用同一个 PR，扩长是在看到本机结果后提出的，不能给新测试方法记 14 次独立成功。
    ""","SCALED.md scaled_build.py scaled_cases scaled_checks scaled_length scaled_joint",kind="dense")

    table=[]
    for i in (2,20):
        for s in ("original","prefix","million"):
            x=scaled(i,s)
            f=scaled(i,s,window="full")
            table.append((f'I{x["k"]}',f'[0, {x["last"]})',{"original":"原长","prefix":"截短","million":"扩长"}[s],
                         fmt(x["ratio"],3),fmt(x["replica"],3),fmt(x["strict_lo"],3)+" – "+fmt(x["strict_hi"],3),
                         fmt(f["ratio"],3)))
    b.add("mechanism","cub-scale-ci","扩长实验的对照和不确定性",f"""
    两个低位段在最初的功能测试中已经选定。下表用新种子，旧测试抽样为原长，长输入前缀为截短。PR 与合并是同一改动的两次版本比较，不能增加独立样本数。最后一列是同一输入在 PR 两侧的全键时间比。

    {tab("键|窗口|长度|PR 比|合并比|同时区间|全键比",table)}

    ### 一个同时覆盖各项比较的区间

    108 种输入各测窗口与全键，再加下页 140 项等价排序。合计 356 项，同时覆盖两对版本、两个计时器、两个确认进程和两个尾部，共 5,696 个单侧界。在每个进程内，按 31 个配对块排序，取第 4 与第 28 个 r。基于二项分布与 Bonferroni 调整，目标联合覆盖率至少 95%。它依赖进程内各块对中位数的独立符号假设。

    表中区间取两轮和两对版本下界的最小值、上界的最大值。原长与扩长单独测量，不把同一序号的块当成配对。扩长下界除以原长上界，I8 得到 1.143，I16 得到 1.107。14 个直接回归都通过同时界，并且增加量的两轮普通区间下界均超过 2 µs。图回放严格保留 12 项。

    ### 哪些结果能复核

    新构建的四个测试程序与另一目录从头构建的程序逐段比对，638 段 GPU 指令都匹配。时延和数值检查分开留档。该试验并未修改仓库中的原始测试，也没有推测上游当时使用的随机数。
    ""","scaled_rebuild scaled_design.py scaled_runs scaled_joint scaled_report.py",kind="dense")

    detail=[]
    for k,bits in ((8,5),(16,8)):
        for z in (bits,bits+1,k):
            a=contrast(k,z)
            detail.append((f"I{k}",z,fmt(a["old_us"],1),fmt(a["new_us"],1),a["base_kernels"],
                           a["new_kernels"],fmt(a["ratio"],3),pct(a["ratio"],1)))
    length=[]
    for n in (65536,262144,524288,786432,1048576):
        length.append((f"{n:,}",*(fmt(contrast(k,z,n)["ratio"],3) for k,z in ((8,5),(8,6),(16,8),(16,9)))))
    f=contrast(8,6,table=U)
    g=contrast(16,9,table=U)

    b.add("mechanism","cub-same","输入和输出逐项一样，多请求一位会怎样？",f"""
    进一步固定排序结果。令 I8 数值都在 0–31，I16 都在 0–255。额外参与排序的位全部相同。不论请求 5、6 还是 8 位，第一组都应输出相同顺序。携带值时用原始行号验证相同键之间的稳定顺序。表一为 1,048,576 个元素，仅键，直接调用。

    {tab("键|请求位数|旧 µs|新 µs|旧核数|新核数|r|耗时变化",detail)}

    **I8** 多一位时，旧版变为 {fmt(f["old"],2)} 倍，新版为 {fmt(f["new"],2)} 倍。新旧 r 之比的配对区间为 {fmt(f["effect_lo"],3)}–{fmt(f["effect_hi"],3)}。**I16** 的旧版变为 {fmt(g["old"],2)} 倍，新版为 {fmt(g["new"],2)} 倍，区间为 {fmt(g["effect_lo"],3)}–{fmt(g["effect_hi"],3)}。这是两轮常规区间的外包络。I16 的方向反转依然存在，但 9 位的损失低于 20% 门槛。

    {tab("元素个数|I8 排 5 位|I8 排 6 位|I16 排 8 位|I16 排 9 位",length)}

    表二每列用相同数组的前缀。140 项中只有 3 项直接回归，均为不带值、5 位且长度至少 524,288 的 I8。换成 32 位键，数值和排序任务不变，80 项对照均无回归。维护者需要测试接口允许的等价请求，尤其在调度策略把它们分到不同实现时。
    ""","scaled_grid.csv scaled_cells scaled_joint scaled_interactions scaled_nodes",kind="dense")
