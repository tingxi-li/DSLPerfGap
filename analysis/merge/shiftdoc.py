"""The masked score values missed by a shape-only menu."""
from statistics import mean
from book import EXP,TABLES,load,rows,one,tab,fmt,pct,figure,yes
from figures import Canvas,BLUE,GREY,INK,LINE,PALE,RBG,RUST,TEAL,pos

NAMES={30217:"Paddle #30217",31821:"Paddle #31821",4058:"OneFlow #4058",38602:"Paddle #38602"}
NET={"swint":"T","swins":"S","swin":"B","swin2t":"V2 T8","g06p":"S3 T",
     "g06n":"B384","g07p":"V2 T16","g07n":"V2 B256"}


def alternating(before):
    c=Canvas("swin-alternation","Swin-B 在同形状的相邻位置上出现交替耗时",301)
    c.text(4,17,"9,216 × 144   ·   FP16   ·   新旧耗时比",15,INK,700)
    c.point(380,12,BLUE,5)
    c.text(392,17,"普通窗口",15,BLUE,700)
    c.point(503,12,RUST,6,"diamond")
    c.text(515,17,"移位窗口",15,RUST,700)
    c.end(770,17,"横轴为块编号",15,GREY)
    x=pos(0,17,172,751)
    for i,pr in enumerate((30217,31821)):
        data=sorted([r for r in before if r["first"]=="451" and r["pr"]==str(pr) and r["dtype"]=="f16"],
                    key=lambda z:int(z["site"]))
        assert len(data)==18 and all((v["m"],v["n"])==("9216","144") for v in data)
        start=39+i*130
        y=pos(.95,1.65,start+92,start)
        c.text(4,start+27,"#"+str(pr),19,INK,700)
        c.text(4,start+51,"开发未达标" if i==0 else "开发达标",15,GREY)
        c.text(4,start+76,str(sum(t["label"]=="loss" for t in data))+" 处慢",15,RUST,700)
        for j in range(1,18,2):
            c.rect(x(j)-14,y(1.65),28,y(.95)-y(1.65),RBG)
        for t in (1,1.2,1.4,1.6):
            p=RUST if t==1.2 else LINE
            c.line(x(0)-15,y(t),x(17)+15,y(t),p,1,"4 3" if t==1.2 else "")
            c.end(x(0)-23,y(t)+4.5,fmt(t,1),14,RUST if t==1.2 else GREY)
        for j,z in enumerate(data):
            use=z["role"]=="shift"
            assert use==(j%2==1) and z["source"]==f"layers.2.blocks.{j}.attn.softmax"
            assert .95<=float(z["lo"])<=float(z["hi"])<=1.65
            color=RUST if use else BLUE
            c.line(x(j),y(z["lo"]),x(j),y(z["hi"]),color,1.7)
            c.point(x(j),y(z["ratio"]),color,5.5 if use else 4.5,"diamond" if use else "circle")
            c.mid(x(j),start+114,str(j),14,GREY)
    return c.finish()


def observed(b):
    if not (TABLES/"vtrace_cases.csv").is_file():
        return
    role={t["site"]:t["role"] for t in load(EXP/"shift_sites.csv")}
    q=rows("vtrace_cases",op="softmax",input="real",phase="cold",batch=1)
    a=[dict(t,role=role[t["site"]]) for t in q if t["site"] in role]
    assert len(a)==144*8*2
    assert not any(yes(t,"example") and t["role"]=="shift" for t in a)
    g=alternating(a)
    total=[]
    for p in (30217,31821):
        z=[t for t in a if t["pr"]==str(p)]
        cells=[]
        for v in ("shift","borrow","none"):
            h=[t for t in z if t["role"]==v]
            cells.extend([len(h),sum(t["label"]=="loss" for t in h),sum(t["strict"]=="loss" for t in h)])
        total.append(("#"+str(p),*cells))
    loss=[t for t in a if t["label"]=="loss"]
    assert len(loss)==76 and sum(t["role"]=="shift" for t in loss)==74
    b.add("mechanism","swin-roles","为什么同形状的首次调用会漏掉回归？",f"""
    回看八个 Swin 模型的 144 个 Softmax 调用。49 个会给部分分数加 −100，屏蔽移位后跨界的注意力。另有 49 个形状相同的前一位置和 46 个其他普通位置。**按形状在整个分类器清单上取第一次，49 个加掩码的位置全都没有入选。**

    {figure(g,"Swin-B 输入 384 像素，第三阶段共 18 个块。取单次图回放。点为两轮比值中位数的均值，竖线为两轮与两份父版的区间外界。虚线是回归门槛。")}

    {tab("改动|移位|慢|严|前一|慢|严|其他|慢|严",total)}

    合并两种精度。八个 Softmax 改动中上表两项在这些模型发生回归。76 个慢点中 74 个带掩码。#30217 的 56 个慢点都在移位位置，#31821 有两个例外。层间还有权重和输入差异，先用这个事后观察提出问题，再单独干预掩码。
    ""","VTRACE.md vtrace_cases vtrace_repeats shift_sites.csv SHIFT.md",kind="dense")


def section(b):
    observed(b)
    if (TABLES/"shift_cases.csv").is_file():
        live(b)
        choice(b)
        transfer(b)
        supports(b)
        sweep(b)
    if (TABLES/"soft_round_checks.csv").is_file():
        numerator_checks(b)
        norm_ratios(b)
        norm_curve(b)
    if (TABLES/"soft_round_static.csv").is_file():
        codepaths(b)
    if (TABLES/"soft_pad_effects.csv").is_file():
        pad_probe(b)
        pad_effect(b)
        pad_natural(b)
    if (TABLES/"shift_full_effects.csv").is_file():
        network(b)
        accumulation(b)
        validation(b)
        predict(b)
        if (TABLES/"shift_budget_examples.csv").is_file():
            budget(b)
    if (TABLES/"soft_scope_models.csv").is_file():
        intervention(b)
        edit_sites(b)
        edit_full(b)
        repair(b)


PH={"cold":"单次","repeat":"重复"}
PR=(30217,31821,38602,4058)
TYPES={"f16":"半","f32":"单"}
ROLES={"shift":"掩码","borrow":"借用"}
HOW={"first":"首处","second":"次处","last":"末处","masked":"优先掩码","uniform":"随机"}
FULL=("new","shift","plain")
DISPLAY={"new":"全换","shift":"仅移位","plain":"仅普通"}
CLASS={"loss":"慢","gain":"快","bounded":"界内","unresolved":"未定","unstable":"漂移","invalid":"无效"}


def live(b):
    table=[]
    for pr in PR:
        for dt,name in TYPES.items():
            base=dict(pr=pr,dtype=dt)
            for phase,kind in PH.items():
                t=one("shift_native",phase=phase,role="all",**base)
                q=[one("shift_native",phase=phase,role=role,**base) for role in ROLES]
                other=one("shift_native",phase=phase,role="none",**base)
                table.append((pr,name,kind,t["invalid"],t["unstable"],t["gain"],t["loss"],
                              t["plus2"],q[0]["loss"],q[1]["loss"],other["loss"]))
    b.add("mechanism","swin-repeat","换三张图片重测，原生得分还能触发回归吗？",f"""
    保留上一批的八个 Swin。用三张不同的新图，每轮取一张，每个改动均跑全部 144 个位置。旧版、重复旧版和新版分别重放。图像特征、模型路径和实际注意力输入取自对应模型和精度。此表仅用原生得分。

    {tab("PR|精|图|错|漂|快|慢|加绝对|移|前|余",table)}

    精度为 FP16 或 FP32。错为数值无效，漂为重复旧版不稳定。快要求两轮复测在两份旧版下均快逾 1.10 倍，慢要求增时逾 20%。加绝对另需增加逾 2 µs。移、前、余是 49 个移位、49 个前一、46 个剩余位置各自确认慢的数量。

    先前的慢点集中在 Paddle #30217 与 #31821，另加入 Paddle #38602 和 OneFlow #4058。前两项参与了问题的提出。不能把新图像当作新的 PR。
    ""","SHIFT.md shift_sites.csv shift_native shift_cases shift_checks",kind="dense")


def choice(b):
    lines=[]
    per=[]
    for mode,name in PH.items():
        for code,policy in HOW.items():
            x=one("shift_policy",pr="all",phase=mode,strategy=code)
            assert int(x["tests"])==192
            detail=[one("shift_policy",pr=pr,phase=mode,strategy=code) for pr in PR[:2]]
            def n(k):
                return fmt(x[k],2 if code=="uniform" else 0)
            lines.append((name,policy,n("positive"),n("unknown"),n("alarm"),n("located"),n("unconfirmed"),
                          n("joint")+" / "+x["harmful"]))
            if mode=="cold":
                per.append((policy,*(fmt(a["located"],2 if code=="uniform" else 0)+" / "+a["positive"] for a in detail)))
    b.add("testing","swin-choice","每个形状只测一个位置，首处和次处差多少？",f"""
    **同样测 192 次，单次回放取首处命中 2 组，次处、末处和掩码优先都命中 21 组。** 四项改动与两种精度的每个组合各花 24 次。按行列数跨模型分组，每组选一个原生输入。阳为至少一个位置确认回归的组，疑为未确认回归且有无效或漂移的组。命中还要在所选点首轮报警，余警为未确认的报警。末列按改动和精度合并。

    {tab("模式|选法|阳|疑|报警|命中|余警|检出单元",lines)}

    {tab("单次图回放|#30217 命中 / 阳|#31821 命中 / 阳",per)}

    16 个混合形状中首处都无掩码，次处和末处都有。缺少掩码或次处时回退到首处。随机为独立抽取的期望。掩码优先没有稳定胜过位置规则。成本只对齐次数。此处已知模型结构和先前观测。
    ""","SHIFT_REPLAY.md shift_shapes shift_policy check_consumers.py",kind="dense")


def transfer(b):
    table=[]
    for p in PR:
        for role,r in ROLES.items():
            for dt,d in TYPES.items():
                a=one("shift_counts",pr=p,dtype=dt,phase="cold",role=role,other=64,target="change")
                table.append((p,r,d,a["loss100"],a["loss_other"],a["larger"],a["strict_larger"],
                              a["smaller"],a["bounded"],a["both"],a["exact_larger"]))
    b.add("mechanism","swin-penalty","掩码位置不变，只把扣分从 64 改为 100",f"""
    采集真实加法前的分数和掩码，保持全部输入输出地址和计算图实例不变。在 49 个移位位置改扣分，在另 49 个普通位置借用相邻掩码。分数写入不计时。下表只看单次图回放，精度为半精度或单精度。

    {tab("PR|位置|精|慢100|慢64|增|严|降|内|同值|同且增",table)}

    慢列分别测试历史改动。增直接检验 100 下的新旧耗时比是否大于 64 下的 1.10 倍。严列对全部干预对比同时校正。降低于 1/1.10，内为区间严格在两界间。每行剩余项含未定、漂移、无效。

    同值要求三轮的两个旧版、新版以及从 FP64 参照舍入的结果各自跨扣分完全相同，末列还要求确认增大。这里检验的是实验输入，不能直接修改其他网络的掩码。
    ""","SHIFT.md shift_counts shift_cases shift_changes shift_paired",kind="dense")


def supports(b):
    tbl=[]
    for p in PR:
        for phase,ph in PH.items():
            for role,g in ROLES.items():
                def get(other,target):
                    return one("shift_counts",pr=p,phase=phase,role=role,dtype="all",other=other,target=target)
                a=get(64,"change")
                old=get(64,"old")
                new=get(64,"new")
                tbl.append((p,ph,g,old["larger"],new["larger"],a["larger"],a["strict_larger"],
                            a["unresolved"],int(a["invalid"])+int(a["unstable"]),
                            get(0,"change")["larger"],get(160,"change")["bounded"]))
    b.add("mechanism","swin-control","哪一版对扣分更敏感？",f"""
    每行合并两种精度，共 98 个位置与精度的组合。除右侧两列外，都以 64 为起点，检验改到 100 的影响。升指配对区间下界均超过 1.10，分别在两个复测进程和两份父版中成立。

    {tab("PR|图|位置|父升|新升|比升|严|未定|排|比升0|内160",tbl)}

    父和新看自身耗时，比升看两者相除后的相对效果。严是同时界下的比升。未定和排分别计入对比值的证据不足、漂移或无效。末两列改用 0 和 160 为分母，分别计升和界内。

    对每次重放，单次先写 256 MiB，重复先执行一次同图。扣分为 0 会改变模型语义。借用掩码也只是控制实验。固定启动和地址仍不能从耗时确定具体指令的执行次数。
    ""","shift_counts shift_changes shift_checks shift_report.py",kind="dense")


def sweep(b):
    data=rows("shift_cases",site=454,phase="cold")
    data=[t for t in data if int(t["pr"]) in PR[:2]]
    assert len(data)==108 and all(yes(z,"valid") for z in data)
    c=Canvas("swin-penalty-curve","Swin-B 同一份注意力分数在不同扣分下的 Softmax 效果",356)
    c.text(4,17,"新旧耗时比",15,INK,700)
    for j,dt in enumerate(("FP16","FP32")):
        p=BLUE if not j else RUST
        c.point(150+j*91,12,p,5,"circle" if not j else "diamond")
        c.text(162+j*91,17,dt,15,p,700)
    c.end(769,17,"底部为平移后分数低于参考线的占比",15,GREY)
    table=[]
    for i,pr in enumerate(PR[:2]):
        left=50+388*i
        x=pos(55,129,left,left+320)
        q=[z for z in data if int(z["pr"])==pr]
        usable=[t for t in q if 55<=int(t["penalty"])<=129]
        a=min(.98,min(float(t["lo"]) for t in usable))
        f=max(1.2,max(float(t["hi"]) for t in usable))
        low,high=int(5*a)/5,(1+int(5*f))/5
        y=pos(low,high,211,52)
        z=pos(0,.5,322,240)
        c.text(left,41,f"Paddle #{pr}",16,INK,700)
        for start,end in ((52,211),(240,322)):
            for mag in (64,100):
                c.rect(x(mag)-4,start,8,end-start,PALE)
                c.line(x(mag),start,x(mag),end,GREY,.8,"3 3")
        for j in range(round(5*low),round(5*high)+1):
            if high-low>1.5 and j%2==1 and j!=5:
                continue
            c.line(left,y(j/5),left+320,y(j/5),RUST if j==6 else LINE,1.1,"4 3" if j==6 else "")
            c.end(left-6,y(j/5)+4.5,fmt(j/5,1),13.5,RUST if j==6 else GREY)
        for j in (0,25,50):
            c.line(left,z(j/100),left+320,z(j/100))
            c.end(left-6,z(j/100)+4.5,str(j)+"%",13.5,GREY)
        for mag in (56,64,72,80,88,100,112,120,128):
            c.mid(x(mag),342,mag,13,GREY)
        for dt,color,mark,off in (("f16",BLUE,"circle",-1.2),("f32",RUST,"diamond",1.2)):
            for t in usable:
                if t["dtype"]==dt:
                    xx=x(t["penalty"])+off
                    c.line(xx,y(t["lo"]),xx,y(t["hi"]),color,1.25)
                    c.point(xx,y(t["ratio"]),color,3.2,mark)
                    assert 0<=float(t["below"])<=.5
                    c.point(xx,z(t["below"]),color,3.2,mark)
            vals={int(t["penalty"]):t for t in q if t["dtype"]==dt}
            table.append((pr,TYPES[dt],*(fmt(vals[v]["ratio"]) for v in (0,32,64,88,100,160,256))))
    b.add("mechanism","swin-sweep","同一位置连续改扣分，时间从哪里开始变？",f"""
    Swin-B，输入 384 像素，位置 454。固定 9,216 行、每行 144 项，在掩码选定的 580,608 项上扣分。每轮一张图，每份实现和精度复用同一个计算图实例。横轴是扣分值。

    {figure(c.finish(),"单次图回放。上图为两轮复测点估计的均值及区间外界，虚线为 1.20。下图按行减去最大值后，计算低于 FP32 最小正规数自然对数的比例。两种精度的点左右微移。")}

    {tab("PR|精|0|32|64|88|100|160|256",table)}

    表为 27 档中的 7 档。扣分从 64 到 88 时两项改动的耗时比都上升，增到 160 时回落。下图占比仍高。输入中有多少分数低于参考线无法单独解释耗时。未采集硬件计数器。
    ""","shift_cases shift_checks shift_design.py shift_observe.py",kind="dense")


def interval(t):
    return f'{pct(t["ratio"],1)} [{pct(t["lo"],1,unit=False)}, {pct(t["hi"],1,unit=False)}]'


def network(b):
    table=[]
    for p in PR[:2]:
        for m,label in NET.items():
            q={key:one("shift_full_effects",pr=p,model=m,arm="new",penalty=key)
               for key in (100,64,"interaction")}
            a=q[100]
            table.append((p,label,fmt(float(a["old_us"])/1000),interval(a),CLASS[a["label"]],
                          pct(q[64]["ratio"],1),pct(q["interaction"]["ratio"],1),
                          CLASS[q["interaction"]["label"]]))
    b.add("models","swin-network","同一套预训练权重换掉所有 Softmax，会慢多少？",f"""
    八个模型，批量 1，FP16。历史父版和合并版都替换全部 Softmax，其他节点签名多重集相同。旧版时间为 ms。主结果是原始扣分 100 下的耗时变化，方括号单位为 %。同一个模型图原位改到 64，再按计时块取两个新旧比值之比。

    {tab("PR|模型|旧|100 与区间|判定|64|比变|判定",table)}

    原始扣分下 16 组有 14 组通过数值检查。3 组确认变慢，9 组落在界内，2 组未定。全换后，#31821 在两个模型上越界，开发门槛未过的 #30217 只在一个模型上越界。

    三轮每轮 9 张不同新图，所有模型共用图片。每图 21 个随机配对块。两轮复测在两份旧版下按图取第 2 和第 8 位。判定要通过数值和旧版漂移检查，再用 ±1% 实用界。区间未作跨模型校正。无效行仅供核对。
    ""","SHIFT_FULL.md shift_full_effects shift_full_runs shift_full_checks",kind="dense")


def validation(b):
    tbl=[]
    controls=[]
    for p in PR[:2]:
        q=rows("shift_full_checks",pr=p)
        assert len(q)==2160
        for a in ("old",*FULL):
            subset=[r for r in q if r["arm"]==a and r["penalty"]=="100"]
            assert len(subset)==216
            entries=[sum(yes(w,k) for w in subset) for k in
                     ("valid","exact","top","native_top","same","same_top")]
            tbl.append((p,"旧" if a=="old" else DISPLAY[a],*entries))
        for a in FULL:
            for v in (100,64):
                z=rows("shift_full_effects",pr=p,arm=a,penalty=v)
                outcome=[sum(t["label"]==k for t in z) for k in CLASS]
                controls.append((p,DISPLAY[a],v,*outcome))
    b.add("models","swin-output","能不能把耗时差解释为同样输出下的额外代价？",f"""
    每行 216 个模型与图像组合，扣分 100。有效要求局部数值通过，与历史父版相比整模输出有限、相对 L2 至多 0.005 且第一类别一致。精同和类同也相对父版，原类同参照未经替换的预训练模型。同值与同类是在同一范围和实现下比较 100 和 64。

    {tab("PR|范围|有效|精同|类同|原类同|同值|同类",tbl)}

    {tab("PR|范围|扣分|慢|快|界内|未定|漂移|无效",controls)}

    同范围跨扣分的 2,160 对输出完全相同。10 项未过相对误差界，局部检查和类别均通过。第二张表各行八个模型。精度影响仍需另测。
    ""","shift_full_checks shift_full_effects shift_full.py",kind="dense")


def predict(b):
    table=[]
    samples=[]
    for p in PR[:2]:
        for phase,ph in PH.items():
            for pen in (100,64):
                q=[one("shift_full_summary",pr=p,penalty=pen,phase=phase,arm="new",method=method)
                   for method in ("first","role","all")]
                assert len({(z["usable"],z["null"]) for z in q})==1
                table.append((p,ph,pen,q[0]["usable"],fmt(q[0]["null"],3),*(fmt(v["mae"],3) for v in q)))
        for a in FULL:
            z=[one("shift_full_predictions",pr=p,phase="cold",penalty=100,arm=a,model="g06n",method=method)
               for method in ("first","role","all")]
            samples.append((p,DISPLAY[a],z[0]["n"],fmt(z[0]["actual_pp"],2,signed=True),
                            *(fmt(v["predicted_pp"],2,signed=True) for v in z)))
    counts=[one("shift_full_summary",pr=30217,arm="new",method=m,phase="cold",penalty=100)["tests"]
            for m in ("first","role","all")]
    b.add("models","swin-predict","选位置时区分掩码，整模预估会更准吗？",f"""
    在每个模型要替换的位置中，每种形状测首处、再按是否移位各测首处，或逐处测。用初测图像的局部绝对增时乘各自次数，与另两轮整模增时比较。全换时八个模型共需 {"、".join(counts)} 个位置。表为平均绝对误差，单位是父版整模时间的百分点。

    {tab("PR|图|扣分|有效|预测零|形状|分掩码|全部",table)}

    下表回到 Swin-B 384 像素，扣分 100。单次图回放给出估计，实测与估计均为有符号的百分点。按配对绝对增时归一化，和配对耗时比的中位数可能略有差别。

    {tab("PR|范围|位置|实测|形状|分掩码|全部",samples)}

    原始扣分、单次回放时，#30217 按掩码分组后误差从 0.657 降到 0.156，#31821 从 0.358 降到 0.193。并非每处都受益。#31821 重复回放、扣分 64 时误差从 0.128 增到 0.156。这里各方法测试次数不同。
    ""","shift_full_predictions shift_full_summary shift_cases shift_full_report.py",kind="dense")

def accumulation(b):
    c=Canvas("swin-scope","两种窗口各自和一起替换对前向耗时的影响",367)
    x=pos(-.5,2.75,161,613)
    c.text(2,17,"整模增时",15,INK,700)
    c.text(x(1)+9,17,"+1% 界线",14,RUST,700)
    c.end(769,17,"估计值   [复测区间]   %",14,GREY)
    c.rect(x(1),30,613-x(1),310,RBG,.62)
    for j in range(-1,6):
        t=j/2
        c.line(x(t),30,x(t),340,RUST if j==2 else GREY if j==0 else LINE,
               1.4 if j==2 else 1,"4 3" if j==2 else "")
        c.mid(x(t),360,fmt(t,1),14,GREY)
    table=[]
    data=load(EXP/"shift_sites.csv")
    for i,(pr,m,key) in enumerate(((31821,"swin2t","Swin V2 Tiny 256"),(31821,"g06n","Swin-B 384"),
                                    (30217,"g06n","Swin-B 384"))):
        top=44+106*i
        source=[v for v in data if v["model"]==m]
        n=sum(v["role"]=="shift" for v in source)
        c.text(2,top,key,15,INK,700)
        c.text(2,top+20,"#"+str(pr),14,GREY)
        for j,(arm,k) in enumerate((("shift",n),("plain",len(source)-n),("new",len(source)))):
            y=top+24+24*j
            q={a:one("shift_full_effects",model=m,arm=arm,pr=pr,penalty=a)
               for a in (100,64,"interaction")}
            assert all(yes(z,"valid") and yes(z,"same") and z["label"]!="unstable" for z in q.values())
            z=q[100]
            mid,lo,hi=(100*(float(z[a])-1) for a in ("ratio","lo","hi"))
            assert -.5<=lo<=mid<=hi<=2.75
            color=RUST if z["label"]=="loss" else BLUE
            c.end(148,y+5,DISPLAY[arm]+" "+str(k),14,INK)
            c.line(x(lo),y,x(hi),y,color,2)
            for left in (lo,hi):
                c.line(x(left),y-4,x(left),y+4,color,1.5)
            c.point(x(mid),y,color,5,"diamond" if j==2 else "circle")
            c.end(769,y+5,f"{mid:.2f}  [{lo:.2f}, {hi:.2f}]",14,color,700 if j==2 else 400)
            if j==2:
                table.append((pr,NET[m],pct(z["ratio"],2),pct(q[64]["ratio"],2),
                              interval2(q["interaction"]),CLASS[q["interaction"]["label"]]))
    b.add("models","swin-scope","两组调用单独替换都在界内，全换却会越界",f"""
    原始掩码下，全换确认增时超过 1% 的三个组合见下图。V2 Tiny 使用宽 8 的窗口。#31821 在 5 处移位窗口单独替换时增时 0.55%，另 7 处单独替换时增时 0.75%。把 12 处一同换掉后，整模增时 1.35%。

    {figure(c.finish(),"FP16，批量为 1。每个点均为单独捕获并计时的整模前向。左侧数字为替换位置数。每个模型的三种替换范围共用父版。")}

    {tab("PR|模型|全换 100|全换 64|配对比变化与区间（%）|判定",table)}

    Swin-B 384 的移位组单独就超过 1%。#30217 改用扣分 64 后全换未定，不能断言回归消失。两个扣分的新旧比之比变化约 0.97%，区间仍跨过 1%。#31821 在两种扣分下都确认回归。
    ""","SHIFT_FULL.md shift_full_effects shift_full_requests shift_sites.csv",kind="dense")


def interval2(t):
    return f'{pct(t["ratio"],2)} [{pct(t["lo"],2,unit=False)}, {pct(t["hi"],2,unit=False)}]'

def budget(b):
    labels={"first":"最前","last":"最后","ends":"两端","shape":"组内随机","global":"模型内随机","role":"分掩码"}
    table=[]
    raw=rows("shift_budget_examples",budget="mixed")
    for t in raw:
        if t["method"]=="role":
            q=one("shift_budget_examples",pr=t["pr"],model=t["model"],phase=t["phase"],
                  budget="mixed",method="first")
            assert t["selected"]==q["selected"] and t["mean_pp"]==q["mean_pp"]
    for mode in ("single","mixed"):
        for key,name in labels.items():
            data={(p,phase):rows("shift_budget_totals",method=key,budget=mode,pr=p,phase=phase)
                  for p in PR[:2] for phase in PH}
            if not any(data.values()):
                continue
            assert all(len(s)==1 and s[0]["valid"]=="7" for s in data.values())
            cold=[data[p,"cold"][0] for p in PR[:2]]
            calls=cold[0]["tests"]
            vals=[fmt(s[0]["mae"],3) for s in data.values()]
            z=[sum(float(s[t]) for s in cold) for t in ("hits","false","work_us")]
            table.append((calls,name,*vals,fmt(z[0]),fmt(z[1]),fmt(z[2]/1000)))
    b.add("models","swin-budget","同样的次数能否靠位置复现掩码分组的结果？",f"""
    固定原始扣分，全换。32 次是每个模型的每种形状取 1 处。53 次在有两种窗口的形状上各多取 1 处。这个分配已知哪些形状有掩码。两种角色在组内各占一半且交替出现，最前两处和分掩码的选择及权重完全相同。

    {tab("每项|选择|30217 单|重复|31821 单|重复|中|误|ms",table)}

    误差取旧版整模时间的百分点，各 PR 有 7 个有效模型。按形状用所选增时均值乘组大小。两端在只测 1 处时取首处。模型内随机不区分形状，按总调用数放大。两种随机都穷举无放回抽样，先取绝对误差再平均。

    中、误只计单次回放的预测。汇总两个 PR，预测增时超过 1 个百分点时，对 3 组确认变慢、9 组界内分别计命中和误报。另 2 组未定，2 组无效。末列合计两项所选位置新旧各执行一次的中位耗时，未计建图、复测和取样开销。

    固定 53 次时，最前和分掩码在四列的误差都比两种随机低。但最后几处在三列更好。这里已见过整模结果，两个改动相邻，结论限于这批窗口结构。
    ""","SHIFT_BUDGET.md shift_budget_examples shift_budget_totals shift_budget.py",kind="dense")

SCORES={"native":"原始 100","m64":"扣分 64","m160":"扣分 160","off":"扣分 0","flat":"全零分数"}
ALGS={"rounddiv":"直接除","roundmul":"乘倒数","interaction":"比值之比"}
RESULT={"higher":"升","lower":"降","bounded":"内","unresolved":"未","unstable":"漂","invalid":"排"}


def numerator_checks(b):
    tbl=[]
    for p in PR[:2]:
        for s,title in SCORES.items():
            q=rows("soft_round_checks",pr=p,score=s)
            assert len(q)==3
            def summation(k):
                return sum(int(t[k]) for t in q)
            tbl.append((p,title,summation("valid"),f'{summation("tiny"):,}',f'{summation("probe"):,}',
                        summation("diff"),summation("stable"),summation("reciprocal_diff")))
    b.add("mechanism","swin-numerator","只改最终除法的分子，先检查改到了哪里",f"""
    **探索性干预。** 看到扣分曲线后，另取三张图和两个合并版。固定 Swin-B 384 第 454 处的分数，9,216 行，每行 144 列。输入输出为 FP16，内部用 FP32。两种实现共用指数与行和的源代码。只在最后一步，对小于 2⁻³⁵ 的分子换入设备端标量，分母照旧。

    {tab("PR|分数|有效|候选|标记|异|稳|倒数差",tbl)}

    有效和稳按三轮计。每轮用不计时的标量 1 标记受影响的位置。候选用 FP64 平移后的分数判定，标记为实测改动的输出位置，异为两者不一致的个数。位置数都跨三轮相加。

    两个对照分别直接除、乘舍入的倒数。计时含保留原值、写零、17 个二的负整数次幂。正的替代值至多 2⁻⁶⁴，分母至少为 1。稳要求各实现内 19 种标量的结果完全相同。直接除在保留原值时还需逐值复现历史合并版。倒数差单列乘倒数与合并版不相同的元素数。

    这里验证的是这些输入的半精度输出。换掉除法可能影响其他值，不能由此推断任意数据类型或模型都能接受这种改动。
    ""","SOFT_ROUND.md soft_round_checks soft_round.py soft_round_build.py",kind="dense")


def codepaths(b):
    labels={"original":"合并","rounddiv":"直接除","roundmul":"乘倒数"}
    stats=rows("soft_round_static")
    assert len(stats)==6
    summary=[(t["pr"],labels[t["arm"]],*(t[k] for k in
             ("instructions","ex2","rcp","calls","checks","skip"))) for t in stats]
    fs=rows("soft_round_branches")
    rows1=[]
    for p in PR[:2]:
        for a in ("original","rounddiv"):
            q=[t for t in fs if t["pr"]==str(p) and t["arm"]==a]
            assert len({t["dest"] for t in q})==1
            t=q[0]
            rows1.append((p,labels[a],t["check"],t["predicate"],t["branch"],t["call"],t["resume"],t["dest"]))
    b.add("mechanism","swin-static","机器码中确实有一条可以绕过调用的路径",f"""
    同一 A100 编译目标上，按实测函数名提取 6 份指令清单。逐一比对构建时记录的摘要。单位是二进制内出现的位置数。总行数含所有列出的指令，指数和倒数分别数 MUFU.EX2 与 MUFU.RCP。

    {tab("PR|程序|总行数|指数|倒数|CALL|FCHK|可绕过",summary)}

    查看 FCHK 写出的谓词。若后续的条件分支在谓词为假时跳过一条 CALL，且其间没有其他谓词写入或转移，记为一处可绕过。下表列出每个程序第一处匹配的十六进制偏移。

    {tab("PR|程序|检查|谓词|分支|调用|跳到|调用目标",rows1)}

    两个历史合并版各有 8 处。加入替换逻辑后，#31821 直接除版本有 16 处，不能按合并版的成本解读。乘倒数仍各有 1 条 CALL，但没有这一模式。不同程序的布局和调度也可能变化。

    静态清单只能核实路径存在。固定图下改变标量可以检验运行时间对分子的敏感性。没有采集硬件计数器，无法据此报告动态分支频次、线程分歧率或一条指令的耗时。
    ""","ROUND_LISTING.md soft_round_static soft_round_branches round_listing.py",kind="dense")

def norm_cell(p,score,ph,a,lev):
    return one("soft_round_effects",pr=p,score=score,phase=ph,arm=a,level=lev)


def norm_ratios(b):
    contrasts=[]
    times=[]
    for p in PR[:2]:
        for ph,mode in PH.items():
            for s,label in SCORES.items():
                q=[norm_cell(p,s,ph,a,140) for a in ALGS]
                assert all(yes(z,"valid") for z in q)
                contrasts.append((p,mode,label,*(fmt(z["ratio"],2)+RESULT[z["strict"]] for z in q)))
                if s=="native":
                    u,*_=q
                    times.append((p,mode,*(fmt(u[a+"_us"],1) for a in ("old","new")),
                            *(fmt(d[key+"_us"],1) for d in q[:2] for key in ("base","value"))))
    condensed=[]
    for p in PR[:2]:
        for title in SCORES.values():
            a,d=[v for v in contrasts if v[0]==p and v[2]==title]
            condensed.append((p,title,*a[3:],*d[3:]))
    b.add("mechanism","swin-division","分母不变，在两张固定的图中分别注入同一小数",f"""
    定义响应为把标量从 2⁻⁶⁴ 改为 2⁻¹⁴⁰ 的耗时比。比值之比以乘倒数的响应为分母。按同一计时块配对后取中位数，两轮独立复测的点估计取均值。字符取同时界，升为超过 1.10 倍，降为低于其倒数，内为严格在两界内，未为未定，漂为旧版漂移。

    {tab("PR|分数|单次除|乘|比|重复除|乘|比",condensed)}

    原始分数下，单次图回放时，#30217 和 #31821 的直接除分别变为 1.40 和 2.00 倍。两种乘倒数对照均在界内。重复回放时，乘倒数在更宽的同时界下未定，两个比值之比依然超过 1.10 倍。

    {tab("PR|图|父|合并|除 64|除 140|乘 64|乘 140",times)}

    第二张表单位为微秒，取原始分数。父与合并保留历史计算。除、乘两组列名的数字是指数的绝对值。地址、输入和分母在每张图内固定。每种标量都从设备读取，写入在计时之前。
    ""","soft_round_effects soft_round_runs soft_round_checks SOFT_ROUND.md",kind="dense")

def norm_curve(b):
    c=Canvas("swin-late-division","保持输入、指数和求和不动，只改变最终分子",327)
    lines=[(30217,"rounddiv",RUST,"circle"),(31821,"rounddiv",BLUE,"diamond"),
           (31821,"roundmul",TEAL,"circle")]
    c.text(4,16,"对 2⁻⁶⁴ 耗时比",15,INK,700)
    x=pos(99,150,54,758)
    y=pos(.8,2.25,273,44)
    c.rect(x(127),44,x(150)-x(127),229,PALE)
    c.line(x(126),44,x(126),273,GREY,1,"4 2")
    c.mid(x(138),135,"分子为 FP32 次正规数",14,INK,700)
    for ratio in (.8,1,1.2,1.4,1.6,1.8,2):
        c.end(41,y(ratio)+4,fmt(ratio,1),14,GREY)
        c.line(51,y(ratio),762,y(ratio),LINE if ratio!=1 else GREY)
    for e in (100,108,112,116,120,126,132,136,140,144,149):
        c.line(x(e),273,x(e),278,INK)
        c.mid(x(e),294,str(e),14,GREY)
    c.mid(403,320,"横轴 d，替代分子取 2 的负 d 次幂",15,INK,700)
    for i,(p,arm,color,shape) in enumerate(lines):
        c.point(232+181*i,11,color,5,shape)
        c.text(244+181*i,16,f"#{p} "+ALGS[arm],15,color,700)
        q=rows("soft_round_effects",pr=p,arm=arm,score="native",phase="cold")
        q=sorted([v for v in q if v["level"].isdigit() and int(v["level"])>=100],key=lambda u:int(u["level"]))
        assert len(q)==16 and all(yes(v,"valid") for v in q)
        prev=None
        for v in q:
            a=x(v["level"])
            m=y(v["ratio"])
            if prev:
                c.line(*prev,a,m,color,1.5)
            c.line(a,y(v["lower"]),a,y(v["upper"]),color,1.4)
            c.point(a,m,color,4,shape)
            prev=a,m
    table=[]
    for p in PR[:2]:
        for score in ("native","flat"):
            q=[norm_cell(p,score,"cold","rounddiv",level) for level in ("keep","zero",100,112,126,127,140,149)]
            table.append((p,SCORES[score],*(fmt(v["ratio"]) for v in q)))
    b.add("mechanism","swin-exp","耗时在分子变成次正规数之前就已经上升",f"""
    原始分数上，替代分子从 2⁻⁶⁴ 缩到 2⁻¹¹² 后，直接除的时间已分别增至 1.20 和 1.40 倍。把变化简单归因于分子越过 FP32 最小正规数，解释不了这么早出现的差异。

    {figure(c.finish(),"单次图回放，取三轮中的两轮复测。竖线为同时区间的外界。#30217 乘倒数的中位比也在 1.00 附近，为避免重叠省略。连线只连接实测点。")}

    {tab("PR|分数|保留|零|100|112|126|127|140|149",table)}

    表中只列直接除。未改写分子时，原始分数下两项仍比换成 2⁻⁶⁴ 慢。#31821 在全零分数上也响应，尽管没有命中有效列。这个反例促成了下一组分列干预。
    ""","soft_round_runs soft_round_effects soft_round_design.py SOFT_ROUND.md",kind="dense")

def pad_value(pr,score,name,phase="cold",arm="paddiv"):
    return one("soft_pad_effects",pr=pr,score=score,term=name,phase=phase,arm=arm)


def pad_probe(b):
    c=Canvas("swin-hidden-columns","Softmax 真实宽度与第二次向量循环的写回范围",270)
    c.text(3,18,"Paddle #31821   ·   一行 144 列",16,INK,700)
    c.end(765,18,"每个小格对应一个线程的 4 个元素",15,GREY)
    for j in range(2):
        y=64+j*50
        c.text(4,y+12,"第一轮" if not j else "第二轮",15,INK,700)
        c.text(4,y+31,"写 128 列" if not j else "写 16 列",14,GREY)
        for i in range(32):
            start=j*128+i*4
            c.rect(124+i*20,y,18,30,TEAL if start<144 else RUST,.90 if start<144 else .76)
            if j==0 and (i%4==0 or i==31):
                c.mid(133+i*20,53,str(i),14,GREY)
    c.text(5,53,"线程号",14,GREY)
    c.line(203,107,203,163,INK,1.7)
    c.end(194,178,"有效列至 143",14,TEAL,700)
    c.text(214,178,"144 至 255，共 112 列不写回",14,RUST,700)
    for i,(name,t) in enumerate((("#30217","先判列号，再对有效列做除法"),
                                  ("#31821","先构造 4 个商，再判断这一组是否写回"))):
        c.text(4,213+32*i,name,16,INK,700)
        c.text(124,213+32*i,t,16,INK)
    out=[]
    for s,name in SCORES.items():
        rows1=rows("soft_pad_checks",score=s)
        assert len(rows1)==6 and all(yes(v,"valid") and yes(v,"stable") and yes(v,"exact") for v in rows1)
        a,={t["probe"] for t in rows1}
        d,={t["outside"] for t in rows1}
        out.append((name,6,f"{int(a):,}",f"{int(d):,}",sum(int(t["diff"]) for t in rows1),
                    sum(int(t["reciprocal_diff"]) for t in rows1)))
    b.add("mechanism","swin-columns","没有写回的 112 列，也会改变耗时吗？",f"""
    上一轮全零分数的反应促使我们改用两个独立参数。在原来的最后一步按列号 144 分开，左侧管有效列，右侧管补齐列。其他条件保持不动。图中顺序来自历史源码，不能仅凭它断言设备实际执行了哪些指令。

    {figure(c.finish(),"#31821 的这个向量实例每轮覆盖 128 列。真实输入共 9,216 行，补齐列在指数运算前对应负无穷。")}

    {tab("分数|通过|左侧标记|右侧标记|左侧偏差|倒数差",out)}

    每种分数跨两个 PR 和三张另取的新图。先在 144 列验证右侧标记不改变任何输出，再把同一行显式补成 256 列，用同一内核使标记可见。左右列为每次标出的元素数。偏差与倒数差为六次合计。只对 144 列计时。

    16 种参数组合在各自算术实现内都输出相同。补齐检查核实了位置映射，未读取短行内的临时寄存器。
    ""","SOFT_PAD.md soft_pad_checks soft_pad_build.py soft_pad.py",kind="dense")


def pad_effect(b):
    table=[]
    for p in PR[:2]:
        for s,name in SCORES.items():
            def pick(term):
                z=pad_value(p,s,term)
                return f'{fmt(z["ratio"])} [{fmt(z["lower"])}, {fmt(z["upper"])}]'
            a,d=[pad_value(p,s,k) for k in ("joint","coupling")]
            table.append((p,name,pick("left"),pick("right"),fmt(a["ratio"]),fmt(d["ratio"])))
    rep=[]
    for p,s in ((30217,"native"),(30217,"flat"),(31821,"native"),(31821,"flat")):
        def terms(a,k):
            q=pad_value(p,s,k,"repeat",a)
            return fmt(q["ratio"])+RESULT[q["strict"]]
        rep.append((p,SCORES[s],*(terms(a,k) for a in ("paddiv","padmul") for k in ("left","right","joint"))))
    b.add("mechanism","swin-unwritten","全零输入下，额外时间出现在不写回的一侧",f"""
    两侧均以 2⁻⁶⁴ 为起点。只把满足条件的左侧、右侧或两侧分子改成 2⁻¹⁴⁰。下表为直接除、单次回放的配对耗时比和同时区间。交互为两侧都改的效应除以两个单独效应之积，按块计算。

    {tab("PR|分数|只改有效|只改补齐|都改|交互",table)}

    全零输入上两项的有效列都没有命中。#31821 只动右侧后耗时仍增至 1.52 倍，而 #30217 在界内。原始分数下，#31821 两侧都有影响，但合起来的 2.00 倍小于两个比值的乘积。

    {tab("PR|分数|除左|除右|都改|乘左|乘右|都改",rep)}

    第二张表取重复回放，尾字为同时判定。升为超过 1.10 倍，内为严格在该界及其倒数之间，未为未定。乘倒数对照在单次回放的 80 个对比都在界内。每侧、每种组合使用同一张图和地址。同时界覆盖 2,000 个尾部事件。
    ""","soft_pad_effects soft_pad_runs soft_pad_report.py SOFT_PAD.md",kind="dense")


def pad_natural(b):
    direct=[]
    branches=[]
    for ph,title in PH.items():
        for s,label in SCORES.items():
            v=[pad_value(31821,s,k,ph) for k in ("replace_l","replace_r","replace_both","zero")]
            direct.append((title,label,*(fmt(t["ratio"])+RESULT[t["strict"]] for t in v)))
            q=pad_value(31821,s,"split",ph,"padguard")
            branches.append((title,label,fmt(q["base_us"],1),fmt(q["value_us"],1),fmt(q["ratio"],3),
                             f'[{fmt(q["lower"])}, {fmt(q["upper"])}]',RESULT[q["strict"]]))
    b.add("mechanism","swin-guard","直接把边界检查提前，能复现人工干预的效果吗？",f"""
    只看 #31821。前三个比值以保留自然分子的直接除实现为分母，换成 2⁻⁶⁴ 的位置各不相同。最右列固定有效侧为 2⁻⁶⁴，对比补齐分子为 0 和 2⁻⁶⁴。字符为同时判定。降为低于 1/1.10。

    {tab("图|分数|换有效|换补齐|都换|零 / 小数",direct)}

    {tab("图|分数|合并|提前|耗时比|同时区间|判定",branches)}

    第二张表换回历史程序，只把向量写回条件提前到除法之前。单位为 μs。单次回放全零分数下，提前检查耗时为合并版的 0.875 倍。原始分数下比值为 0.962，区间在界内。人工改变分子与真实源码修改的效果不能互相替代。
    ""","soft_pad_effects soft_pad_checks soft_pad_build.py",kind="dense")

PATCH={"padguard":"提前检查","scopeinv":"乘倒数","scopeboth":"两项都改"}
COMPARISON={"old":{"new":"合并",**PATCH},"new":PATCH}
ORIGIN={"old":"父版","new":"合并"}


def intervention(b):
    tbl=[]
    for baseline,alts in COMPARISON.items():
        for a,tag in alts.items():
            q=rows("soft_scope_models",base=baseline,arm=a)
            z=rows("soft_scope_sites",base=baseline,arm=a,phase="cold")
            assert len(q)==8 and len(z)==144
            cols=[sum(int(t[key+"_n"]) for t in q) for key in ("local","exact","top","valid")]
            tbl.append((ORIGIN[baseline],tag,sum(yes(t,"exact") for t in z),*cols,sum(yes(t,"valid") for t in q)))
    coverage=[]
    points=load(EXP/"shift_sites.csv")
    for n,padded in ((49,None),(64,64),(144,112),(196,60),(256,0)):
        group=[t for t in points if int(t["n"])==n]
        coverage.append((n,"标量" if padded is None else "每组 4 个","—" if padded is None else padded,len(group),
                         sum(t["role"]=="shift" for t in group),"、".join(NET[m] for m in NET if any(z["model"]==m for z in group))))
    b.add("models","swin-real-edit","从单点干预回到整模，三种改法都能保持输出吗？",f"""
    Paddle #31821 保留历史合并版，另编译三种对照。提前检查只把向量路径的边界判断移到计算商之前。乘倒数仅改最终归一化。两项都改同时应用这两处编辑。没有探针参数或分子替换。采用原始掩码、FP16、批量 1 和新图像。

    {tab("行宽|路径|向量补列|位置|移位|模型",coverage)}

    {tab("参照|对照|局同|逐处过|整同|类同|通过|模型",tbl)}

    局同要求位置在三个进程里都与参照逐值一致，共 144 处。另用 27 张图片在 8 个模型上做整模比较，共 216 个输出。逐处过检查每次调用的数值与分布，整同和类同分别查完整输出与首选类别。

    通过还要求相对 L2 不高于 0.005。对边界检查另外要求同一种算术下逐值相同。模型列要求当前比较的 27 张图全通过。各改法单列，不能算成新增 PR。
    ""","SOFT_SCOPE.md soft_scope_models soft_scope_sites soft_scope_build.py",kind="dense")


def edit_sites(b):
    order=rows("soft_scope_counts",phase="cold",base="new",role="all")
    assert len(order)==18
    table=[]
    for arm,name in PATCH.items():
        for n in (49,64,144,196,256,0):
            a,d=[one("soft_scope_counts",phase=ph,base="new",role="all",n=n,arm=arm) for ph in PH]
            table.append((name,n or "合计",a["planned"],fmt(a["median"]),a["strict_gain"],a["strict_loss"],
                          a["strict_bounded"],fmt(d["median"]),d["strict_gain"],d["strict_loss"]))
    b.add("mechanism","swin-edit-sites","改动作用在什么宽度的真实调用上？",f"""
    用每个模型真实输入下的 144 个位置，将三组修改直接与 #31821 合并版比较。中位比按可比较位置取中位数。快、慢、内用两个复测进程和两份合并版的同时区间。重复回放列出快和慢。

    {tab("改法|行宽|数|中位比|快|慢|内|重比|快|慢",table)}

    快要求区间低于 1/1.10，慢高于 1.20，内严格在 1/1.10 和 1.10 之间。每轮 31 块，同时界用第 4、28 位。其余位置包括未定、漂移和数值不合格。没有更换输入、权重或归一化前的计算。
    ""","soft_scope_counts soft_scope_sites soft_scope_runs SOFT_SCOPE.md",kind="dense")


def edit_full(b):
    q=rows("soft_scope_models")
    table=[]
    totals=[]
    for m,desc in NET.items():
        values=[one("soft_scope_models",model=m,base=ref,arm=a) for ref in COMPARISON for a in COMPARISON[ref]]
        table.append((desc,*(pct(t["ratio"],2,unit=False)+CLASS[t["label"]] for t in values)))
    for b0,alts in COMPARISON.items():
        for a,desc in alts.items():
            cases=[v for v in q if v["arm"]==a and v["base"]==b0]
            assert len(cases)==8
            totals.append((ORIGIN[b0],desc,*(sum(t["label"]==s for t in cases) for s in CLASS)))
    b.add("models","swin-edit-model","改后比合并版快，是否也比最初的父版快？",f"""
    全部替换。前四列以父版为参照，后三列以合并版为参照，单位为 %。检查指提前检查，倒数指乘倒数。界内是整个复测区间均在 ±1% 内。无效行只保留点估计，不作性能推论。

    {tab("模型|合并|检查|倒数|两项|检查|倒数|两项",table)}

    {tab("参照|方案|慢|快|界内|未定|漂移|无效",totals)}

    按图像取 21 个随机块的中位数，在每轮的九张图中取第 2 和第 8 位，再合并两轮复测和两份参照的外界。判定还要求参照重复的中位比在 0.99 与 1.01 之间。没有跨模型同时校正。
    ""","soft_scope_models soft_scope_requests soft_scope_report.py",kind="dense")

def repair(b):
    c=Canvas("swin-compare","相对历史父版和合并版的整模增时及复测区间",295)
    x=pos(-5.5,3,139,566)
    c.rect(x(-1),28,x(1)-x(-1),236,PALE)
    c.text(0,17,"Swin-B 384",16,INK,700)
    c.mid(x(0),17,"±1% 范围",14,GREY)
    c.end(769,17,"增时   [复测区间]   %",14,GREY)
    for j in range(-5,4):
        c.line(x(j),28,x(j),264,GREY if j in (-1,0,1) else LINE,1.4 if j==0 else 1,
               "3 3" if abs(j)==1 else "")
        c.mid(x(j),286,fmt(j,0),14,GREY)
    table=[]
    for i,(base,group) in enumerate(COMPARISON.items()):
        for j,(arm,desc) in enumerate(group.items()):
            y=43+143*i+32*j
            z=one("soft_scope_models",model="g06n",base=base,arm=arm)
            assert yes(z,"valid") and yes(z,"stable")
            mid,lo,hi=(100*(float(z[k])-1) for k in ("ratio","lo","hi"))
            assert -5.5<=lo<=mid<=hi<=3
            color={"loss":RUST,"unresolved":GREY,"gain":TEAL,"bounded":BLUE}[z["label"]]
            if not j:
                c.text(1,y+5,ORIGIN[base],15,INK,700)
            c.end(123,y+5,desc,15,INK)
            c.line(x(lo),y,x(hi),y,color,2)
            for u in (lo,hi):
                c.line(x(u),y-5,x(u),y+5,color,1.5)
            c.point(x(mid),y,color,5,"diamond" if i else "circle")
            c.end(769,y+5,f"{mid:+.2f}  [{lo:+.2f}, {hi:+.2f}]",15,color,700)
            err=[]
            for ph in PH:
                q=[t for t in rows("soft_scope_predictions",phase=ph,base=base,arm=arm) if yes(t,"valid")]
                actual=[float(t["actual_pp"]) for t in q]
                err.append(fmt(mean(abs(float(t["error_pp"])) for t in q),3))
                if ph=="cold":
                    ref=actual
                else:
                    assert ref==actual
            table.append((ORIGIN[base],desc,len(actual),fmt(mean(map(abs,actual)),3),*err))
    b.add("models","swin-compare","在 384 像素输入上，哪种改法能消除原来的回归？",f"""
    全部 24 处替换。合并版比父版慢 2.28%。只提前检查，输出与合并版逐值相同，但相对父版的区间仍跨过 +1%。乘倒数后比父版快 2.52%，通过了此模型的容差检查，输出已有变化。

    {figure(c.finish(),"上四行与历史父版比较。下三行与合并版比较。灰色点的区间跨过判定线。每一行均在同一组请求上直接配对。")}

    {tab("参照|改法|有效模型|预测零|单次相加|重复相加",table)}

    表中按每一组有效模型计算平均绝对误差，单位为参照整模时间的百分点。将初测中各处独立增时相加，预测另外两轮的整模增时。第二种回放多数行误差更小。两列均用满位置，未节省测试数。
    ""","soft_scope_predictions soft_scope_models soft_scope_sites SOFT_SCOPE.md",kind="dense")
