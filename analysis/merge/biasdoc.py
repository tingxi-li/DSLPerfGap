"""Relative-position bias lookups, from actual call sites to timed logits."""
from collections import Counter
from book import TABLES,fmt,one,rows,tab,yes

LOCAL="bias_local_"
FULL="bias_full_"
ORDER={"first":"按调用顺序","frequent":"高频优先","minimum":"最小输出","maximum":"最大输出",
       "extremes":"小大交替","narrow":"最短行优先","uniform":"均匀抽样"}
ARCH={"g02n":"GCViT B","g02p":"GCViT XXT","g04n":"MaxxViTv2 B","g04p":"MaxViT Pico",
      "g06n":"Swin B","g06p":"Swin S3 T","g07n":"SwinV2 B","g07p":"SwinV2 T",
      "g09n":"TinyViT 21M","g09p":"TinyViT 5M","g10n":"ViT RelPos M","g10p":"ViT SRelPos S",
      "swin":"Swin","swins":"Swin S","swin2t":"SwinV2 T","swint":"Swin T"}


def counts(group,key):
    return sum(int(t[key]) for t in group)


def section(b):
    if not (TABLES/(LOCAL+"summary.csv")).is_file():
        return
    local(b)
    if (TABLES/(FULL+"summary.csv")).is_file():
        complete(b)
        if (TABLES/"bias_batch_pairs.csv").is_file():
            batch_plot(b)
            batch_estimates(b)
            targeted(b)


def local(b):
    actual=rows(LOCAL+"cases",phase="cold",arm="new",cache=0)
    assert len(actual)==488 and counts(actual,"harm")==counts(actual,"harm2")==299
    assert len({t["model"] for t in actual})==14
    table=[]
    for cache,label in ((0,"常驻"),(1,"首填")):
        for phase,meth in (("cold","单次"),("eight","连续八次")):
            for arm,code in (("new","合入"),("grid","网格干预")):
                group=rows(LOCAL+"summary",phase=phase,arm=arm,cache=cache)
                table.append((label,meth,code,*[counts(group,j) for j in
                                              ("n","harm","adjusted","harm2","gain","stable")]))
    b.add("models","bias-local","真实分类器会用到这些窄行吗？",f"""
    [Paddle #72225](https://github.com/PaddlePaddle/Paddle/pull/72225) 改变了按索引取行的方式。从 27 个有公开权重的分类器逐次记录算子，16 个存在符合条件的连续单轴索引。264 个位置都取相对位置偏置，实际索引是 INT64。在两个历史实现中启用相同的已有类型实例。

    {tab("场景|计时|替换|点数|回归|同时界|也超 2 µs|收益|稳定",table)}

    每点为一个调用位置和一种精度，覆盖 FP16 和 FP32。三进程各做 31 轮配对。确认回归要求后两个进程的两个旧版对照下界都超过 1.20，收益要求上界都低于 1 / 1.10。网格干预保留合入代码的主体，只改线程块分配。连续八次计每次均摊值。

    **两个 TinyViT 首次填好缓存便不再调用。** 单测中首填有 17 个回归点，稳定前向中没有这些调用。其余 14 个分类器同一位置的表和索引不随图片变化。同一模型中的点彼此相关。
    ""","BIAS.md vision_ops.csv bias_local_summary bias_local_cases GEOMETRY.md",kind="dense")

    position=[]
    for key,arch in ARCH.items():
        f,h=[one(LOCAL+"summary",phase="cold",arm="new",model=key,dtype=v) for v in ("fp16","fp32")]
        assert f["n"]==h["n"] and f["distinct"]==h["distinct"]
        position.append((key,arch,f["n"],f["distinct"],f["harm"],h["harm"],fmt(f["delta"],1,signed=True),fmt(h["delta"],1,signed=True)))
    assert sum(int(z[2]) for z in position)==264
    b.add("models","bias-sites","同一种表查找，在网络里重复多少次？",f"""
    {tab("编号|模型|位置|形状|慢 16|慢 32|Δ16 µs|Δ32 µs",position)}

    每列“慢”给出对应精度下单次测量确认回归的位置数。Δ 将各位置的单测耗时差相加，正值表示合入版更慢。这个加法忽略了图内顺序和邻接算子。g09 两行只在缓存首填时成立。
    ""","bias_local_summary bias_local_cases family_frame.csv",kind="dense")

    policy=[]
    for k,label in ORDER.items():
        u,v=(one(LOCAL+"policy",policy=k,subset="live",budget=n) for n in (1,2))
        assert all(int(t["harm"])==24 and int(t["n"])==28 and float(t["false"])==0 for t in (u,v))
        assert all(float(t["joint"])==float(t["alarm"]) for t in (u,v))
        policy.append((label,fmt(u["represented"],0),fmt(u["joint"],1),fmt(u["missed"],1),
                       fmt(v["represented"],0),fmt(v["joint"],1),fmt(v["missed"],1)))
    narrow=[t for t in actual if int(t["inner"])<=8]
    wide=[t for t in actual if int(t["inner"])>8]
    b.add("testing","bias-budget","测试一个真实形状，选最常见还是最小？",f"""
    排除仅首填的位置。14 个模型和两种精度构成 28 组，其中 24 组有单测回归。每个形状只测第一次调用。用首轮进程的比值超过 1.20 报警，后两个进程在同一点确认。随机项是无放回抽样的精确期望。

    {tab("选法|覆盖 1|检出 1|漏 1|覆盖 2|检出 2|漏 2",policy)}

    覆盖列统计所选形状在 488 个位置与精度组合中出现的总次数。每组最多选 1 或 2 个形状，共计 28 或 52 次测试。每种选法在其余 4 组都没有误报。

    **覆盖的调用多，找到的风险却可以更少。** 只测一个最大频次形状覆盖 312 次调用，找到 12 组。选输出元素最少的形状覆盖 80 次，找到 24 组。行宽至多 8 时有 {counts(narrow,"harm")} / {len(narrow)} 个点回归，更宽时仍有 {counts(wide,"harm")} / {len(wide)}。这份比较只涉及同一项改动，下游整模是否报警需另测。
    ""","BIAS.md bias_local_policy bias_local_budget bias_local_cases",kind="dense")


LABELS={"new":"全换","first":"仅第一处","rest":"其余位置","grid":"全换并改网格",
        "narrow":"窄行回退","screen":"报警回退","frequent":"高频报警回退",
        "positive":"有收益才换","native":"模型原生"}
STATE={"loss":"慢","gain":"快","unresolved":"?","bounded":"界内","unstable":"漂移"}


def outcomes(arms,base="old",margin=1,subset="live"):
    result=[]
    for a in arms:
        x=one(FULL+"outcomes",arm=a,base=base,margin=margin,subset=subset)
        assert int(x["n"])=={"live":56,"cache":8}.get(subset,28)
        result.append((LABELS[a],*[x[k] for k in ("loss","gain","bounded","unresolved","unstable")],
                       *[fmt(x[k],2,signed=True) if x[k] else "—" for k in ("low","median","high")]))
    return result


def complete(b):
    from statistics import median,mean
    checks=rows(FULL+"checks")
    assert len(checks)==16*2*2*3*9*2 and all(v["exact"]=="7" for v in checks)
    keys=("new","first","rest","grid","native")
    heads="方案|慢|快|界内|待定|漂移|最低|中位|最高"
    new=rows(FULL+"summary",arm="new",base="old",cache=0)
    assert len(new)==56
    live=outcomes(keys)
    sensitivity=[]
    for m in (1,2,5):
        x,=outcomes(["new"],margin=m)
        y,=outcomes(["new"],margin=m,subset="cache")
        sensitivity.append((f"±{m}%",*x[1:6],y[1],y[3],y[5]))
    b.add("models","bias-complete","把 244 个位置换掉，分类器前向会变慢吗？",f"""
    在 14 个会持续查表的分类器上，比较 1 张和 16 张图片、FP16 和 FP32，共 56 个设置。用真实权重执行完整 CUDA 图，从设备上的图片到所有分类得分。分母是每个位置都换成历史父版。模型原生实现另列供参考。

    {tab(heads,live)}

    最后三列为稳定设置的整图耗时变化百分比。每进程 9 组图像，各跑 21 个配对块。后两个进程分别取第 2 和第 8 个有序值，用两个父版对照。只有四个区间都越过同一侧 1% 门槛，才判断方向。全在界内才算界内。任一重复父版中位数漂移达 1% 即单列。

    {tab("全换|慢|快|界内|待定|漂移|首填慢|首填界内|首填漂移",sensitivity)}

    后三列是两个 TinyViT 的 8 个首次填充设置，建图前清空缓存。缓存已满的稳态前向没有目标调用。每个设置在两组各七个图上验证。{len(checks):,} 个批次与图组的组合，计时前后的所有得分都与直接计算逐位一致。图像组跨模型复用，不另算独立样本。
    ""","BIAS.md BIAS_PANELS.md bias_full_checks bias_full_graphs bias_full_summary bias_full_outcomes",kind="dense")
    position=[]
    for key,arch in ARCH.items():
        cells=[]
        for d in ("fp16","fp32"):
            for batch in (1,16):
                x=one(FULL+"summary",arm="new",base="old",model=key,dtype=d,batch=batch)
                if yes(x,"stable"):
                    cells.append(fmt(x["pct"],2,signed=True)+{"loss":" ↑","gain":" ↓","bounded":" ·","unresolved":" ?"}[x["label1"]])
                else:
                    cells.append("漂移")
        position.append((key,arch,*cells))
    b.add("models","bias-map","同一项 Gather 改动在每个模型上的结果",f"""
    {tab("编号|分类器|FP16 ×1|FP16 ×16|FP32 ×1|FP32 ×16",position)}

    数字是全部替换后整图耗时变化的百分比，取两次确认进程各自中位数的平均。↑、↓ 分别表示确认慢、快。· 表示四个区间都在 ±1% 内，? 保留其余稳定点。g09 的两行仅测首次填充，缓存已满后没有查表调用。
    ""","bias_full_summary bias_full_runs bias_full_requests",kind="dense")
    treatments=["grid","narrow","screen","frequent","positive"]
    b.add("models","bias-choice","单测决定哪些位置回退，能否挽回整图损失？",f"""
    前一组实验已确定每个位置的分派。窄行回退只对宽度不超过 8 的行用父版。报警回退以首次单测慢逾 20% 为准，高频版只测两个最常见形状。最后一行只在首次单测至少 1.10 倍加速时换成合入版。网格干预在合入版上改变线程块分配。

    **和全部用父版比较，覆盖 56 个稳态设置**

    {tab(heads,outcomes(treatments))}

    **和全部用合入版比较，同一批设置**

    {tab(heads,outcomes(treatments,"new"))}

    后三列单位为百分比，负数表示更快。第二张表的分母只有合入版，仍要求两个确认进程，使用同一组图里的重复父版作为漂移检查。比较策略时应留意有几项保持在父版的 ±1% 内。这个结果只适用于一项 PR。
    ""","BIAS.md BIAS_PANELS.md bias_full_graphs bias_full_outcomes bias_full_summary",kind="dense")
    alerts=[]
    for k,label in ORDER.items():
        for budget in (1,2):
            t=one(FULL+"budgets",subset="live",policy=k,budget=budget)
            assert int(t["n"])==56
            assert abs(float(t["hit"])+float(t["unnecessary"])+float(t["ambiguous"])-float(t["alarm"]))<1e-6
            alerts.append((label,budget,*[fmt(t[s],1) for s in ("alarm","hit","miss","unnecessary","ambiguous")]))
    b.add("testing","bias-alerts","局部报警能筛出多少整模回归？",f"""
    56 个稳态设置中，{live[0][1]} 个确认全换后整模慢逾 1%。每个模型及精度只做一次单测决策，分别对照两个批量的结果。行中预算为最多测几个形状。随机项是无放回抽样的精确期望。

    {tab("选法|预算|报警|报中|漏掉|可免|待核",alerts)}

    可免表示报警但整模确认快或已在 ±1% 内。待核表示报警而整模方向未决或对照漂移。这些计数衡量一次单测决策能否迁移到整模，预算不含整模测量成本。
    ""","bias_local_policy bias_full_transfer bias_full_budgets",kind="dense")
    forecasts=[]
    for cache in (0,1):
        for phase,m in (("cold","单次"),("eight","连续八次")):
            for rule,name in (("first","首处外推"),("sites","逐处累加")):
                q=rows(FULL+"forecasts",cache=cache,phase=phase,rule=rule,stable=1)
                def value(k,fn=median):
                    return fmt(fn(float(t[k]) for t in q),2,signed=k!="absolute") if q else "—"
                forecasts.append(("首填" if cache else "常驻",m,name,len(q),value("prediction"),
                                  value("pct"),value("error"),value("absolute"),value("absolute",mean)))
    b.add("models","bias-forecast","把孤立计时相加，能预测整图增幅吗？",f"""
    用首个进程测得的孤立时间差乘调用次数，或者在每个位置测量再累加。以对应整图父版用时归一化，和随后确认进程中的实测增幅作比较。这里用到了整图基准时间，不能直接作为无整模测试的预测器。

    {tab("调用|测法|合成|稳定|预测|实测|误差|绝对|平均绝对",forecasts)}

    预测和实测为各自的中位百分比。误差为每个设置预测减实测的中位数，绝对列为逐项取绝对值后的中位数，最后一列为绝对误差均值。三列单位均为百分点。

    首填行的预测和实测都只针对缓存首次填充。两个 TinyViT 的后续前向中没有这次查表，不能把首填估计重复计入稳态每次前向。
    ""","bias_local_cases bias_full_forecasts bias_full_summary bias_full_graphs")

def batch_plot(b):
    from figures import Canvas,BLUE,GREY,INK,LINE,PALE,RUST,pos
    from book import figure
    rows1=rows("bias_batch_pairs",panel="scope")
    rows2=rows("bias_batch_pairs",panel="choice")
    def conflicts(items):
        return {(z["model"],z["dtype"]) for z in items if int(z["minimum1"])}
    assert len(rows1)==len(rows2)==28 and len(conflicts(rows1))==10 and conflicts(rows1)==conflicts(rows2)
    data=[t for t in rows1 if t["b1_label1"]=="loss"]
    assert len(data)==11 and all(t["pp_direction"]=="higher" for t in data)
    assert Counter(t["b16_label1"] for t in data)=={"bounded":10,"unresolved":1}
    assert Counter(t["us_direction"] for t in data)=={"higher":1,"lower":1,"unresolved":9}
    c=Canvas("gather-batches","固定查表参数，批量为 1 和 16 的分类器前向增时",416)
    x=pos(0,3.5,195,578)
    c.text(0,15,"前向增时（%）",15,INK,700)
    c.point(197,10,BLUE,5)
    c.text(209,15,"批量 16",14,BLUE,700)
    c.point(290,10,RUST,6,"diamond")
    c.text(301,15,"批量 1",14,RUST,700)
    c.end(768,15,"增加的微秒   1  /  16",15,INK,700)
    c.rect(x(0),27,x(1)-x(0),349,PALE)
    for j in range(8):
        v=j*.5
        c.line(x(v),27,x(v),376,GREY if v==1 else LINE,1.3 if v==1 else 1,"4 3" if v==1 else "")
        c.mid(x(v),397,fmt(v,1),14,GREY)
    for i,t in enumerate(sorted(data,key=lambda v:-float(v["b1_pct"]))):
        y=42+i*32
        c.text(0,y+5,ARCH[t["model"]],14,INK,600)
        c.end(180,y+5,t["dtype"].upper(),13,GREY)
        c.line(x(float(t["b1_pct"])),y,x(float(t["b16_pct"])),y,LINE,2.5)
        for j,col in (("b16_",BLUE),("b1_",RUST)):
            lo,mid,hi=[float(t[j+k]) for k in ("lo","pct","hi")]
            assert 0<lo<=mid<=hi<=3.5
            c.line(x(lo),y,x(hi),y,col,2)
            for u in (lo,hi):
                c.line(x(u),y-5,x(u),y+5,col,1.6)
            c.point(x(mid),y,col,5,"circle" if j=="b16_" else "diamond")
        for j,col,left in (("b1_",RUST,677),("b16_",BLUE,765)):
            c.end(left,y+5,fmt(t[j+"delta"],1),15,col,700)
    b.add("models","gather-batches","查表输入完全相同，整模判定却随批量改变",f"""
    Paddle #72225，在 14 个分类器、两种精度和两个批量上全换。列表为批量 1 确认慢逾 1% 的全部 11 组。批量 16 含相同首图。查表的输入、输出及调用次数都未变，10 组回到界内，MaxViT Pico 半精度未定。

    {figure(c.finish(),"横轴为相对父版的百分比，误差线为两轮复测与两份父版的区间外界。右侧为每次整模前向的微秒增量。")}

    **直接比较同组图像。** 在 11 组里，批量 1 的相对增幅都确认更高。但比较绝对增时，9 组的差值区间跨过零，另两组一高一低。Swin S 半精度分别增时 82.9 和 87.0 微秒，整模比例从 3.08% 降到 0.91%。

    **局部测试的限制。** 对 10 对判定冲突的设置，任何只用不变信息且给出同一判断的规则，每对至少错一个。独立捕获另一组图得到相同 10 对，仍用相同图像。两组不能相加。门槛改为 2% 和 5% 后，冲突降至 4 对和 0 对。
    ""","BIAS_BATCH.md bias_batch_pairs bias_batch_contrasts bias_full_requests",kind="dense")


def batch_estimates(b):
    labels={"first":"首处","shape":"分形状","all":"逐处","zero":"预测零","observed":"整图初测"}
    title={"fixed":"只用 1","batch":"按批量","none":"—","paired":"配对"}
    q=[]
    order=[("none","zero","none")]
    order.extend((ph,m,a) for ph in ("cold","eight") for m in ("first","shape","all") for a in ("fixed","batch"))
    order.append(("none","observed","paired"))
    for ph,m,a in order:
        t=one("bias_batch_policy",panel="scope",phase=ph,method=m,denom=a,margin=1)
        assert t["determinate"]=="51" and t["harm"]=="11"
        q.append(({"cold":"单次","eight":"八次","none":"—"}[ph],labels[m],title[a],t["tests"],
                   t["hit"],t["miss"],t["false"],t["unresolved"],fmt(t["mae"],3)))
    b.add("testing","gather-predict","只测旧版整模耗时，能改善局部预估吗？",f"""
    初测中把各处查表的微秒增量相加。首处只测第一个位置，乘总次数。分形状测每种形状首次出现的位置，按频次加权。分母用批量 1 或相应批量的父版前向耗时。除最后一行，预测只用首轮局部对照与父版整图时间。

    {tab("回放|估计|分母|局部数|命中|漏|误|未决警|误差",q)}

    在 51 个可判定设置中，11 个回归。未决警另计报警且整图不确定或漂移的设置。误差为 55 个稳定设置的平均绝对误差，单位为百分点。局部数没有计入两种批量对应的整图测试。八次表示同图连续调用八遍，按单次计算。

    分形状单次回放中，只改分母就把误报从 16 降到 2。第二组捕获中，两个误报都成了未定，不能说它们得到纠正。这个比较已知原结果，限一项改动。连续八次漏掉了两项，不能依靠该估计替代整模计时。
    ""","bias_batch_policy bias_batch_forecasts bias_full_runs BIAS_BATCH.md",kind="dense")

def targeted(b):
    key=lambda t:(t["model"],t["dtype"],t["batch"])
    using=rows(FULL+"summary",arm="new",base="old",cache=0)
    losses={key(t) for t in using if t["label1"]=="loss"}
    gains={key(t) for t in using if t["label1"]=="gain"}
    assert len(losses)==11 and len(gains)==1
    matched=rows("bias_batch_pairs",panel="choice")
    assert losses=={(t["model"],t["dtype"],n) for t in matched for n in ("1","16") if t[f"b{n}_label1"]=="loss"}
    table=[]
    local=[]
    for a in ("first","rest","narrow","frequent","screen","positive","grid"):
        z=rows(FULL+"summary",arm=a,base="old",cache=0)
        matched=[t for t in z if key(t) in losses]
        assert len(matched)==11
        counts=Counter(t["label1"] for t in matched)
        same=next(t["label1"] for t in z if key(t) in gains)
        plans=rows(FULL+"graphs",arm=a,cache=0,run=0,batch=1)
        assert len(plans)==28
        keep=[t for t in plans if key(t) in losses]
        assert len(keep)==11 and sum(int(t["sites"]) for t in keep)==198
        assert sum(int(t["sites"]) for t in plans)==488
        direct=[t for t in rows(FULL+"summary",arm=a,base="new",cache=0) if key(t) in losses]
        fast=sum(t["label1"]=="gain" for t in direct) if direct else "—"
        table.append((LABELS[a],counts["loss"],counts["gain"],counts["bounded"],counts["unresolved"],
                      counts["unstable"],fast,{"bounded":"界内","gain":"快"}[same]))
        local.append((LABELS[a],sum(int(t["merged"]) for t in plans),sum(int(t["merged"]) for t in keep),
                     sum(int(t["merged"])>0 for t in keep),sum(t["label1"]=="gain" for t in z),
                     sum(t["label1"]=="loss" for t in z)))
    h=one("fw_published_panels",pr=72225)
    assert h["paired"]=="1" and h["examples"]=="9" and h["every"]=="0"
    b.add("models","gather-repair","避免了整模回归，有多少位置仍在使用改动？",f"""
    Paddle #72225 的九个公开输入在原报告和本机均通过整组门槛，核心留出输入有 8 个回归。分类器另测同一对实现的 64 位索引模板。

    {tab("方案|慢|快|界内|未定|漂移|胜合并|原快例",table)}

    取全换后确认变慢的 11 个设置。两套图都找到同样的 11 个。前五列和父版比较。胜合并是直接和合并版比，确认快逾 1% 的设置数。原快例指全换后唯一确认更快的设置，用各方案再与父版比。

    {tab("方案|保留总数|慢处保留|有保留|全快|全慢",local)}

    保留总数按 28 组模型与精度的 488 处统计，不重复算批量。慢处保留限上述 11 个设置共 198 处，有保留表示其中至少保留一处的设置数。末两列回到全部 56 个设置。

    只换先测到 1.10 倍加速的位置，这 11 组会全部退回父版。按报警回退只留下 12 处。网格对照保留新核体，增加线程块，198 处全用修改后的版本。它是单独的代码干预，不能算作选点收益。
    ""","bias_full_graphs bias_full_summary bias_batch_pairs fw_published_panels GEOMETRY.md",kind="dense")
