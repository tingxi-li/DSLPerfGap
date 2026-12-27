"""Concise synthesis of the independent panels. Share plots with the audit volume."""
from book import TABLES,figure,fmt,one,pct,rows,tab,yes
import backenddoc
import deploydoc


def decode(b):
    if not (TABLES/"backend_summary.csv").exists():
        return
    table=[]
    for model in ("qwen","q3"):
        for n in (64,65,4096,9216):
            keys=(model,3510,n,1)
            local=backenddoc.result(*keys,ph="local")
            a,c,d=[backenddoc.result(*keys,key) for key in ("first","half","new")]
            assert all(t["direction"] not in ("invalid","unstable") for t in (a,c,d,local))
            table.append((backenddoc.LABELS[model],f"{n:,}",pct(local["ratio"]),
                          *(pct(t["ratio"]) for t in (a,c,d)),
                          "一致" if yes(d,"pred") else "有变化"))
    q=backenddoc.result("qwen",3510,64,1,ph="local")
    assert q["direction"]=="inside" and 1.14<float(q["ratio"])<1.16
    for model in backenddoc.MODELS:
        assert [backenddoc.result(model,3510,n,1)["prediction"] for n in (64,4096)]==["slower","faster"]
    ctrl=rows("backend_summary",pr=3510,phase="full",active=0,base="old",arm="new")
    count=sum(x["direction"]=="inside" for x in ctrl)
    b.add("models","model-length","全层替换后，短前缀解码变慢、长前缀解码加快",f"""
    {deploydoc.pr(3510,"LMDeploy #3510")} 在这里把注意力分区从 4 增至 64。固定真实后端和预训练模型，每次追加一个词元。Qwen2.5‑0.5B 共 24 层，Qwen3‑0.6B 共 28 层。每个总长用相同的 15 篇会议文本。各点相对同一长度的旧版测量。

    {figure(backenddoc.track(),"每个点为整模耗时变化，竖线表示复测区间包络。标签下的 × 表示对照漂移超标。位置等距，仅表示实测的七种长度。")}

    {tab("模型|总长|首层算子|只换首层|换前半|换全部|首选词元",table)}

    **两种相反的漏检。** 长度 64 时，Qwen2.5 首层算子变慢约 15%，达不到 20% 的局部回归线。只换首层时整模变化也小于 1%，换全部却确认慢了 2% 以上。长度 4,096 时，只换首层又会低估全层加速。

    完整替换在 64 和 4,096 的四组结果均通过数值检查，且首选词元与旧版及原生参考一致。Qwen3 的 9,216 点有一例词元差异。另测 {len(ctrl)} 个绕过改动的预填充和追加设置，{count} 个确认在整模 ±1% 内。
    ""","BACKEND.md backend_grid.csv backend_checks backend_summary",kind="dense")


def address_plot():
    from flatdoc import NAMES,trial,eligible
    from figures import Canvas,pos,INK,GREY,TEAL,RUST,BLUE,PALE
    from math import ceil
    c=Canvas("param-address","仅改变参数位置后，整网变慢能被移除和引入",277)
    panels=(("native","原位",GREY,"cross"),("packed","无填充打平",RUST,"circle"),
            ("restored","打平后恢复参数",TEAL,"square"),("isolated","只移动参数",BLUE,"diamond"))
    marks=[]
    for i,(k,tag) in enumerate(NAMES.items()):
        a=trial(k,16)
        y=47+i*34
        c.text(4,y+5,tag,15,INK,700)
        c.end(174,y+5,a["affected"]+" / "+a["sites"],15,GREY)
        for j,(m,title,col,shape) in enumerate(panels):
            if j>=2 and not int(a["affected"]):
                continue
            u=trial(k,16,m)
            assert eligible(u),(k,m,u)
            marks.append((y+(j-1.5)*6.6,col,shape,*[100*(float(u[key])-1) for key in ("lower","ratio","upper")]))
    hi=max(12,ceil(max(v[-1] for v in marks)/3)*3)
    assert min(v[-3] for v in marks)>=-2
    x=pos(-2,hi,199,752)
    c.rect(x(-1),30,x(1)-x(-1),210,PALE)
    c.xaxis(x,[0,*range(3,hi+1,3)],30,240)
    for y,color,shape,l,m,h in marks:
        c.line(x(l),y,x(h),y,color,2)
        c.point(x(m),y,color,4,shape)
    c.text(4,18,"切换路径 / 调用",15,INK,700)
    for (key,title,col,shape),u in zip(panels,(216,318,462,626)):
        c.point(u,13,col,5,shape)
        c.text(u+13,18,title,15,col,700)
    c.end(174,261,"整模变化  /  %",15,GREY)
    return c.finish()


def addresses(b):
    if not (TABLES/"flat_models.csv").exists():
        return
    from flatdoc import trial,eligible,NAMES
    from atendoc import pr
    assert not yes(one("aten_gates",pr=107287,gate="dev",phase="graph",queries="all"),"primary")
    t=trial("swint",16)
    h=trial("swint",16,"restored")
    z=trial("swint",16,"isolated")
    k16=one("flat_numeric",model="swint",batch=16,dtype="fp16",layout="packed",arm="new")
    table=[]
    for k in NAMES:
        def show(a):
            u=trial(k,16,arm=a)
            return pct(u["ratio"]) if eligible(u) else "—"
        a=trial(k,16)
        table.append((NAMES[k],fmt(float(a["old_us"])/1000),show("first"),show("half"),
                      show("offset") if int(a["affected"]) else "—",show("new"),show("stock")))
    assert k16["examples"]=="336" and k16["argmax"]=="335" and yes(t,"same_class")
    b.add("models","brief-address","相同的图像与权重，改变参数起始地址就能引入回归",f"""
    {pr(107287,"PyTorch #107287")} 让 LayerNorm 一次各读四个缩放与偏置元素。该改动在本机未达到 1.10× 放行线，仅用于检验机制。参数起始地址不满足对齐要求时，单个向量化核会切换成两个核。用 PyTorch 的向量化工具按注册顺序打平权重，Swin‑T 中含 507 个元素的相对位置偏置就能改变后续地址余数。每点都比较相同布局下的新旧前向。FP32，批量 16。

    {figure(address_plot(),"恢复仅把受影响位置的缩放和偏置放回原址。只移动从原始模型出发，仅将这些参数放到打平后的地址。灰带为 ±1%，横线为两轮复测的区间包络。")}

    Swin‑T 打平后新版慢 **{pct(t["ratio"])[1:]}**。恢复后差距为 **{pct(h["ratio"])}**。从原布局只移动相同参数，差距又达到 **{pct(z["ratio"])}**。下表是打平后只换一处、前半、触发处、全部，以及用当前框架算子代替旧实现。共同基线为打平后的全旧版本。

    {tab("模型|全旧 ms|首处|前半|触发处|全换|框架",table)}

    **数值边界。** Swin‑T 的 336 张图片均通过 FP32 数值检查且首选类别一致。FP16 的同组全换也通过对应容差，但有 1 张图片改变首选类别。此处验证一种确实可构造的部署条件。常规原位加载不会自动产生这些偏移。
    ""","FLAT.md aten_gates flat_models.csv flat_models flat_numeric flat_placements",kind="dense")


def family(b):
    if not (TABLES/"family_panel.csv").exists():
        return
    from familydoc import grid,read,summarize
    cases=[]
    for name,_,a,c,d,e in grid():
        cases.append((name,a["measured"]+" / "+a["total"],read(a),read(c),read(c,"mixed"),read(d),read(e)))
    s=[]
    for i,l in ((1,"命中"),(0,"对照")):
        q=rows("family_panel",positive=i)
        for m,n in (("native","原位"),("packed","打平"),("mixed","保留旧核")):
            ok,w,x,y,z,fast,inside,unknown,drift,invalid=summarize(q,m)
            s.append((l,n,len(q),ok,w,x,y,z,inside,unknown,drift+invalid))
    lost=rows("family_panel",positive=1,packed_direction="slower")
    assert len(lost)==17 and len({v["model"] for v in lost})==9
    assert all(v["mixed_direction"]=="inside" for v in lost)
    b.add("models","brief-family","只保留触发点的旧实现，17 项回归都回到界内",f"""
    先在 CPU 扫描 timm 的 472 个适用定义，去掉最早看过的八个。剩余 464 个中，按注册顺序打平会让 53 个模型出现至少一个地址触发点，分属 11 个实现类。在每类选参数量最小的命中模型，并配上同类参数量最接近的未命中模型。Swin V2 CR 缺对照。

    {tab("类|变路 / 调用|批 1|批 16|保留 16|对照 1|对照 16",cases)}

    打平后的新旧整模耗时变化，FP32，单位 %。保留列只让受影响的 LayerNorm 沿用旧实现。↑、↓ 表示两个复测区间均越过 ±1% 的对应界限，· 在界内，? 未决。两种批量各有 138/697 个调用改变路径，与事先根据地址和分支所做的预测相符。

    {tab("组|布局|设置|可比|慢 1|慢 2|慢 5|逐个|界内|未决|失效",s,"llrrrrrrrrr")}

    慢 1、2、5 为越过各百分比界限的设置数。逐个还要求 14 个请求中位数均慢过 1%。失效均为对照漂移。17 项来自 9 个模型。原位对照也有 1 项慢 1.31%，无法用地址解释。这 21 个模型仍只验证一项 PR。
    ""","FAMILY_SELECTION.md FAMILY.md family_cohort family_panel family_aggregates family_numeric",kind="dense")


def inventory(b):
    if not all((TABLES/(name+".csv")).exists() for name in ("frontier_counts","review_counts","account_counts")):
        return
    from admissiondoc import FRAME
    a=one("frontier_counts",subset="inventory")
    q=one("account_counts",subset="inventory",gate="admitted",target="relative")
    strict=one("account_counts",subset="inventory",gate="repeated",target="plus2")
    assert a["attempted"]=="174" and q["account_attempted"]=="110" and a["harm"]==q["harm"]
    groups=[]
    for k,label in [*FRAME.items(),("early","首批去重"),("review","新增合计")]:
        t=one("frontier_counts",subset=k)
        name=(k+"　" if len(k)==1 else "")+label
        groups.append((name,t["attempted"],t["eligible"],t["admitted"],t["harm"],t["plus2"],
                       t["inputs"]+" / "+t["queries"],t["repeated_harm"]+" / "+t["repeated"]))
    later=one("frontier_counts",subset="review")
    outside=one("pilot_exclusions",subset="git_new_repo",dropped="")
    owner=one("pilot_exclusions",subset="git_new_owner",dropped="")
    b.add("changes","brief-inventory","从最初的两个案例，扩展到多少种独立改动？",f"""
    11 批样本涉及 {a["projects"]} 个仓库、110 个提交账号。按 PR 链接去重，登记 174 项，{a["eligible"]} 项可比，{a["admitted"]} 项达到各组放行门槛，**{a["harm"]} 项在额外输入上确认回归**。这是核算不同实验中观察到的案例数。不能据此估计开源优化的总体回归率。

    {tab("采样来源|登记|可比|放行|回归|加 2 µs|回归输入 / 留出|三轮放行时",groups)}

    **独立性检验。** 回归涉及 {q["repository_max"]} 个仓库、{q["account_max"]} 个账号。若任意两项都不能重复账号或仓库，最多可取 {q["matching"]} 项。同时要求三轮都放行且绝对回归也超过 2 µs，还有 {strict["matching"]} 项可以这样选。不同账号和仓库仍可能使用相近的实现。

    **排除原项目。** 事后去掉 A 组和原试点涉及的六个仓库，仍有 {outside["admitted"]} 项放行、{outside["confirmed"]} 项回归，涉及 {outside["projects"]} 个仓库。把排除范围扩大到同一 GitHub 所有者后，仍有 {owner["admitted"]} 项放行、{owner["confirmed"]} 项回归。

    A 到 F 保留分组原数，汇总时去掉 E 重复的 vLLM #20331。I 到 M 为另一批 {later["attempted"]} 项，每项另测 16 个输入。I 用直接调用，J 到 M 用 CUDA 图。末列为三轮均放行时的回归数与放行数。G 和 H 是 CUB 补充研究，单位不同。159 项有 GitHub 合并记录，15 项由 PyTorch 主线提交验证落地。
    ""","FRONTIER.md change_index workload_index RESULT_INDEX.md frontier_counts ACCOUNTS.md account_counts accounts.csv PILOT_OVERLAP.md pilot_exclusions",kind="dense")
    cases=[]
    for gate,subset,name in (("anchor","inventory","单点 · 完整清单"),("anchor","mapped","单点 · 可对应公开尺寸"),
                             ("panel","inventory","整组 · 可对应公开尺寸"),("panel","exact","整组 · 排除近似值"),
                             ("panel","reported_pass","整组 · 原文也达标"),
                             ("panel","reported_non_alt","再排除已知不同基线")):
        z=one("review_counts",gate=gate,subset=subset)
        cases.append((name,z["prs"],z["eligible"],z["admitted"],z["confirmed"],z["plus2"],
                      z["confirm_repeat"]+" / "+z["repeated"]))
    t=one("review_counts",gate="panel",subset="reported_pass")
    comparisons=[]
    for v in rows("review_panels",reported_pass=1):
        if not yes(v,"admitted"):
            continue
        lo,hi=[fmt(v["reported_"+k]) for k in ("min","max")]
        comparisons.append((f'[{v["frame"]} #{v["pr"]}]({v["url"]})',v["inputs"],lo if lo==hi else lo+"–"+hi,
                            fmt(v["speed0"],3),"是" if yes(v,"repeated") else "否",v["held_harmed"]))
    assert int(t["admitted"])==len(comparisons) and int(t["confirmed"])==sum(int(x[-1])>0 for x in comparisons)
    b.add("changes","brief-mapped","公开对比和 A100 重测都达标，仍能找到回归吗？",f"""
    只看 I 到 M。先从 52 份 PR 正文中匹配出 16 份可按尺寸重放的算子级比较。将开发门槛从一个输入扩成整组，要求几何平均加速 ≥ 1.10× 且最差一项耗时增加 ≤ 20%。分别对原文数字与本机测量做判断。额外 16 个输入始终独立于这组比较。

    {tab("证据与开发门槛|登记|可比|放行|回归|加 2 µs|三轮放行时",cases)}

    **最接近开发者问题的子集。** 原文达标、本机整组也放行的 {t["admitted"]} 项中，有 {t["confirmed"]} 项在其他输入上出现确认回归。下表逐项列出。多台设备时给出各自几何平均的范围，每台都必须达标。末列为 16 个额外输入中的回归个数。

    {tab("改动|公开尺寸|原文倍数|本机倍数|三轮均放行|回归输入",comparisons)}

    **公开证据的限制。** 这里能复核正文里的数据和当前机器上的结果。作者实际测试集、CI 决策、分布和旧基线可能不同。原文可在合并后编辑。只做了一轮辅助标注，可能漏掉外链、图片或讨论中的数字。文中另列未放行、撤回与仅作诊断的比较。
    ""","REVIEW_EVIDENCE.md review_counts review_panels review_matched review_claims.csv review_pairs.csv",kind="dense")


def budget(b):
    if not (TABLES/"charge_summary.csv").exists():
        return
    from admissiondoc import POLICY,amount
    candidates=[]
    limit=[]
    for p,name in POLICY.items():
        def get(n=2,target="relative"):
            return one("frontier_decisions",target=target,policy=p,subset="review",budget=n)
        def charge(n=2,target="relative"):
            return one("charge_summary",target=target,subset="review",budget=n,policy=p,
                       rule="resume",unit="seconds" if isinstance(n,float) else "queries")
        d=get()
        t=charge()
        assert abs(float(d["located"])-float(one("charge_summary",subset="review",budget=2,policy=p,
                              rule="alert",target="relative",unit="queries")["found"]))<1e-7
        candidates.append((name,*(amount(get(k)["located"]) for k in (1,2,3,5)),amount(d["hit"]),
                           amount(d["false"]),amount(d["mixed"]),fmt(d["seconds"],1)))
        limit.append((name,amount(t["found"]),amount(t["repeat_calls"]),fmt(t["seconds"],1),
                      *(amount(charge(k)["found"]) for k in (.25,1.,5.)),amount(charge(2,"plus2")["found"])))
    q=one("frontier_decisions",subset="review",target="relative",transfer=1,budget=2)
    u=one("charge_summary",subset="review",budget=2,policy="uniform",rule="resume",target="relative",unit="queries")
    all_tests=rows("charge_summary",subset="review")
    passed=sum(bool(z["adjusted"]) and float(z["adjusted"])<.05 for z in all_tests)
    assert q["policy"]=="minimum"
    b.add("testing","brief-recheck","转到另一批 PR，按相同测试配额重放",f"""
    I 到 M 共 {q["n"]} 个放行 PR，其中 {q["harm"]} 个确认回归。每项有 16 个额外输入。首报即停，前四列按补测配额统计能定位到确认输入的 PR 数。后四列都用两项配额。命中只要求首报的 PR 确有回归。误拦为有报警但在 16 项内未确认回归的 PR 数。随机取无放回精确期望。

    {tab("顺序|定位 1|定位 2|定位 3|定位 5|命中|误拦|上限|秒",candidates)}

    只提高开发加速门槛，若要拦下所有确认回归，至少还会拦下 {q["cost_to_avoid_all"]} 个未确认回归的 PR。表中上限允许事后知道所有标签，随机混合两道加速门槛，在同样的预期误拦数下最多能命中多少个 PR。该方案无需补测，不能直接给出复现输入。A 到 F 上预选的两项顺序是最小优先。

    ### 每次报警都付两轮复核成本，未证实则继续测

    {tab("顺序|定位 2|复测次|总秒|限 0.25 秒|限 1 秒|限 5 秒|加 2 µs",limit)}

    前三列用两个不同输入的配额。接着改成每个 PR 限时，超时的测量计费但不能定位。末列为两项配额并要求绝对差也超过 2 µs。随机两项的定位数中央 95% 范围为 {u["q025"]} 至 {u["q975"]}。在 210 个固定顺序、预算和判据组合中，{passed} 个在同时校正后达到 0.05 界限。比较仅针对这些固定记录，尚无通用优势的证据。
    ""","FRONTIER.md CHARGE.md frontier_decisions charge_summary charge_decisions",kind="dense")


def broad(b):
    if not (TABLES/"model_sensitivity.csv").exists():
        return
    import linkeddoc as link
    from mixdoc import findings
    from warningdoc import dichotomy
    first=one("transfer_views",view="distinct",rule="base")
    later=link.result()
    assert (first["prs"],later["prs"])==("12","8")
    axes=("diluted","diluted_all","accumulated","accumulated_gain","accumulated_loss","reversed","local_to_all")
    stats=[]
    for name,measure in (("首批",first),("后批",later)):
        stats.append((name,measure["eligible"],*link.events(measure," ".join(axes))))
    q=[]
    for k,label in link.PANEL.items():
        for rule,sample,name in (("primary","neighbor","相邻"),("primary","any","任意"),
                                 ("double","neighbor","相邻 2%")):
            p=link.pairs(k,sample,rule)
            q.append((label,name,p["eligible"],p["resolved"],p["gain_loss"],p["gain_loss_prs"],
                      p["gain_loss_nodes"],p["confirmed_screen_loss"]))
    b.add("models","brief-two-panels","同一改动有三种不同的方向反转",f"""
    首批 281 个整模设置中，舍去一个诊断 PR，同一注意力改动仅保留 Git 实现。剩 12 项、227 个设置。后批另有 8 项、314 个设置。两批都要求目标路径实际执行、输出合格且重复旧版稳定。未通过 RQ1 开发门槛的改动也可以用于机制分析。两批采用各自的输入和计时协议。

    {tab("来源|可比|稀释|全换仍小|累积|累积快|累积慢|处反|局反",stats)}

    各格为设置数与涉及的 PR 数。稀释要求算子有明确损益而单处替换的模型变化落在 ±1% 内。全换仍小用同一算子判据，另看全换落在带内的有多少。累积要求单处在界内，全换超界，且同块增量同向超出 1 个百分点。各类现象允许重叠。

    **处反**比较只换一处与全换，**局反**比较同一处的单测与全换。二者都固定输入。再固定全部位置，对**输入反转**逐对核查。每次只改同模型、同 PR 和同一实现的一项登记参数，包括用预填充长度同时决定查询长和总长的设置。

    {tab("来源|配对|可比|有判定|反转对|涉及 PR|涉及设置|筛查反转",q,"llrrrrrr")}

    相邻指计划列表上的相邻值，数值未必相差一。筛查反转再要求其中一端的第 0 轮全换加速至少 1.10×，并且这种收益在复测时确认。配对有共享输入。这里统计现象覆盖面，不把它们视作独立样本。
    ""","VIEWS.md LATER_TRANSFER.md MODEL_PAIRS.md transfer_views later_transfer_summary model_sensitivity",kind="dense")
    if all((TABLES/(key+".csv")).exists() for key in ("mix_crossings","mix_decode_crossings")):
        findings(b)
    dichotomy(b,details=False)


def estimate(b):
    if not (TABLES/"address_summary.csv").exists():
        return
    from costdoc import METHODS,dotplot,metric,prediction
    t=[]
    for k in ("zero","first","largest","calls","elements","rows","any"):
        q=metric(k)
        only=k=="any"
        f=lambda field:"—" if only else fmt(q[field])
        alerts=[q["hit"+s]+" / "+q["unsupported"+s] for s in ("1","2","5")]
        t.append((METHODS[k],f("mae"),f("med"),f("maximum"),*alerts))
    x=prediction("g04p",16)
    y=prediction("g05p",16)
    row=one("address_effects",phase="single",model="g04p",batch=16,method="rows")
    assert yes(x,"comparable") and yes(y,"comparable")
    r=metric()
    b.add("models","brief-estimate","调用次数、行数和元素数，哪种能解释回归大小",f"""
    最初六个模型上，汇总 FP32 变路位置独立计时的额外耗时。按调用次数、行数或元素数算出单位代价，用另外 11 个命中模型的调用轨迹与旧版时间外推。首处与最大位置各用单点按元素估算，再乘以总调用数。

    {figure(dotplot(),"菱形为预先选定的按元素估计，圆点为两轮复测，绿线为 1%。未因预测误差而排除样本。")}

    {tab("预测依据|平均误差|中位|最差|1% 检出 / 多报|2%|5%",t)}

    列出 {r["comparable"]}/22 项可比设置的绝对误差，单位百分点。分类统计另去掉区间未决项。MaxxVit 批量 16 有 {int(x["rows"]):,} 行，按元素预计多耗时 {fmt(x["predicted"])}%，按行预计 {fmt(row["predicted"])}%，实际 {fmt(x["actual"])}%。MetaFormer 只有 {y["rows"]} 行，实际 {fmt(y["actual"],2,signed=True)}%。这项分析在看到两轮运行后提出，第三轮前固定全部估计。仅用于比较同一地址条件下的外推方式。
    ""","ADDRESS_TRANSFER.md address_predictions_frozen.csv address_rates address_effects address_summary",kind="dense")


def native(b):
    if not (TABLES/"sdpa_internal_cells.csv").exists() or not (TABLES/"score_fp_series.csv").exists():
        return
    import scoredoc as s
    data=[]
    chosen=s.native_rows()
    for t in chosen:
        data.append((s.mode(t),t["n"],t["q"],t["keys"],t["calls"],
                     *(s.change(s.native_cell(t,p),digits=2) for p in s.TAG)))
    head,=[t for t in chosen if t["n"]==t["q"]=="1025" and t["dtype"]=="fp32" and not yes(t,"expand")]
    stats=[]
    for p,h in s.TAG.items():
        local=one("score_fp_series",model="qwen",n=1025,q=1025,pr=p)
        x=s.native_cell(head,p)
        stats.append((p,pct(local["kernel_ratio"]),s.change(local,"full_ratio",2),s.change(s.native_cell(head,p,"first"),digits=2),
                      s.change(x,digits=2),s.change(s.native_cell(head,p,"restore"),digits=2)))
    g=rows("score_path_nodes",phase="full",arm="default",run=0)+rows("score_fp_nodes",phase="full",arm="default",run=0)
    assert len(g)==76 and sum(not yes(t,"bypass") for t in g)==12
    b.add("models","brief-native","上层调用消失，底层优化还会影响推理吗？",f"""
    用四个预训练语言模型的 76 个输入配置切到默认 SDPA。Python 层都未显式调用 Softmax，12 个配置的 CUDA 图里仍有独立 Softmax 核。选出 Qwen2.5 0.5B，在原始模型内拦截 ATen 的底层算子。保留默认后端选择与掩码。

    {tab("配置|总长|新增|KV 头|命中 / 24|#122970|#144679",data)}

    **只改表示。** FP32 整段 1,025，保持相同权重、输入和因果限制。在展开组，先让 Transformers 重复 KV 头，再调用 SDPA。两种表示各自对比两次历史提交的新旧版。没有触发替换时，两次赋值的输出必须完全相同，计时差只作对照。

    {tab("改动|显式裸核|显式整模|默认首层|默认全换|默认复原",stats)}

    第二表固定为 FP32 整段 1,025，9 条真实会议文本。复原分别保留新版实现、恢复原线程块大小或同时恢复两个分支选择。裸核单独计时，其余测至末词元完整输出。这里研究两个特定历史提交能否进入默认路径，每项都只计一个 PR。
    ""","SCORE_PATH.md SCORE_FP.md SDPA_INTERNAL.md score_fp_series sdpa_internal_cells sdpa_internal_nodes",kind="dense")


def paired_groupnorm(b):
    if not (TABLES/"joint_shared.csv").exists():
        return
    from guarddoc import TORCH,LIGER,joint_example,show,crossed
    first=one("joint_overview",phase="evict",stage="edge",boundary=0)
    repeat=one("joint_overview",phase="repeat",stage="edge",boundary=0)
    assert all(q["valid"]=="96" and q["both"]=="0" for q in (first, repeat))
    data=[(t["dtype"].upper(),t["per_group"],t["width"],fmt(t["pt_old_us"],1),
           show(t,"pt"),show(t,"force"),show(t,"restore"),show(t,"lg")) for t in joint_example()]
    trials=[]
    for stage,label in (("edge","主组"),("rows","批量")):
        g=crossed(stage,"evict")
        for side,n in ((-1,"左"),(0,"中"),(1,"右")):
            a=[t for t in g if int(t["shift"])==side and all(yes(t,k+"_valid") for k in ("pt","force","restore","swap"))]
            bad=lambda method:sum(yes(t,method+"_harmed") for t in a)
            trials.append((label,n,len(a),bad("pt"),bad("force"),bad("restore"),
                        sum(yes(t,"force_harmed") and yes(t,"restore_safe") for t in a)))
    b.add("mechanism","brief-joint","在另一项 GroupNorm 改动上，边界效应能复现吗？",f"""
    将 PyTorch {TORCH} 与 {LIGER} 的 Git 实现放到相同输入上，各自对照父版本。主组 {first["valid"]} 个输入均通过两项数值检查。清缓存后两项各有 {first["pt_harmed"]}、{first["lg_harmed"]} 个确认回归，**没有重叠**，{first["opposite"]} 个在另一项确认加速。连续重复时各有 {repeat["pt_harmed"]}、{repeat["lg_harmed"]} 个回归，仍无重叠。

    {tab("精度|组内通道|组宽|PT 旧 µs|PT 新|强制 32|强制 512|Liger 新",data)}

    第一表另列 PyTorch 原始开发与回归输入附近的 7 个配置。除旧版一列外均为新旧比值。↑ 表示超过 1.20，↓ 表示加速超过 1.10×，均要求两轮复测的区间支持该结论。

    **只动一个图节点。** 组宽少于 512 时，PyTorch 新版给归约分配 32 个线程。达到 512 改为 512 个线程。给定相同输入与编译结果，分别强制两种线程数。下表在 512 左、中、右各汇总一行。批量组单独改变样本数。

    {tab("输入组|位置|纳入|默认慢|强制 32 慢|强制 512 慢|双向确认",trials,"llrrrrr")}

    双向确认要求强制 32 确认回归且强制 512 后两轮上界均 ≤ 1.20。这类输入提供了线程块选择的证据。两个项目发生切换的条件和代价不同，不能共用一份危险尺寸清单。
    ""","JOINT.md joint_shared joint_overview joint_cells joint_block.py",kind="dense")


def deployed_norm(b):
    if not (TABLES/"guard_scopes.csv").exists():
        return
    from guarddoc import TORCH,LIGER,scores,cases,view,scope
    summary=[]
    costs=[]
    for k,tag,a in [(46170,"PyTorch","new"),(1112,"Liger","l_new")]:
        full=rows("guard_scopes",arm=a)
        assert len(full)==20 and all(yes(t,"stable") and yes(t,"valid") for t in full)
        for subset,name,num in (("registered","方形",8),("stress","裁剪",12)):
            selection=[t for t in full if yes(t,"stress")== (subset=="stress")]
            assert len(selection)==num
            bad=[t for t in selection if int(t["evict_harmed"])>0]
            count=lambda which,value:sum(t["direction"]==value for t in which)
            assert count(bad,"slower")==count(selection,"slower")==0
            summary.append((tag,name,num,count(selection,"faster"),len(bad),
                            *(count(bad,v) for v in ("faster","inside","unresolved"))))
            costs.append((tag,name,*(fmt(scores(k,subset,m)["error_pp"])
                                     if k==46170 or m!="guard" else "—"
                                     for m in ("first","extremes","uniform","volume","guard","all"))))
    example=[]
    for k,label,t in cases():
        if k=="resnet" and t["batch"]=="1" and t["width"] in ("192","193"):
            example.append((t["width"],t["warp"],t["evict_harmed"],
                            *(view(scope(k,t["index"],a)) for a in ("focus","control","new","reset","pin"))))
    assert len(example)==2
    b.add("models","norm-compare","发现局部回归，是否就该否决一项修改？",f"""
    重新加载 PyTorch {TORCH} 与 {LIGER} 的历史实现，在相同的 ResNet‑50 GN、BiT 和扩散 U‑Net 上各自做新旧对比。方形用模型的常规输入，裁剪只用于两个分类器的边界诊断。两类都测批量 1 和 8。这里全量替换，上一页的首处对比仍来自提取版。

    {tab("项目|输入|设置|全换快|有慢点|其中快|带内|未决",summary,"llrrrrrr")}

    有慢点指至少一处单测确认回归，末三列只看这些设置。全换没有一项确认慢过 1%。**局部风险不等于整模回归。** 两次修改的慢点出现在不同设置里。

    {tab("图宽|32 线程|慢点|五处|等量|全部|改回 512|指定 32",example)}

    以 PyTorch 的 ResNet 批量 1 为例。宽度加一使末段五处的组宽从 480 变到 560。等量替换改另五处。末两列在全换后仅改归约线程数，让全部用 512，或指定末段五处用 32。所列为整模耗时变化 %，· 在 ±1% 内，? 未决。

    {tab("项目|输入|先到|两端|随机|总量|分支|测全",costs,"llrrrrrr")}

    **仅测两类调用。** 表中为预测全换效应的平均绝对误差，单位百分点，测全另作参考。额外验证的是 PyTorch 修改。分支优先在裁剪组表现好，方形组先到更准。Liger 已参与早期测试，沿用总元素量排序仍有优势。
    ""","GUARD.md GUARD_POLICY.md guard_scopes guard_policy_summary guard_edges",kind="dense")
