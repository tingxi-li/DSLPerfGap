"""Replication by change, and full-replacement workload contrasts."""
from collections import Counter

from book import TABLES,one,rows,tab,pct,fmt,yes
from effect_grid import EXTRA_NAMES
from impact import NAMES

MODELS={**NAMES,**EXTRA_NAMES}
LATER={11053:"Tile",107287:"LayerNorm",46170:"GroupNorm",122970:"Softmax",144679:"Softmax",
       43354:"CSR 指针",3465:"预填充",3510:"解码"}
AXES={"batch":"批量","replicas":"图副本","size":"边长","width":"宽度","tokens":"词元数",
      "length":"长度","total":"总长","query":"后缀","prefill":"预填充","p":"Top-P"}
PANEL={"first":"首批","later":"后批"}


def result(subset="all",level="all",rule="primary"):
    return one("later_transfer_summary",rule=rule,subset=subset,level=level)


def events(t,names):
    return [t[key]+" / "+t[key+"_prs"] for key in names.split()]


def membership(z):
    if not yes(z,"admitted"):
        return "未过"
    return "有回归" if yes(z,"held") else "未见"


def steps(b):
    if not (TABLES/"later_transfer_cases.csv").exists():
        return
    later=rows("later_transfer_cases",rule="primary")
    assert len(later)==314 and len({z["url"] for z in later})==8
    t=result()
    assert t["bypass"]=="14"
    index={(z["pr"],z["url"],z["frame"],membership(z)) for z in later}
    assert len(index)==8
    table=[]
    for pr,url,frame,label in sorted(index,key=lambda r:(r[2],int(r[0]))):
        selected=result("pr",pr)
        row=f"[{frame} #{pr}]({url})"
        table.append((row,LATER[int(pr)],label,selected["eligible"]+" / "+selected["n"],
                      selected["diluted"],selected["accumulated"],selected["reversed"],
                      selected["local_to_all"],selected["full_faster"]+" / "+selected["full_slower"]))
    tally=[]
    for rule,name in (("primary","原判据"),("floor","局部加 2 µs"),("margin2","整模带宽 2%")):
        m=result(rule=rule)
        tally.append((name,*events(m,"diluted diluted_all accumulated growth reversed local_to_all")))
    b.add("models","late-effects","另选八个 PR，分别检验稀释、累积与反转",f"""
    J 至 M 组有 314 个新设置能对应单测、单处和全换。每次单测使用前向中第一个目标位置的真实输入与同一对新旧实现。14 个设置绕过目标代码，{t["invalid"]} 个数值不合格，{t["unstable"]} 个对照漂移，保留 {t["eligible"]} 个。末列只统计全换确定快或慢的数量。

    {tab("项目改动|操作|RQ1|有效 / 登记|稀释|累积|处反|局反|快 / 慢",table,"lllrrrrrr")}

    RQ1 列区分未达到开发门槛、放行且有留出回归、放行但未在指定输入上观察到回归。单处反转要求**首处替换**和**全换**的整模方向相反。局部反转比较**单个算子**和全换。下面每格为设置数与涉及的不同 PR 数。

    {tab("敏感性|稀释|全换仍小|累积|继续增大|处反|局反",tally)}

    稀释要求算子有明显损益，首处替换的前向完全落在 ±1% 内。全换仍小单独比较算子与全换。累积要求首处在界内，全换超出界限，且额外时间差同向超过 1 个百分点。继续增大要求首处已超界，后续替换再同向扩大。单一 PR 可以在不同设置中触发多种现象。
    ""","LATER_TRANSFER.md later_transfer_summary later_transfer_cases later_contexts.py later_transfer_runs",kind="dense")
    matrix(b)


def matrix(b):
    table=[]
    t=result()
    for source,states in (("local",(("faster","单测加速"),("slower","单测回归"),("other","单测其他"))),
                          ("one",(("faster","单处变快"),("slower","单处变慢"),("inside","单处界内"),
                                  ("unresolved","单处未决")))):
        count=0
        for start,name in states:
            z=[one("later_transfer_transitions",rule="primary",source=source,start=start,dest="full",end=end)
               for end in ("faster","slower","inside","unresolved")]
            q=int(z[0]["n"])
            assert q==sum(int(v["settings"]) for v in z)
            count+=q
            table.append((name,q,*(v["settings"]+" / "+v["prs"] for v in z)))
        assert count==int(t["eligible"])
    checks=[]
    for kind,key,tag in (("admitted",0,"未通过开发测试"),("held",1,"放行且有留出回归"),
                         ("held",0,"放行且未见留出回归")):
        a=rows("later_transfer_summary",rule="primary",subset=kind,level=key)
        if not a:
            continue
        z,=a
        checks.append((tag,z["eligible_prs"],z["eligible"],*(z["full_"+x] for x in
                       ("faster","slower","inside","unresolved"))))
    assert sum(int(t[2]) for t in checks)==int(result()["eligible"])
    b.add("models","late-translation","一处没有明显影响，全换后仍有多少风险",f"""
    后批八项改动，不同设置用同一套分类判据。按第一次调用的单测结果分为三行，再按只替换这一处的模型结果分为四行。两部分各覆盖所有可比设置一次。右侧四列是全换方向，格内为设置数与涉及的不同 PR 数。

    {tab("从何处预测|设置|全换变快|全换变慢|全换界内|全换未决",table)}

    单测的加速比须超过 1.10× 或耗时增幅超过 20%。两次确认和两个旧版分母的区间需要一致。模型用 ±1% 界限。只有一次调用时，单处与全换共享结果。增量以每块中全新减去首处替换的耗时，再除以全旧的耗时，不直接相减不同图的中位数。

    {tab("按 RQ1 初始决定分组|PR|设置|变快|变慢|界内|未决",checks)}

    **解释范围。** 后一张表按开发门槛与额外输入区分，观察的是 PR 与模型设置的对应关系。算子输入和实际模型调用有时不重合。测试样本包含预训练模型的局部阶段，例如 T5 的解码器打分，不能将每条结果直接当成用户请求耗时。
    ""","LATER_TRANSFER.md later_transfer_summary later_transfer_transitions later_transfer_cases",kind="dense")


def pairs(panel,sample="neighbor",rule="primary",subset="panel",level="all"):
    return one("model_sensitivity",panel=panel,sample=sample,rule=rule,subset=subset,level=level)


def different(b):
    if not (TABLES/"model_sensitivity.csv").exists():
        return
    full=rows("model_settings")
    assert len(full)==541 and len({z["url"] for z in full})==20
    table=[]
    for panel,name in PANEL.items():
        for rule,sample,label in (("primary","neighbor","相邻"),("primary","any","任意"),
                                  ("double","neighbor","相邻 2%"),("full_only","neighbor","仅整模")):
            t=pairs(panel,sample,rule)
            table.append((name,label,t["pairs"],t["eligible"],t["resolved"],t["gain_loss"],
                          t["gain_loss_prs"],t["has_screen"],t["screen_loss"],t["confirmed_screen_loss"]))
    by_axis=[]
    parts={(t["panel"],t["level"]):t for t in rows("model_sensitivity",rule="primary",
           sample="neighbor",subset="axis") if int(t["pairs"])>0}
    for axis,caption in AXES.items():
        row=[caption]
        for panel in PANEL:
            t=parts.get((panel,axis))
            row.extend((t["eligible"],t["resolved"],t["gain_loss"],t["gain_loss_prs"]) if t else ("—",)*4)
        by_axis.append(row)
    assert all(sum(int(t["gain_loss"]) for (p,a),t in parts.items() if p==panel)==
               int(pairs(panel)["gain_loss"]) for panel in PANEL)
    assert parts["later","query"]["gain_loss"]=="6" and pairs("later")["gain_loss"]=="6"
    b.add("models","same-model","固定全换和模型，只改工作负载也会反转吗",f"""
    首批去重保留 12 项改动与 227 个设置，后批另有 8 项与 314 个设置。只配对同一 PR、同一模型与同一实现来源。一次只改一个登记维度。全长预填充将总长和查询长度一起改。每条线上先按计划值排序，再判定相邻。中间测量失败仍占一位。

    {tab("批次|配对|计划|可比|判定|反转|PR|首筛过|另端慢|严反转",table,"llrrrrrrrr")}

    反转要求同一全换在一端明确变快，在另一端明确变慢。首筛过指至少一端第 0 轮全换加速达到 1.10×，再计另一端是否确认变慢。严反转还要求前者也确认变快。仅整模放宽单测与单处替换的限制。PR 列仅对应反转。

    {tab("相邻维度|首批可比|判定|反转|PR|后批可比|判定|反转|PR",by_axis)}

    横线表示没有配对。后批 6 个反转对都涉及后缀长度。相邻按测试值排序，间隔可以大于一。同一改动、一个模型和同一个输入都可以出现在多对比较中。这些对不能当成相互独立的试验。
    ""","MODEL_PAIRS.md model_settings model_pairs model_sensitivity model_pairs.py",kind="dense")
    examples(b)


def examples(b):
    sample=rows("model_pairs",rule="primary",adjacent=1,gain_loss=1)
    tag={}
    references=Counter()
    for z in sorted(sample,key=lambda t:(t["panel"],int(t["pr"]),t["axis"],t["model"],t["fixed"],
                                         float(t["x"]),float(t["y"]))):
        tag.setdefault(z["url"],z)
        references[z["url"]]+=1
    a=[]
    for url,t in tag.items():
        name=MODELS.get(t["model"],t["model"])
        render=lambda q:format(float(t[q]),"g")
        a.append((f'[{t["pr"]}]({url})',name,AXES[t["axis"]],render("x"),pct(t["ratio0"]),render("y"),
                  pct(t["ratio1"]),references[url]))
    u=[]
    for panel,title in PANEL.items():
        for subset,level,cap in (("panel","all","全部"),("unit",1,"差一个单位")):
            hits=rows("model_sensitivity",panel=panel,rule="primary",sample="neighbor",subset=subset,level=level)
            if not hits:
                continue
            z,=hits
            u.append((title,cap,z["eligible"],z["gain_loss"],z["gain_loss_prs"],
                      z["gain_loss_nodes"],z["screen_loss"]))
    b.add("models","model-edge","哪些 PR 会在同一模型的相邻输入上改变方向",f"""
    主口径有 {len(sample)} 个相邻对发生明确反转。每个涉及的 PR 只举一对，依次按维度名、模型代号、固定项及输入值排序，取第一对。末列保留该改动全部相邻反转对的数目。百分比为各输入全换相对其同输入全旧前向的耗时变化。

    {tab("PR|模型|改变项|较小值|变化|较大值|变化|对数",a,"llrrrrrr")}

    {tab("样本|输入差距|可比对|反转对|PR|涉及设置|另端慢",u,"llrrrrr")}

    **三种方向变化分开解释。** 同一输入上改变替换位置，对应单处与全换反转。固定全部位置只改输入，对应本页。单测相对全换反转还改变了调用环境。只有第一种反转允许在同一输入、共同全旧基线上直接比较两个替换范围。

    差一个单位按注册的数轴计算。两次真实请求的文本、像素或中间值可能不同。严格保持相同数值前缀或同一组指针的对照见各机制实验。需要改变实际请求比例时，另用新的混合程序测量。
    ""","MODEL_PAIRS.md model_sensitivity model_pairs model_settings",kind="dense")
