"""U. Forecast and then measure the combined cost of eight forward passes."""
from book import EXP,TABLES,figure,fmt,link,load,one,rows,tab,yes
from deploydoc import pr
from figures import Canvas,BLUE,GREY,INK,LINE,PALE,RUST,TEAL,pos

MODELS=("tiny","resnet","q3")
ALL=(*MODELS,"qwen")
NAME={"tiny":"TinyLlama","resnet":"ResNet-50","qwen":"Qwen2.5","q3":"Qwen3"}
AXIS={"tiny":"单词元解码次数","resnet":"大批量次数","q3":"短前缀次数"}


def group(model):
    return "mix_decode" if model=="q3" else "mix"


def menu(model,table,**options):
    return rows(group(model)+"_"+table,model=model,**options)


def effect(model,k,contrast="new",style="spread"):
    return one(group(model)+"_effects",model=model,k=k,contrast=contrast,style=style)


def point(model,field):
    return one(group(model)+"_crossings",model=model,criterion=field)


def estimate(model,k,contrast="new",key="pct",places=2):
    q=effect(model,k,contrast,"group" if contrast.startswith("order_") else "spread")
    if q["sign"] in ("unstable","invalid"):
        return "排除"
    return fmt(q[key],places,signed=True)


def chart():
    c=Canvas("model-share","完整前向的净变化随八次调用的构成而变",320)
    c.text(2,20,"八次合计变化 / %",16,INK,700)
    for x,label,color,shape in ((240,"事先预测",RUST,"cross"),(403,"统一用新",BLUE,"circle"),
                               (571,"按输入选择",TEAL,"diamond")):
        c.point(x,15,color,5.2,shape)
        c.text(x+12,20,label,16,color,700)
    scales=[(-10,35,[-10,0,10,20,30]),(-19,5,[-15,-10,-5,0,5]),(-9,3,[-8,-6,-4,-2,0,2])]
    for index,(m,(lo,hi,margin)) in enumerate(zip(MODELS,scales)):
        x=pos(0,8,42+index*260,244+index*260)
        y=pos(lo,hi,257,70)
        c.mid(x(4),53,NAME[m],18,INK,700)
        c.rect(x(0)-6,y(1),214,y(-1)-y(1),PALE)
        for k in margin:
            c.end(x(0)-11,y(k)+4,str(k).replace("-","−"),14,INK if not k else GREY,700 if not k else 400)
            c.line(x(0)-6,y(k),x(8)+6,y(k),INK if not k else LINE,1.35 if not k else .75)
        for k in range(9):
            c.mid(x(k),281,k,15,INK,700)
            for arm,name,dx,col,shape in (("new","prior_pct",-5.7,RUST,"cross"),("new","pct",0,BLUE,"circle"),
                                          ("route","pct",5.7,TEAL,"diamond")):
                q=effect(m,k,arm)
                v=float(q[name])
                assert lo<=v<=hi and q["sign"] not in ("invalid","unstable")
                c.point(x(k)+dx,y(v),col,4,shape)
        c.mid(x(4),309,AXIS[m],16,GREY,700)
    return c.finish()


def braces(q):
    if int(q["clean"])!=9:
        return "排除"
    left=q["last_lower"] or "无"
    right=q["first_higher"] or "无"
    return f"{left} / {right}"


def brackets():
    table=[]
    for m in ALL:
        q=point(m,"sign")
        z=point(m,"material")
        i,j=int(q["below"]),int(q["above"])
        ok=int(q["clean"])==9
        table.append((NAME[m],fmt(100*float(q["p"]),1)+"%",f"{i} / {j}",braces(q),braces(z),
                      estimate(m,i),estimate(m,j),fmt(q["max_gap"]) if ok else "—"))
    return tab("模型|预测占比|预测 k|实测 k|超过 1%|左侧 %|右侧 %|最大误差",table)


def composition(b):
    if not (TABLES/"mix_decode_crossings.csv").exists() or not (TABLES/"mix_crossings.csv").exists():
        return
    intro(b)
    findings(b)
    decisions(b)
    if (TABLES/"support_summary.csv").exists():
        support(b)


def intro(b):
    grid=[]
    checks=[]
    for k,reference,axis in (("tiny",link("vLLM",16828),"查询长 2 → 1"),
                             ("resnet",link("Liger",1112),"批量 1 → 16"),
                             ("qwen",link("FI",2752,"FlashInfer #2752"),"p 为 0.8 → 1"),
                             ("q3",pr(3510,"LMDeploy #3510"),"总长 4,096 → 65")):
        g=[t for t in load(EXP/(group(k)+"_forecasts.csv")) if t["model"]==k]
        a,d=sorted(g,key=lambda q:q["endpoint"])
        grid.append((reference,NAME[k],axis,*(fmt(t["old_us"],0) for t in (a,d)),
                     *(fmt(t["delta"],0,signed=True) for t in (a,d))))
        c=menu(k,"checks")
        assert len(c)==1728
        invalid=[t for t in c if not yes(t,"valid")]
        idx=set((t["run"],t["group"],t["slot"],t["endpoint"]) for t in invalid)
        checks.append((NAME[k],len(c),len(invalid),len(idx),point(k,"sign")["clean"]))
    b.add("models","mix-plan","从整模到一组请求，能提前估计得失分界吗？",f"""
    在早期 12 项模型改动中，三项曾在同一模型的不同输入上分别加速和减速。把这三项全部带到新的输入上。另取 LMDeploy 在 Qwen3 首轮测量中的一个短前缀损失和一个长前缀收益，在两轮确认前单独写下预测。以下两类记为 A 和 B，固定使用历史测量，单位为 µs。

    {tab("改动|模型|A → B|旧 A|旧 B|差 A|差 B",grid,"lllrrrr")}

    用 a 和 b 表示全旧前向时间，d 和 e 为全新减全旧的两端差。连续八次调用，其中 k 次属于 B。预测整段相对耗时变化为 **[(8 − k)d + ke] / [(8 − k)a + kb]**。预计过零的 B 占比为 −d / (e − d)。比例按调用计，不按图像或词元数计。

    ### 换输入再测，保留每次检查

    {tab("模型|数值检查|未通过|涉及的输入设置|可用配比 / 9",checks)}

    每个进程四组，每组八个不同输入，各自有 A、B 两种条件。取新的 96 篇 MultiNews、1,536 张图片、1,536 个 GovReport 窗口和 96 篇会议文本。每个条件检查两份旧图和新版，在计时前、末次结果和计时后各一次。所有进程的相关条件均需合格，任一点失效时不在其余输入上重算。

    同一组的条件分配轮转八次，保证每个输入都分到 k 次 B。三轮使用互不相同的输入。这里有意挑选了预期会反转的条件，适合检验新请求上的预测，无法估计实际流量或所有 PR 反转的频率。
    ""","MIX.md MIX_DECODE.md mix_forecasts.csv mix_decode_forecasts.csv mix_checks mix_decode_checks",kind="dense")


def findings(b):
    b.add("models","mix-outcome","同一个部署，哪类请求多了会抵消全部收益？",f"""
    同一条 CUDA 流上连续重放八个完整前向，中间不插入计时和复位。对每组先在八次轮转中取配对中位数，再汇总四组。用后两轮的中位数平均作点估计。判定方向时要求这两轮中所有组相对两份旧图的效果均在同一侧。灰带是 ±1%，三个纵轴刻度不同。

    {figure(chart(),"每组横轴为八次中的 B 类调用数。蓝点为全部改用新版，绿点仅在 A 类使用新版。叉号标注此前对全部使用新版的预测。横向错开便于辨认。")}

    {brackets()}

    **如何读表。** 每对 k 依次给出最后一次加速、第一次变慢。实测 k 只看正负。“超过 1%”要求效应越过灰带。左右两列是预测分界两侧实际测得的变化。最大误差取九种均匀穿插配比中预测和实测相差最大的百分点数。没有对测量点之间的时间做插值。

    TinyLlama 保持总长 2,048 不变，变更查询长。ResNet-50 保持图像尺寸 224 × 224 不变。Qwen3 均只解码一个词元，把长请求截到 65 个词元也会改变当前内容和缓存。Qwen2.5 的混合估计因数值检查未过而保留空缺。
    ""","MIX.md MIX_DECODE.md mix_effects mix_crossings mix_decode_effects mix_decode_crossings",kind="dense")


def decisions(b):
    table=[]
    summary=[]
    for m in MODELS:
        for k in (1,2,4,6,7):
            table.append((NAME[m],k,*(estimate(m,k,c) for c in ("new","route","route_vs_new")),
                          estimate(m,k,"order_effect") if 2<=k<=6 else "—"))
        a=menu(m,"effects",contrast="order_effect")
        assert len(a)==5
        z=menu(m,"effects",contrast="new",style="spread")
        assert len(z)==9
        err=max(abs(float(t["mean_pct"])-float(t["pct"])) for t in z)
        gap=max(abs(float(t["pct"])) for t in a)
        drift=max(float(t["max_drift"]) for t in z)
        summary.append((NAME[m],fmt(gap,3),fmt(drift,3),fmt(err,3)))
    b.add("models","mix-order","同样八次调用，改变选择和先后顺序",f"""
    “分开选”在 A 类上用新图、B 类上用旧图。前两列以全旧为基准。第三列在同一轮内直接配对两种选择。末列按相同的八个输入和条件分配，把均匀穿插改成同类连续，比较两次全新减全旧的耗时变化。所有数据均以穿插时的全旧时间为分母，单位为百分比，负数表示节省。

    {tab("模型|k|全新|分开选|分开选减全新|连排减穿插",table)}

    ### 对先后顺序、重复旧图和汇总方式的敏感度

    {tab("模型|连排影响|旧图漂移|改用平均数",summary)}

    取绝对差最大的点，单位为百分点。连排比较 k = 2 至 6，后两列覆盖九个穿插配比。结果假定提前选择并保留两版图与所需缓存。没有计入迁移成本、队列或不同请求间的并行，无法直接用来预测在线服务吞吐。
    ""","MIX.md mix_groups mix_runs mix_effects mix_decode_groups mix_decode_runs mix_decode_effects",kind="dense")


def support(b):
    ch=menu("qwen","checks")
    invalid=[t for t in ch if not yes(t,"valid")]
    cases=set(tuple(x[k] for k in ("run","group","slot","endpoint")) for x in invalid)
    assert ("0","3","2","0") in cases
    c=one("support_boundary",step=0,run=0,group=3,slot=2,row=15)
    z=one("support_summary",step=0)
    out=[]
    for j in (-4,-2,-1,0,1,2,4):
        t=one("support_summary",step=j)
        assert int(t["rows"])==1536
        out.append((j,*(t[k+"_rows"] for k in ("reference_xor","old_xor","new_xor","old_new",
                                           "reference_order","old_order","new_order"))))
    assert c["count"]==c["reference_size"]=="98" and c["old_size"]==c["new_size"]=="99"
    assert c["old_rev_size"]=="98" and c["new_rev_size"]=="99"
    hits=[v for v in rows("support_boundary") if not yes(v,"all_equal")]
    n=len(set(v["window"] for v in hits))
    same=sum(int(t["top"]) for t in rows("support_summary"))
    b.add("models","mix-support","两个版本给出相同结果，为什么仍然排除这一组？",f"""
    {link("FI",2752,"FlashInfer #2752")} 的混合实验要求两版与排序参考都通过容差检查。在 {len(ch):,} 项中有 {len(invalid)} 项未通过，涉及 {len(cases)} 个批次条件。按事先约定，只要一种条件失败，任何含它的组合就不能用来支持性能结论。重测时保留原来的窗口和批量，不用后来增加的数值检查改写筛选结果。

    ### 一个词恰好落在阈值旁边

    首轮第 4 组、第 3 个位置、第 16 行。FP32 表示的 0.8 约为 {float(c["p"]):.11f}。排序后第 98 项加入时，精确累计概率比它高 **{fmt(c["through_ulp"],3)} 个浮点间距**。原排序参考保留 98 项，新旧版都保留 99 项。仅把词表次序反过来，保持所有概率不变，映射回原编号后，旧版保留 98 项，新版仍保留 99 项。

    固定已计算的 FP32 概率，把所需前缀乘 2⁵²，检查每项都是整数后累加，按原来的并列值规则计算该保留的词。再把阈值向左右移动 1、2、4 个浮点间距。每行统计 1,536 个窗口中的受影响行数。

    {tab("偏移|参考|旧版|新版|新旧不同|参考换序|旧换序|新换序",out)}

    前三列分别与整数累计比较。末三列比较同一实现换序前后的保留集合。七种阈值中，{n} 个不同窗口至少有一项原序结果与整数累计不符。{same:,} / {7*int(z["rows"]):,} 组原序检查保持首选词。这个诊断只针对已经舍入的概率及保留集合，不检验采样序列。
    ""","MIX_SUPPORT.md support_prefix.py support_summary support_batches support_boundary mix_checks",kind="dense")
