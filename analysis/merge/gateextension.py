"""Analyses of the tensor and LMDeploy cohorts under both timers."""
from book import TABLES,fmt,one,rows,tab,yes
import lanedoc
import deploydoc


def eligible(z):
    return yes(z,"complete") and z.get("in_scope","1")=="1"


def speed(z):
    if not eligible(z):
        return "排除"
    return fmt(z["speed0"],3)+(" ✓" if yes(z,"primary") else "")


def data(tag,labels,pr):
    shape=[]
    for i,title in labels.items():
        a,t,n=[one(tag+"_gates",pr=i,gate=g,phase=m) for g,m in (("dev","graph"),("panel","graph"),
                                                                  ("dev","direct"))]
        assert a["n_held"]=="16"
        shape.append((pr(i),title,speed(a),speed(t),speed(n),a["gains"] or "—",a["harms"] or "—",
                      a["robust_inputs"] or "—",fmt(a["worst"]) if a["worst"] else "—"))
    summary=[]
    for ph,source in (("graph","图回放"),("direct","直接")):
        for g,mode in (("dev","单点"),("panel","整组")):
            q=rows(tag+"_gates",phase=ph,gate=g)
            z=[v for v in q if eligible(v)]
            keep=[v for v in z if yes(v,"primary")]
            val=lambda key:sum(int(v[key]) for v in keep)
            repeat=[v for v in keep if yes(v,"repeated")]
            summary.append((source+" / "+mode,len(z),len(keep),val("harm"),val("robust"),
                            str(val("harms"))+" / "+str(16*len(keep)),val("aa_harm"),
                            str(sum(int(v["harm"]) for v in repeat))+" / "+str(len(repeat))))
    return shape,summary


def evidence(b,tag):
    if not (TABLES/(tag+"_gates.csv")).exists():
        return
    names=lanedoc if tag=="lanes" else deploydoc
    shape,summary=data(tag,names.LABEL,names.pr)
    z=summary[0]
    n=rows(tag+"_cells")
    if tag=="lanes":
        title="索引、扫描与卷积改动的放行结果"
        count=804
        sources="LANES_EXEC.md lanes_cells lanes_runs lanes_gates lanes_summary lanes_grid.csv"
        w=rows("lanes_gates",gate="weighted",phase="graph")
        changed=[names.pr(k["pr"]) for k in w if k["primary"]!=one("lanes_gates",phase="graph",gate="panel",
                                                                   pr=k["pr"])["primary"]]
        extra=("开发面板把相同输入的多次出现合并。按原出现次数重算，放行结论改变的有 "+
               str(len(changed))+" 项"+("，涉及 "+"、".join(changed) if changed else "")+"。")
    else:
        title="LMDeploy 优化在开发目标与仓库示例上的差异"
        count=940
        sources="LM_EXEC.md lm_cells lm_runs lm_gates lm_summary lm_grid.csv"
        extra=("整组复核使用项目示例，排除不满足概率降序条件的 "+names.pr(4056)+"。"
               "其余七项的示例仍以正确性输入为主，不能代表作者实际做过的性能测试。")
    assert len(n)==2*count
    failed=sum(not yes(x,"valid") for x in n)
    b.add("changes",tag+"-outcomes",title,f"""
    {count} 种配置各用两种计时方法，{failed} 项配置与计时方法组合未通过数值检查。按图回放和单点筛选，{z[2]} 项放行，{z[3]} 项有确认回归。前三列加速比为单点图、整组图和单点直接调用。✓ 代表通过。其余列按同一批 16 个留出输入统计，未放行时也展示。

    {tab("PR|算子|单点|整组|直接|加速|回归|严格|最差 r",shape,"llrrrrrrr")}

    最差 r 取留出集中三轮耗时比中位数的最大值。加速和回归的区间须在两轮复测中分别支持加速过 1.10× 或增时超过 20%。严格还要求多重比较校正、同一输入额外增加超过 2 µs，并通过两轮重复旧版稳定性检查。

    {tab("放行条件|可比|放行|回归|严格|输入 / 留出|旧版报警|三轮放行时",summary)}

    第二张表中的回归和严格以 PR 为单位，仅看相应条件下的放行项。旧版报警按输入统计，要求两个旧版之比的区间下界在两轮都超过 1.20。末列为三轮都放行的 PR 中的回归数与放行数。{extra}
    """,sources,kind="dense")


NAMES={"content":"取值分布","layout":"内存布局","order":"排序","inplace":"原地写",
       "residual":"残差","traffic":"专家负载","distribution":"概率分布","causality":"因果掩码",
       "precision":"位宽"}


def matched(b,tag):
    if not (TABLES/(tag+"_contrasts.csv")).exists():
        return
    from math import log
    src=lanedoc if tag=="lanes" else deploydoc
    harm="harmed" if tag=="lanes" else "harm"
    equal="same_draw" if tag=="lanes" else "equal"
    old_mult,new_mult=("old_change","new_change") if tag=="lanes" else ("old_factor","new_factor")
    base=rows(tag+"_contrasts",phase="graph")
    controls=rows(tag+"_contrasts",phase="direct")
    def key(z):
        return tuple(z[k] for k in ("pr","kind","base","index"))
    lookup={key(t):t for t in controls}
    assert len(base)==len(controls)==len(lookup)
    def status(t):
        plus=yes(t,"base_gain") and yes(t,harm)
        minus=yes(t,"base_harm") and yes(t,"gain")
        return int(plus)-int(minus)
    samples=[]
    pairs=[]
    for kind,label in NAMES.items():
        g=[q for q in base if q["kind"]==kind]
        if not g:
            continue
        good=[t for t in g if yes(t,"valid")]
        plus=[t for t in good if status(t)>0]
        minus=[t for t in good if status(t)<0]
        overlap=[r for r in plus+minus if yes(lookup[key(r)],"valid") and status(lookup[key(r)])==status(r)]
        involved=lambda s:len({t["pr"] for t in s})
        pairs.append((label,involved(g),len(g),len(good),sum(yes(t,equal) for t in good),
                      len(plus),len(minus),involved(plus+minus),len(overlap)))
        if not good:
            continue
        t=max(good,key=lambda z:abs(log(float(z["ratio"])/float(z["base_ratio"]))))
        pairsignal="快转慢" if status(t)>0 else "慢转快" if status(t)<0 else "—"
        samples.append((label,src.pr(t["pr"]),t["base"]+" → "+t["index"],fmt(t["base_ratio"],3),
                        fmt(t["ratio"],3),fmt(t[old_mult]),fmt(t[new_mult]),pairsignal))
    title="改变数据与布局，PyTorch 优化会不会反向" if tag=="lanes" else "LMDeploy 优化会受哪些输入因素影响"
    details=("取值包括重复次数的集中程度、直方图的覆盖范围及索引的重复情况。排序单列，原地写只比较可直接配对的三角矩阵。摘要列要求三轮的原始输入校验值均相同。"
             if tag=="lanes" else
             "两种注意力布局核对参考结果，其他组核对输入，摘要列要求三轮均相同。仅按输入匹配不能保证输出完全相同，主判定沿用各自的数值规则。")
    sources="LANES_EXEC.md lanes_grid.csv" if tag=="lanes" else "LM_EXEC.md lm_grid.csv"
    b.add("mechanism",tag+"-matched",title,f"""
    在同一 PR 下成对查找仅一项条件不同的配置。使用图重放，包含开发、留出与诊断输入。快和慢各自要求两轮复测支持加速超过 1.10× 和耗时增加超过 20%。快转慢、慢转快只数两端均有证据的反转，复现列要求直接调用也出现同方向的反转。

    {tab("因素|PR|输入对|有效|同摘要|快转慢|慢转快|涉及 PR|复现",pairs)}

    {details} 输入对会共享基线，不作为独立样本。某项目出现多次反转也可能只涉及一项改动。

    {tab("因素|PR|配置编号|原 r|改后 r|旧版倍数|新版倍数|反转",samples,"llcrrrrl")}

    每个因素展示一组新旧比值变化最大的输入，按对数比值变化的绝对值选取。编号对应原始网格。原 r 和改后 r 在两个输入上分别计算新除以旧。末两列倍数则在同一代码版本上算改变条件后的时间除以改变前。极端例子仅作定位。
    """,f"{sources} {tag}_contrasts {tag}_cells {tag}_records",kind="dense")
