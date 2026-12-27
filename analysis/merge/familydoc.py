"""Family-level external check of the address mechanism, conditional on one PR."""
from collections import Counter

from book import TABLES,fmt,pct,rows,tab,yes

LABELS=("ConViT","GCViT","MambaOut","MaxxVit","MetaFormer","Swin","Swin V2","Swin V2 CR",
        "TinyViT","ViT RelPos","VOLO")
NAMES=("Small","XXTiny","Base","RMLP Pico","CAFormer S36","S3 Tiny","Tiny W16","Tiny NS",
       "5M","SRelPos S","D1")
SIGNS=dict(slower="↑",faster="↓",inside="·",unresolved="?",ineligible="排除",unstable="漂移",
           positive="↑",negative="↓")


def grid():
    a={(z["model"],int(z["batch"])):z for z in rows("family_panel")}
    assert len(a)==42 and all(u["measured"]==u["extra"] for u in a.values())
    for i,name in enumerate(LABELS,1):
        p,q=f"g{i:02d}p",f"g{i:02d}n"
        x,y=(a[p,j] for j in (1,16))
        s,t=(a.get((q,j)) for j in (1,16))
        assert (s is None)==(t is None)==(i==8)
        assert all(z["predicted"]==z["offset"]==z["measured"] and z["total"]==z["sites"]
                   for z in (x,y,s,t) if z)
        yield name,NAMES[i-1],x,y,s,t


def read(z,key="packed",digits=2):
    if not z:
        return "—"
    sig=SIGNS[z[key+"_direction"]]
    if len(sig)>1:
        return sig
    if key in ("pr","mix","aa"):
        return fmt(z[key+"_delta"],digits,signed=True)+sig
    return pct(z[key+"_ratio"],digits,unit=False)+sig


def good(z,m):
    return yes(z,m+"_valid") and yes(z,m+"_stable")


def summarize(panel,m):
    q=[z for z in panel if good(z,m)]
    c=Counter(z[m+"_direction"] for z in panel)
    numbers=[sum(z[m+"_direction"+end]=="slower" for z in panel) for end in ("","2","5")]
    return (len(q),*numbers,sum(yes(z,m+"_all_over1") for z in q),c["faster"],c["inside"],
            c["unresolved"],c["unstable"],c["ineligible"])


def main(b):
    if not (TABLES/"family_panel.csv").exists():
        return
    architecture(b)
    effects(b)
    rollback(b)
    acceptance(b)


def architecture(b):
    table=[]
    for name,variant,x,y,s,t in grid():
        table.append((name,variant,x["measured"]+" / "+x["total"],read(x),read(y),read(s),read(t)))
    sites=rows("family_panel",batch=1)
    allsites=sum(int(z["total"]) for z in sites)
    called=sum(int(z["measured"]) for z in sites)
    extra=rows("family_panel")
    cohort=rows("family_cohort")
    assert len(sites)==len(cohort)==21 and (allsites,called)==(697,138)
    b.add("models","family-results","另选 21 个预训练模型，哪些路径变化会拖慢整模",f"""
    延续同一个 ATen LayerNorm 修订。排除最初的八个模型定义。根据 CPU 上的地址预测，在每个命中的实现类中选总参数最少的阳性模型。再选同类中参数量最接近且预测不命中的模型做对照。Swin V2 CR 无此对照。选择过程未使用这些模型的 GPU 耗时。

    {tab("类|阳性模型|变路 / 调用|批 1|批 16|对照 1|对照 16",table,"llrrrrr")}

    各列为按注册顺序打平后新版相对同布局旧版的整模耗时变化，FP32，单位 %。↑、↓ 表示两轮复测的区间均越过 1% 界限，· 表示区间均在界内，? 未决，漂移表示重复旧版不稳。每次测至 1,000 维分类分数，不包括输入传输。

    载入权重后，{sum(yes(z,"offsets_match") for z in cohort)}/21 个模型的候选参数余数与 CPU 预估逐项一致。两种批量每次均覆盖 {allsites} 处调用，{called} 处切换为两核。21 个模型各两种批量中，{sum(yes(z,"same") for z in extra)} 组在同布局下未观察到其他节点摘要改变。节点摘要不包含运行时的访存量。
    ""","FAMILY_SELECTION.md FAMILY.md family_frame.csv family_weights.csv family_cohort family_panel family_paths",kind="dense")


def effects(b):
    table=[]
    for name,_,x,y,s,t in grid():
        table.append((name,read(x,"pr",1),read(s,"pr",1),read(y,"pr",1),read(t,"pr",1),
                      read(y,"mix",1),read(y,"aa",1)))
    match=[v for v in rows("family_matched",paired=1) if yes(v,"valid") and yes(v,"stable")]
    above=sum(float(v["difference"])>0 for v in match)
    stats=[]
    for size in (1,16):
        for group,label in ((1,"命中"),(0,"对照")):
            q=rows("family_panel",batch=size,positive=group)
            c=Counter(z["pr_direction"] for z in q)
            stats.append((size,label,len(q),c["positive"],sum(yes(v,"pr_all_above") for v in q),c["negative"],
                          c["unresolved"],c["unstable"]+c["ineligible"],sum(v["aa_direction"]=="positive" for v in q)))
    b.add("models","family-effects","在同一推理请求中测出权重布局带来的额外耗时",f"""
    在随机计时块内计算「打平时的新减旧」减去「原位时的新减旧」。每块都实际执行四条路径，模型与输入相同。这一步扣除了打平权重对旧版的影响。单位 µs，↑ 和 ↓ 在本页的界限为 0。末两列为阳性模型批量 16 的对照，分别让触发处沿用旧实现、两种布局都用重复旧版。

    {tab("类|命中 1|对照 1|命中 16|对照 16|保留旧核|重复旧版",table)}

    {tab("批|组|设置|正|逐请求正|负|未决|失效|重复正",stats,"rlrrrrrrr")}

    逐请求正要求两轮复测的 14 个请求中位数均为正，且两轮重复旧版稳定。失效包括数值不合格或计时漂移。可比较的 {len(match)} 对中，命中模型的点估计在 {above} 对中更大。同类对照用于检查预测边界，两种架构的绝对耗时本身有差异。
    ""","FAMILY.md family_paired family_contrast_runs family_contrasts family_matched family_aggregates",kind="dense")


def rollback(b):
    q=rows("family_panel",positive=1)
    table=[]
    for name,_,x,y,s,t in grid():
        table.append((name,read(y,"native"),read(y,"pack_cost"),read(y),read(y,"mixed"),read(y,"restore"),
                      read(x,"restore")))
    sensitivity=[]
    for measure,label in (("native","原位"),("packed","打平"),("mixed","保留"),("restore","保留比全新")):
        ok,n,n2,n5,all1,down,inside,u,d,f=summarize(q,measure)
        sensitivity.append((label,len(q),ok,n,n2,n5,all1,down,inside,u))
    hits=[v for v in q if v["packed_direction"]=="slower"]
    assert len(hits)==17 and all(v["mixed_direction"]=="inside" and v["pr_direction"]=="positive" for v in hits)
    assert sum(v["restore_direction"]=="faster" for v in hits)==16
    b.add("models","family-selective","无需改变权重地址也能检验变慢的机制",f"""
    保留方案在打平权重的前向中，只让缩放或偏置地址会触发新检查的位置使用原始实现，其余全部换新。每处选择在捕获前已固定。表中是整模耗时变化，单位 %。前五个数为批量 16。打平成本只比较旧版，分母为原位。全新、保留两列均相对打平后的全旧。末两列直接比较保留与全新。

    {tab("命中模型|原位|打平成本|全新|保留|比全新 16|比全新 1",table)}

    合并两个批量。可比要求数值合格且重复旧版稳定。慢 1、2、5 分别在对应百分比上判定。逐个要求 14 个复测请求均慢过 1%。快、界内、未决沿用 1% 界限。

    {tab("比较|总数|可比|慢 1|慢 2|慢 5|逐个|快|界内|未决",sensitivity)}

    17 个回归在保留后均回到界内。直接对比全新时 16 个确认变快，Swin V2 CR 批量 1 未决。该干预不需要绕过地址检查。
    ""","FAMILY.md family_design.py family_panel family_models family_runs family_aggregates",kind="dense")


def acceptance(b):
    checks=rows("family_numeric")
    assert len(checks)==42*7
    table=[]
    for arm,label in (("n_old","原位旧"),("n_aa","原位复本"),("n_new","原位新"),
                      ("p_old","打平旧"),("p_aa","打平复本"),("p_new","打平新"),("p_mix","打平保留")):
        group=[q for q in checks if q["arm"]==arm]
        count=lambda k:sum(int(q[k]) for q in group)
        n=count("examples")
        table.append((label,count("n"),count("valid"),count("strict"),count("exact"),count("native"),
                      n-count("argmax"),n-count("native_class")))
    summary=[]
    for key,label in (("native","原位"),("packed","打平"),("mixed","保留")):
        for group,tag in ((1,"命中"),(0,"对照")):
            q=rows("family_panel",positive=group)
            ok,n,n2,n5,all1,down,inside,u,d,f=summarize(q,key)
            strict=sum(z[key+"_direction"]=="slower" and yes(z,key+"_same_top") and yes(z,key+"_strict")
                       for z in q)
            summary.append((label,tag,len(q),n,strict,down,inside,u,d,f))
    b.add("audit","family-quality","扩大架构样本后的数值与稳定性审计",f"""
    每个模型有两个批量、三轮各七组图片，七臂随机交错，每请求使用 21 块。捕获前后核对直接调用及图重放。下表前五项按请求数。有效要求同时通过同布局旧版及框架实现，FP32 的绝对和相对容差各 0.001，更严各取 0.0001。完全相同只比较同布局旧版。原生列比较原始参数布局下的框架前向。

    {tab("方案|请求|有效|更严|完全相同|原生|异类|跨异类",table)}

    异类以图像计，比较同布局旧版和当前方案的最高分类分数所对应的类。跨异类用原始框架前向作参照。每行 {n:,} 个图像实例，分批、不同模型之间复用。没有按真实标签计分。

    {tab("布局|组|总数|慢|严且慢|快|界内|未决|漂移|排除",summary,"llrrrrrrrr")}

    严且慢要求三轮所有请求均过更严检查，分类与同布局旧版一致。速度只用后两轮。未变路的 ViT RelPos 对照在原位批量 1 也慢了 1.31%，旧版复本偏离约 0.2%。这个结果无法用地址解释，打平后的重复对照也出现了漂移。
    ""","FAMILY.md family_numeric family_checks family_models family_settings",kind="dense")
