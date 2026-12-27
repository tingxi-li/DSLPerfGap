"""M2b/c. Keep bypass checks, full model and native baseline comparisons separate."""
from collections import Counter
from statistics import median

from book import TABLES,figure,fmt,one,pct,rows,tab,yes
from deploydoc import pr
from flashdoc import LABELS
from figures import Canvas,INK,LINE,TEAL,RUST,BLUE,GREY,PALE,GBG,RBG,pos

MODELS=("qwen","q3")
LENGTHS=(64,65,128,512,1024,4096,9216)


def result(k,p,n,q,arm="new",ph="full",base="old"):
    return one("backend_summary",model=k,pr=p,n=n,q=q,phase=ph,base=base,arm=arm)


def amount(t,places=1,field="direction"):
    marker={"unstable":"波动","invalid":"排除"}.get(t[field])
    if marker:
        return marker
    value=pct(t["ratio"],places,unit=False)+{"unresolved":"?","inside":"·"}.get(t[field],"")
    return value+("†" if t.get("prediction")=="invalid" else "")


def leg():
    return "单位为新旧耗时差占旧耗时的百分比。负数为加速。· 在界线内，? 未决，† 至少一项首选词元不一致。"


def panel(k,p,active):
    return rows("backend_summary",model=k,pr=p,active=active,phase="full",arm="new",base="old")


def score(t,key="direction"):
    v=Counter(z[key] for z in t)
    return " / ".join(str(q) for q in (v["faster"],v["inside"],v["slower"],v["unresolved"],
                                       v["unstable"]+v["invalid"]))


def path(b):
    if not (TABLES/"backend_scopes.csv").exists():
        return
    obs=rows("backend_checks")
    cfg=rows("backend_scopes")
    assert len(cfg)==58 and len(obs)==58*15*11
    valid=sum(yes(t,"valid") for t in obs)
    e=[]
    allrows=[]
    for active in (1,0):
        for p in (3465,3510):
            for k in MODELS:
                g=panel(k,p,active)
                z=[x for x in g if yes(x,"valid") and yes(x,"pred")]
                e.append((pr(p),LABELS[k],"命中" if active else "绕开",len(g),score(g),score(z)))
                allrows.extend(g)
    n=sum(yes(t,"active") and yes(t,"valid") for t in allrows)
    changed=sum(yes(t,"active") and yes(t,"valid") and not yes(t,"pred") for t in allrows)
    assert len(allrows)==58 and sum(yes(t,"active") for t in allrows)==44
    b.add("models","lm-backend","同一后端的两次改动，各有一条不会经过的路径",f"""
    把 LMDeploy 的历史注意力模块接入 Qwen2.5 0.5B Instruct 和 Qwen3 0.6B 的 24 层与 28 层。{pr(3465)} 修改预填充，{pr(3510)} 修改单词元解码。二者分开比较各自的合并版本和第一父提交。计入分页写入、必要的布局转换和整模前向至最后一位 logits。单请求、FP16、每页 64 个词元。前缀事先填好，预填充全长时无前缀。未计分词、采样和服务队列。

    {tab("PR|模型|路径|设置|全部|最高分词元相同",e,"llcrrr")}

    两个结果列按**加速 / 持平 / 回归 / 未决 / 排除**计数。加速和回归分别要求两个确认进程的区间都通过 −1% 和 +1% 界线。持平要求区间均在 ±1% 内。排除包括旧版重复漂移和数值检查未通过。末列再限制为通过检查且最高分词元相同的设置。

    每轮使用 5 份未用于前两组会议输入的 [VCSum 文档](https://huggingface.co/datasets/zai-org/LongBench)，共 15 份，长度与模型间配对。前后核对计算图、缓存、历史输入、原生 SDPA 和父版本，首层与整模相对 L2 上限分别为 0.002 和 0.005。保留 {valid:,} / {len(obs):,} 项检查。命中路径的 {n} 组整模比较通过数值门槛，其中 {changed} 组至少一次未保持首选词元。该门槛不能保证生成文本不变。
    ""","BACKEND.md BACKEND_TUNER.md backend_docs.csv backend_grid.csv backend_summary backend_launches backend_checks",kind="dense")


def prefill(b):
    if not (TABLES/"backend_steps.csv").exists():
        return
    t=[]
    for n,q in ((63,63),(64,64),(65,65),(127,127),(128,128),(129,129),(512,512),
                (1024,1024),(4096,4096),(1024,2),(1024,64),(1024,128),
                (4096,2),(4096,64),(4096,128)):
        vals=[]
        for k in MODELS:
            h=(k,3465,n,q)
            vals.extend((amount(result(*h,ph="local")),amount(result(*h)),amount(result(*h,"restore"))))
        t.append((f"{n:,}",q,*vals))
    spans=[]
    for k in MODELS:
        x=one("backend_steps",model=k,pr=3465,first=64,second=65,phase="full",arm="new",base="old")
        assert yes(x,"valid") and yes(x,"stable")
        spans.append(f'{LABELS[k]} 为 {fmt(x["delta"],1,signed=True)} [{fmt(x["lo"],1)}, {fmt(x["hi"],1)}] µs')
    b.add("models","lm-prefill","预填充的代价随输入长度和查询长度分别变化",f"""
    {pr(3465)} 的前九行一次性处理完整提示。后六行仅处理新来的查询。首层包括该次注意力的写入与展开，整模替换全部注意力层。“窄”表示保留新版 8 个 warp、3 个流水阶段，只将键分块宽度调回 64，仍与父版本比较。

    {tab("总长|查询|2.5 首层|整模|窄|3 首层|整模|窄",t)}

    {leg()} 首层沿用 1.10× 加速和慢 20% 的界线，整模使用 ±1%。

    **同一段文字只加一个词元。** 从 64 变 65，先算每个请求的新版减旧版，再算增量，{"，".join(spans)}。区间取两轮配对区间的外界。负值表示增加词元后，改动更有利。与只测核心函数相比，此处保留写入、展开以及模型其余层的影响。
    ""","BACKEND.md backend_steps backend_pairs backend_summary backend_scopes",kind="dense")


def track():
    c=Canvas("lmdecode","不同长度、不同替换范围的整模耗时变化",298)
    seq=[("first","第一层",BLUE,"square"),("half","前半",RUST,"diamond"),("new","全部",TEAL,"circle")]
    ticks=[-30,-20,-10,0,5]
    y=pos(-30,5,247,49)
    for j,(arm,label,color,shape) in enumerate(seq):
        left=206+j*114
        c.point(left,14,color,5.5,shape)
        c.text(left+13,19,label,15,color,700)
    c.text(5,19,"整模变化  /  %",15,INK,700)
    c.end(772,19,"总长  /  词元",15,GREY)
    for i,k in enumerate(MODELS):
        left=42+i*389
        c.text(left,41,LABELS[k],16,INK,700)
        x=pos(0,len(LENGTHS)-1,left+13,left+314)
        c.rect(left-4,y(1),337,y(-1)-y(1),PALE)
        for v in ticks:
            c.line(left-4,y(v),left+333,y(v),GREY if not v else LINE,1.3 if not v else .8)
            c.end(left-10,y(v)+5,fmt(v,0),14,GREY)
        for j,n in enumerate(LENGTHS):
            c.mid(x(j),270,n,14,INK)
        for j,(a,_,color,shape) in enumerate(seq):
            for h,n in enumerate(LENGTHS):
                s=result(k,3510,n,1,a)
                if not yes(s,"valid") or not yes(s,"stable"):
                    c.point(x(h)+(j-1)*11,286,color,4.3,"cross")
                    continue
                vals=[100*(float(s[name])-1) for name in ("ratio_lo","ratio","ratio_hi")]
                assert ticks[0]<=min(vals)<=max(vals)<=ticks[-1],(k,n,a,vals)
                u=x(h)+(j-1)*11
                c.line(u,y(vals[0]),u,y(vals[2]),color,1.8)
                c.point(u,y(vals[1]),color,4.1,shape)
    return c.finish()


def decode(b):
    if not (TABLES/"backend_scopes.csv").exists():
        return
    t=[]
    for n in LENGTHS:
        vals=[]
        for k in MODELS:
            h=(k,3510,n,1)
            vals.extend((amount(result(*h,ph="local")),amount(result(*h)),amount(result(*h,"restore"))))
        t.append((f"{n:,}",*vals))
    fix=rows("backend_summary",pr=3510,active=1,base="old",arm="restore",phase="full")
    assert len(fix)==14
    comp=rows("backend_summary",pr=3510,active=1,base="stock",arm="new",phase="full")
    assert len(comp)==14
    for k in MODELS:
        assert [result(k,3510,n,1)["prediction"] for n in (64,4096)]==["slower","faster"]
    b.add("models","lm-decode","单词元解码，从短前缀到长前缀的整模净效果",f"""
    {pr(3510)} 将这两个模型在批量 1 时的分区从 4 增至 64。总长含刚写入的一个词元。图中所有点对照同一总长的全旧前向，半数分别为 12 层和 14 层。

    {figure(track(),"横轴按七个实测总长等距排列。短竖线是两轮确认区间的外界。标签下方 × 表示排除。")}

    {tab("总长|2.5 首层|整模|恢复|3 首层|整模|恢复",t)}

    {leg()} 首层含缓存写入。只恢复分区数后，{sum(x["direction"]=="inside" for x in fix)} / 14 项回到整模 ±1% 内。两模型从 64 到 4,096 的反转均通过严格词元检查。和原生 SDPA 的整模前向比较，新后端为 {score(comp)}，依次为快、持平、慢、未决、排除。
    ""","BACKEND.md backend_runs backend_summary backend_scopes",kind="dense")


def controls(b):
    if not (TABLES/"control_probe.csv").exists():
        return
    p=one("control_probe",interrupted=1)
    fail,=[v for v in rows("control_preflight") if not yes(v,"old_equals_new")]
    assert p["inherited"]==p["retry_exact"]=="6" and p["partial_old"]=="128" and p["partial_new"]=="256"
    assert p["same_module_changed"]=="1" and p["matched_modules_changed"]=="0"
    assert fail["old_reproduced"]==fail["new_reproduced_by_old"]=="1" and fail["n"]=="64"
    ident=rows("tuning_identity")
    assert len(ident)==18 and sum(int(u["requests"]) for u in ident)==270
    fixed=sum(int(u["same_fail"]) for u in ident)
    changed=sum(int(u["matched_trace_changes"]) for u in ident)
    v8=[u for u in ident if u["warps"]=="8"]
    top8=sum(int(t["different_top"]) for t in v8)
    logit8=sum(int(t["different_logits"]) for t in v8)
    t=[]
    for q in v8:
        pars=dict(model=q["model"],n=q["n"])
        v16=one("tuning_identity",**pars,warps=16)
        def speed(a,d):
            return amount(one("tuning_summary",**pars,start=a,end=d,phase="full"),2)
        d=q["min_layer"]+"–"+q["max_layer"] if q["min_layer"] else "无"
        t.append((LABELS[q["model"]],q["n"],q["different_logits"],v16["different_logits"],d,
                  speed("old4","new4"),speed("old4","new8"),speed("old8","new4")))
    b.add("audit","unchanged-path","没有改动的解码路径也要检查线程块",f"""
    {pr(3465)} 只改预填充。首次在 Qwen2.5 总长 1,024 的解码上执行，旧模块和新模块各选中 128 和 256 线程，整模严格相等检查中断。日志没有保存当时的 logits，只能核对请求与配置。重试时把这条未改路径统一为 128 线程。该请求六种依赖历史实现的整模结果仍按失败处理，首个失败不因重试通过而消失。

    ### 固定源码，改变调优器可选的线程数

    在两份历史模块中分别固定 128、256、512 线程，并各加一份旧图重复。相同配置的 270 对新旧模块中，逐层输入或输出不同的有 {changed} 对。包括重复图在内的 810 项整模结果，和同配置旧图未逐值相同的有 {fixed} 项。

    {tab("模型|总长|256|512|首异层|同配置|正向|反向",t,"lrrrrrrr")}

    256、512 两列为只改旧模块线程数后，相对 128 线程的 logits 不同数，每行 15 个请求。“首异层”是 256 下注意力输出最早不同的位置范围，从 0 计。末三列为整模耗时变化百分比，旧→新分别用 128→128、128→256、256→128 线程。· 在 ±1% 内，? 未决。只改线程到 256 就有 {logit8} / 90 对 logits 变化，{top8} 对最高分词元变化。

    **单独留存的失败证据。** 第二次预检在总长 64 留下两份不同的输出摘要。仅用旧版分别指定两种线程数，两份摘要均逐一复现。固定配置只适用于这条未改路径，未修改预填充或 {pr(3510)} 的选型。
    ""","BACKEND_RECORD.md TUNING_CONTROL.md CONTROL_HISTORY.md control_preflight control_probe tuning_identity tuning_summary",kind="dense")


def change(t):
    if t["sign"] in ("invalid","unstable"):
        return "排除"
    return fmt(t["delta"],2,signed=True)+("?" if t["sign"]=="unresolved" else "")


def split(b):
    if not (TABLES/"decode_split_steps.csv").exists():
        return
    lengths=(64,65,128,255,256,257,512,1024,2048,4096,4097,9216)
    base=rows("decode_split_checks")
    assert len(base)==3330
    valid=sum(yes(x,"valid") for x in base)
    found=sum(x["matched_m2b"]=="1" for x in base)
    t=[]
    for n in lengths:
        values=[]
        for k in MODELS:
            opts=dict(n=n,model=k,copies=16)
            a=one("decode_split_times",**opts,arm="old")
            z=one("decode_split_times",**opts,arm="new")
            y=one("decode_split_summary",**opts,contrast="change")
            if k==MODELS[0]:
                values=[f"{n:,}",a["pages"],a["used"]+" → "+z["used"]]
            values.extend([fmt(a["us"]),fmt(z["us"]),change(y)])
        t.append(values)
    b.add("mechanism","lm-partitions","分页解码，增加分区何时能分到有效工作？",f"""
    {pr(3510)} 按设备规模、头数和批量选分区数 S，没有读取上下文长度。实测两种模型几何均从 4 变 64。总长 n，每页 64 个词元，有 P = ⌈n / 64⌉ 页。每个分区至多处理 W = ⌈P / S⌉ 页，每个 KV 头只有 ⌈P / W⌉ 个分区拿到数据。没有数据的分区仍要写最大值与权重和。第二段再合并 S 份部分结果。

    {tab("总长|页|有效分区|2.5 旧|新|差|3 旧|新|差",t,"rrcrrrrrr")}

    A100，批量 1，两个内核合计 µs。缓存已经写好。各版本先执行一次，再测同一图连续 16 次的平均值。每请求 31 组交错比较，确认阶段两个进程各 5 份文档。差为组内配对后汇总，可能不等于表中两数相减。? 表示含重复图的十个请求取值范围跨过零或触及零。

    **证据范围。** 取两个真实模型的首层输入，{valid:,} / {len(base):,} 条检查通过。与实际后端实验重合的七个长度，有 {found:,} 条对照逐项核对了请求、输入、缓存前缀及输出。其余长度只用于分析边界。
    ""","DECODE_SPLIT.md decode_split_launches decode_split_times decode_split_summary decode_split_checks",kind="dense")
    factorial(b)
    transitions(b)


def factorial(b):
    fields=("grid_at4","grid_at64","read_at4","read_at64","interaction","joint")
    vals=[]
    for k in MODELS:
        for n in (64,65,128,255,256):
            vals.append((LABELS[k],n,*(change(one("decode_split_summary",model=k,n=n,copies=16,
                                                   contrast=item)) for item in fields)))
    def positive(a,h="sign",copies=16):
        return sum(x[h]=="higher" for x in rows("decode_split_summary",contrast=a,copies=copies))
    def counts(h="sign",copies=16):
        return "、".join(str(positive(k,h,copies)) for k in fields[:4])
    b.add("mechanism","lm-factorial","没有新增有效分区时，启动和归约分别花多少？",f"""
    总长不超过 256 时，最多四页。固定合并版本、有效页分配、每头 64 个分区的物理间距和各张量地址。先改变生产部分结果的程序数 G，再独立改变读取并归约的项数 R，二者均可取 4 或 64。未启动的分区提前写入中性元，其余无效值写入 NaN。计时排除预置成本。四种组合均须通过逐值相等检查。

    {tab("模型|长度|增 G₄|增 G₆₄|增 R₄|增 R₆₄|交互|合计",vals,"lrrrrrrr")}

    单位 µs，正数表示变慢。增 G 的下标是固定的 R，增 R 的下标是固定的 G。交互为增 G₆₄ 减增 G₄，合计直接比较 64 / 64 和 4 / 4。? 表示不能从零区分。每种差都在同一计时组内计算。

    **读表。** 前四个干预列各有 10 项。十份确认请求连同重复图都为正的分别有 {counts()} 项。再要求每次都多耗时超过 0.5 µs 时，剩 {counts("half")} 项。改成每次只测一次，正向可分辨的分别有 {counts(copies=1)} 项。该干预描述两个内核组合的条件差，不能据此拆出整模耗时占比。
    ""","DECODE_SPLIT.md decode_split_design.py decode_split_pairs decode_split_summary",kind="dense")


def transitions(b):
    entries=[]
    for k in MODELS:
        for a in (64,255,256,4096):
            call=lambda arm:one("decode_split_steps",first=a,model=k,copies=16,contrast=arm)
            old=call("old")
            new=call("new")
            x=call("change")
            entries.append((LABELS[k],f"{a:,} → {a+1:,}",change(old),change(new),change(x),
                            f'[{fmt(x["lo"])}, {fmt(x["hi"])}]',change(call("old_dup")),change(call("new_dup"))))
    assert len(rows("decode_split_steps"))==144
    b.add("mechanism","lm-extra-token","在页边界再读一个词元，代价如何变化？",f"""
    每次都取同一份文档的前缀。先在同一长度内比较两个版本，再在同一请求的两个长度间做差。下表单位为 µs，按连续 16 次的平均时间。旧、新为各自多一个词元的耗时变化。差为 PR 的净增量。负数表示增加一个词元后，改动更有利。? 表示不能判定。

    {tab("模型|总长|旧|新|差|范围|旧重复|新重复",entries,"llrrrrrr")}

    “范围”覆盖两个确认进程的十份文档，每个长度的两版都可独立换用其重复图。末两列对各自的重复图做同样的组内差和跨长度差，便于判断计时波动。

    ### 四个边界各自在检验什么

    - 64 → 65 增一页，两版每个分区仍最多处理一页。
    - 255 → 256 仍是四页。用这个无分页变化的相邻点核对此处的波动。
    - 256 → 257 变为五页。旧版每个分区最多要处理两页，新版仍为一页。
    - 4,096 → 4,097 变为 65 页。新版的最大页数从一翻到二，拿到数据的分区从 64 降到 33。旧版从 16 到 17 页，仍有四个有效分区。

    每个点都重新取得这一位置的真实查询向量和缓存。输入内容、有效长度、页表也随之变化。仅靠相邻点的差无法将全部时间变化归因于页数。
    ""","DECODE_STEPS.md decode_split_edges.py decode_split_steps decode_split_edges",kind="dense")
