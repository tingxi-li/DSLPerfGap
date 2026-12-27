"""Second sample of image-level paired detector observations, shown only after verification."""
from collections import Counter

from book import TABLES, fmt, one, pct, rows, tab
from nmsdoc import STATUS, MARKS, link

FRONT="nms_cap_effects"
EDGES="nms_cap_contrasts"
STUDY="NMS_CAP.md nms_cap_images.csv"
INIT="nms_model_effects"
G={"actual":"实际层级","shuffled":"打乱层级","five":"随机 5","ten":"随机 10","eighty":"随机 80"}
ACTION={"loss":"慢","gain":"快","open":"未定","bounded":"界内","unstable":"不稳","invalid":"排除","inactive":"无切换"}
DELTA={"up":"上升","down":"下降","open":"未定","invalid":"排除","unstable":"不稳","inactive":"无切换"}


def ready():
    return (TABLES/f"{FRONT}.csv").exists() and (TABLES/f"{INIT}.csv").exists()


def causes():
    v=rows(FRONT,cap=4000,scope="site")
    data={(x["coords"],x["confidence"],x["groups"]):x for x in v if x["phase"]!="roi"}
    assert len(v)==21 and len(data)==20
    return data


def band(t,percent=True):
    if t["decision"] in ("invalid","unstable"):
        return "—"
    def show(x):
        return pct(x,2,unit=False) if percent else fmt(x,3)
    return show(t["lo"])+" 至 "+show(t["hi"])


def cap(b):
    if not ready():
        return
    settings=[]
    for limit in (1000,4000):
        for scope,title in (("rpn","只换提议"),("roi","只换分类"),("all","两处全换")):
            t=one(FRONT,cap=limit,phase="full",scope=scope)
            settings.append((f"{limit:,}",title,t["valid"],t["active"],"—" if t["decision"] in ("invalid","unstable") else pct(t["ratio"],2,unit=False),
                             band(t),ACTION[t["decision"]],ACTION[t["joint"]]))
    fast=one(INIT,model="faster",pr=8925,config="limit",scope="all",phase="full")
    mobile=one(INIT,model="mobile",pr=8925,config="limit",scope="all",phase="full")
    assert fast["decision"]=="loss" and mobile["decision"]=="inactive"
    a,z=(one(FRONT,cap=k,phase="rpn") for k in (1000,4000))
    def span(t):
        return f'{int(t["n_lo"]):,}–{int(t["n_hi"]):,}'
    d=one(EDGES,dimension="cap",scope="all")
    assert d["decision"]=="invalid"
    a_old=[q for q in rows("nms_cap_arms",phase="full",cap=4000,arm="gpu5") if q["valid"]=="0"]
    hidden=sum(int(t["final"]) for t in a_old)
    assert len(a_old)==36-int(d["valid"])
    b.add("models","nms-cap","保持默认置信门槛，只提高提议框上限",f"""
    在 Torchvision {link(8925)} 的公开基准中，真正改变分支的 4 个输入全部加速。第一批图上，调限同时改了置信门槛。Faster R-CNN R50 v2 全换增加 {pct(fast["ratio"])}，MobileNet 版没触发。看到这个结果后，按原抽样顺序另取 **36 张互不重叠的 COCO 图片**，在前一模型中固定最终门槛 0.05。

    **只把提议网络每层进入 NMS 前的候选上限从 1,000 调到 4,000。** 同一张图片在两种上限下分别比较新旧版，保留骨干和检测头，批量 1。实际进入这次 NMS 的框数分别为 {span(a)} 和 {span(z)}。旧版超过 5,000 框后逐类执行，新版到 25,000 仍只调用一次。

    {tab("上限|替换范围|有效|切换|增时 %|区间 %|判定|严格",settings,"rlrrrrll")}

    **这次复核不能确认性能回归。** 切换列按实际改变路径的图片计。高上限组有 {len(a_old)} 张图的旧版未通过与发布版的中间检查，其中 {hidden} 张最终输出仍相同。包括两种上限间的配对比较在内，未通过的整组结果保留在原始记录里，不删除个别图片重算。

    **复核规则。** 每个进程 12 张新图，每图 11 个交错块。三轮中位数取平均，区间包住三轮与两个旧版分母的各个区间。整模边界 ±1%，需全部 36 张图核对中间输入、有序索引和最终输出。严格列再合并图片，对 69 个检验的 276 个单侧尾统一修正。此例复核同一个 PR，不能扩充样本分母。
    """,STUDY+" nms_model_effects nms_cap_images nms_cap_arms nms_cap_effects nms_cap_contrasts",kind="dense")


def grid(b):
    bank=causes()
    headers=[]
    for key,name in G.items():
        v=[bank[x,y,key] for x in ("actual","public") for y in ("actual","random")]
        def sign(t):
            code=t["decision"]
            return (fmt(t["ratio"],3) if code not in ("inactive","invalid","unstable") else "")+STATUS[code]
        headers.append((name,*(sign(t) for t in v),*(fmt(float(t["fraction"])*100,2)+"%" for t in v[::2])))
    ref=bank["actual","actual","actual"]
    counts=Counter(t["decision"] for t in bank.values())
    stat=[]
    for name,title in (("boxes","只换坐标"),("scores","只换分数"),("groups","相邻分组")):
        values=rows(EDGES,dimension=name)
        r=Counter(t["decision"] for t in values)
        strict=Counter(t["joint"] for t in values)
        stat.append((title,len(values),*(r[k] for k in ("up","down","open")),
                     sum(r[k] for k in ("invalid","unstable","inactive")),strict["up"],strict["down"]))
    b.add("mechanism","nms-workload","同样多的框，替换哪部分输入会改变优化效果？",f"""
    从第二批图片中截取候选上限 4,000 时的提议调用。对每张图固定框数和重叠门槛 0.7，分别选择实际或公开生成器的坐标、实际或随机分数，再与五种分组交叉。20 种输入随机排序，每个 17 块。合成输入只做局部测试。

    {tab("分组|实框实分|实框随机分|生成框实分|生成框随机分|留实框|留生成框",headers)}

    各格为新旧耗时比。{MARKS} 第四个比值的组别仍由行决定。末两列为保持实际分数时的保留框比例。实际输入有 {ref["valid"]}/36 张通过。20 项中加速 {counts["gain"]} 项，回归 {counts["loss"]} 项，数值排除 {counts["invalid"]} 项。

    ### 在同一张图上，只改变一个因素

    {tab("变化|对照|上升|下降|未定|未采用|严格升|严格降",stat)}

    上升和下降指新旧耗时比的变化，比较后一个比值除以前一个。坐标和分数由实际改为生成。分组按上表自上而下相邻比较，打乱层级保留每组总数。三种随机分组共用一次 80 类抽样，合并为 10 类和 5 类。

    未采用包括数值不符、重复旧版不稳和无切换。严格列再要求 69 项同时校正后方向一致。改坐标也会改变重叠、精度和抑制结果，不能把全部差异归于保留框数。
    """,STUDY+" nms_cap_calls nms_cap_effects nms_cap_contrasts",kind="dense")


def matched(b):
    bank=causes()
    pairs=[]
    for g,label in G.items():
        for score,s in (("actual","实际"),("random","随机")):
            a,z=bank["actual",score,g],bank["public",score,g]
            t=one(EDGES,dimension="boxes",phase0=a["phase"],phase1=z["phase"])
            pairs.append((label,s,t["valid"],fmt(a["ratio"],3),fmt(z["ratio"],3),
                          band(t,False),DELTA[t["decision"]],DELTA[t["joint"]]))
    steps=[]
    for field,p1,p2 in (("坐标",("actual","actual","actual"),("public","actual","actual")),
                         ("分数",("actual","actual","actual"),("actual","random","actual")),
                         ("分组",("actual","actual","actual"),("actual","actual","shuffled"))):
        a,z=bank[p1],bank[p2]
        steps.append((field,fmt(a["old_us"],1),fmt(a["new_us"],1),
                      fmt(z["old_us"],1),fmt(z["new_us"],1),fmt(z["kept"],1)))
    b.add("mechanism","nms-boxes","逐个固定分数与分组，比较框坐标的作用",f"""
    在 {link(8925)} 的 20 种局部输入内，每种分组与分数都有一对坐标选择。将实际坐标替换为公开基准中的随机坐标。生成框左上角各维在 [0, 1) 内，右下角在 [10, 11) 内。各图的两个 PR 版本共用一次取样，其他因素的张量摘要必须一致。

    {tab("分组|分数|有效|实际框|生成框|比值之比区间|方向|严格",pairs,"llrrrrll")}

    实际框和生成框两列是新旧耗时比。比值之比按图配对，先相除再汇总。下降表示生成框下优化相对更有利，能否加速仍要看生成框本身的区间。方向判为排除或不稳的行仅保留原始点估计。

    ### 从实际提议开始，第一次只换一项

    {tab("替换因素|原输入旧 µs|原输入新 µs|换后旧 µs|换后新 µs|换后保留",steps)}

    分组一行只打乱实际层级标签。原提议输入未通过全部核对，下表时间只作为原始记录。保留数取各轮图片中位数的均值。表内每列按图归纳，不能把两列时间直接相除重建配对比值。
    ""","NMS_CAP.md nms_cap_plan.py nms_cap_requests nms_cap_effects nms_cap_contrasts",kind="dense")


def full(b):
    if ready():
        cap(b)
        grid(b)
        matched(b)
        offsets(b)


def offsets(b):
    if not (TABLES/"nms_offset_counts.csv").exists():
        return
    from detectdoc import MODELS
    stats=rows("nms_offset_counts")
    obs=rows("nms_offset_replays")
    def aggregate(k):
        t,=[x for x in stats if x["origin"]==k and x["model"]=="all"]
        return t
    first=aggregate("original")
    fresh=aggregate("fresh")
    art=aggregate("synthetic")
    records=[]
    def enter(title,t):
        records.append((title,*(t[k] or "—" for k in ("recovered","changed","moved_sets","matched","tie",
                                                        "crossed","admitted_changed","final_changed"))))
    for m,name in MODELS.items():
        group=[x for x in stats if x["origin"]=="original" and x["model"]==m]
        if group:
            enter(name,group[0])
    enter("第一批合计",first)
    enter("新图提议",fresh)
    enter("合成对照",art)
    mismatched=sum(1-int(t["eligible"]) for t in obs)
    b.add("mechanism","nms-offset","只改变坐标，能复现保留集合的差异吗？",f"""
    事后复查 {link(8925)} 每次真实切换分支的输入。旧版按组各调用一次，新版给坐标加上与组号有关的偏移后只调用一次。**保留旧版的调用方式和排序，只加上新版的 FP32 坐标偏移**，比较结果是否与新版一致。另用相同的平移张量调用一次原生算子，核对新版。

    {tab("样本|回放|集合变|平移复现|两框|同分|跨线|截后变|末端变",records)}

    回放核对输入和历史输出摘要，{len(obs)} 次中有 {mismatched} 次无法匹配。集合变指新旧保留索引集合不同。平移复现只看这些差异里单改坐标就得到新版集合的次数。模型行统计受影响的实际调用，合成对照独立统计。

    **能否减到两个框。** 在分数降序中找首个保留状态不同的框，从同组且两版均保留的更早框中最多试 16 个。两框列要求同一原生核函数在平移前后复现保留状态的改变。同分只看这两个框。跨线以保存的浮点数为精确有理数重算交并比，检查其与 GPU 使用的阈值的大小关系是否改变。

    **差异传到哪一步。** 截后变比较截断后有序索引。末端变比较原计时实验中父版整模的最终输出和发布版。合成对照不进入整模。此次诊断不改变任何数值排除，也不能推断哪种检测结果更准确。
    ""","NMS_OFFSET.md nms_offset_counts nms_offset_replays nms_stock_exclusions nms_cap_arms",kind="dense")
    pairs=[t for t in obs if t["origin"]=="fresh" and t["eligible"]=="1" and t["matched"]=="1"]
    pairs.sort(key=lambda t:int(t["slot"]))
    if not pairs:
        return
    examples=[]
    for t in pairs[:8]:
        action=lambda k:"留" if t[k]=="1" else "删"
        examples.append((t["image_id"],t["n"],t["label"],fmt(t["offset"],3),fmt(t["before_iou"],8),
                         fmt(t["after_iou"],8),action("kept_old")+" → "+action("kept_new")))
    import json
    t=pairs[0]
    points=[]
    for who,k in (("原坐标","boxes"),("偏移后","moved_boxes")):
        for j,row in enumerate(json.loads(t[k])):
            points.append((who,("较早","较晚")[j],*(fmt(v,7) for v in row)))
    beyond=[z for z in obs if z["origin"]=="synthetic" and z["matched"]=="1" and z["cross"]=="0"]
    assert len(beyond)==2 and {z["image_id"] for z in beyond}=={"236426"}
    b.add("audit","nms-near","一个可以复核的两框判定",f"""
    查看提高提议上限后出现差异的第二批图，按抽样序号依次展示至多八个成功缩减的例子。保持候选的位置、标签和置信值。在同组内，较早保留的框可能淘汰较晚的框。对照只改变存储的 FP32 坐标，最后一列是直接调用相同 CUDA 实现得到的结果。

    {tab("图片编号|框数|层级|偏移量|原交并比|平移后|较晚框",examples,"rrrrrrl")}

    公式为交集面积除以并集面积。用两版储存的二进制坐标分别精确求值，再四舍五入展示。此处 NMS 的 0.7 门槛按 FP32 为 {fmt(t["native_threshold"],10)}。在数学上同组内平移不改变交并比，有限精度下平移再存储可能改变宽高和交集。

    ### 图像 {t["image_id"]} 的两次调用

    {tab("坐标|框|左|上|右|下",points,"llrrrr")}

    **另看合成对照。** 54 次差异中有 52 次跨线。另两次来自图 236426 的同一对框，分数设置不同。平移后的交并比精确算约 0.699999990485，算术每步舍入到 FP32 后为 0.699999988079，等于阈值，未触发严格大于。此计算核对了 CUDA 决定，不推断实际指令顺序。

    两框重放需复用完整输入的偏移量。以上只定位局部判定，不能评价整图的检测质量。
    ""","NMS_OFFSET.md CHECK_NMS.md nms_offset_replays nms_offset_counts nms_cap_images.csv",kind="dense")
