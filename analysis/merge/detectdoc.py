"""A common pre-merge sample and disjoint image confirmations in seven detectors."""
from collections import Counter
from statistics import median

from book import TABLES, fmt, pct, rows, tab, yes
from nmsdoc import DESC, STATUS, link

MODELS = {"faster":"Faster R50", "mobile":"Faster 320","mask":"Mask R50",
          "retina":"RetinaNet","fcos":"FCOS","ssd":"SSD300","lite":"SSDLite"}
DUAL = ("faster","mobile","mask")
CONFIGS = {"default":"默认","low":"低分","limit":"调限"}
REASON = ("loss","gain","bounded","open","inactive","invalid","unstable")
CAPTION = "↑ 慢逾 1%，↓ 快逾 1%，≈ 区间在 ±1% 内，? 未定，· 无切换，× 数值未过，~ 重复基线不稳。"
RULES = {"uniform":"随机","extremes":"最小最大","boundary":"边界","path":"分支","site":"位置"}
COCO = "[COCO 2017 验证集](https://huggingface.co/datasets/detection-datasets/coco/tree/cf0b22332314a937e9dc8a1957b21725430bb41d/data)"


def fullrows():
    e = rows("nms_model_effects",scope="all",phase="full")
    pool = {(int(t["pr"]),t["model"],t["config"]):t for t in e if t["pr"] not in ("","0")}
    assert len(pool)==105
    return pool


def ready():
    return (TABLES/"nms_model_pricing.csv").is_file()


def mark(t):
    label = t["decision"]
    if label in ("invalid","unstable","inactive"):
        return STATUS[label]
    return pct(t["ratio"],1,unit=False)+STATUS[label]


def settings(b):
    calls = rows("nms_model_calls")
    assert len(calls)==1080
    data = []
    for model,m in MODELS.items():
        for phase in (("rpn","roi") if model in DUAL else ("head",)):
            small = []
            for cfg in CONFIGS:
                v = [x for x in calls if (x["model"],x["phase"],x["config"])==(model,phase,cfg)]
                assert len(v)==36
                counts = [int(t["n"]) for t in v]
                classes = [int(t["nclasses"]) for t in v]
                small.extend((f"{median(counts):,.0f}",fmt(median(classes),1)))
            data.append((m,{"rpn":"提议","roi":"分类","head":"分类"}[phase],*small))
    b.add("models","nms-sites","从公开的随机框走到真实检测器",f"""
    在 7 个 Torchvision 0.23 检测器中，用同一条历史的五组旧版和新版替换分类别 NMS。固定 COCO_V1 权重，批量 1，FP32。将 {COCO} 中带标注的 4,952 张图按带固定前缀的图像编号散列排序。预检用前三张，正式测量用接下来 36 张，每进程 12 张，模型与设置之间共用。

    {tab("模型|位置|默认框数|类|低分框数|类|调限框数|类",data,"llrrrrrr")}

    各列取 36 张图的中位数，框数取整。类指非空分组。前三个模型的第一次调用（提议）按特征层级分组，第二次（分类）才是目标类别。其余四个模型只有后一类调用。

    **改变候选集合。** 默认保留原配置。低分仅调低最终置信门槛，取原值十分之一和 0.001 的较小者。调限在此基础上把每层候选上限改成 4,000，SSD 系列改成每类 100。最终输出数上限和重叠率门槛保持不变。每个配置内比较 PR，配置之间不假定检测质量相同。

    同步墙钟覆盖缩放、骨干、检测头、后处理和等待。图片解码、上传、加载权重和输出核对不计时。旧实现经接口适配后嵌入当前模型。这里考查历史改动在这些输入上的效果。
    ""","NMS_MODELS.md nms_assets.csv nms_images.csv nms_model_images nms_model_calls",kind="dense")


def headline(b):
    if not ready():
        return
    lookup = fullrows()
    metrics = []
    counts = []
    for cfg,c in CONFIGS.items():
        for m,label in MODELS.items():
            metrics.append((c+" · "+label,*(mark(lookup[n,m,cfg]) for n in DESC)))
        v = [t for (n,m,k),t in lookup.items() if k==cfg]
        stat = Counter(t["decision"] for t in v)
        counts.append((c,*(stat[k] for k in REASON)))
    two=Counter(t["decision2"] for t in lookup.values())
    assert sum(two.values())==105 and not two["loss"] and not two["gain"]
    b.add("models","nms-forward","换掉检测器里的全部 NMS，前向相差多少？",f"""
    固定权重，在每个模型中将同一 PR 的所有位置换到新版，与其父提交比较。7 个检测器 × 3 套参数 × 5 次改动。每格是完整前向时间的相对变化（%）。{CAPTION}

    {tab("配置与模型|#1704|#3426|#4990|#8766|#8925",metrics)}

    {tab("每组 35 格|慢|快|限内|未定|无切换|数值|不稳",counts)}

    低分降低置信门槛，调限再改候选上限。共用 36 张图，后两轮各 12 张，每图 11 组配对。取两轮中位数均值，两轮和两份旧版均需过线。改用 ±2% 后，{two["bounded"]} 格限内，{two["open"]} 格未定，没有格子确认快慢。五项 PR 共享历史。
    ""","NMS_MODELS.md nms_revisions.csv nms_model_effects nms_model_summary",kind="dense")


def results(b):
    if ready():
        settings(b)
        headline(b)
        validity(b)
        separate(b)
        switches(b)
        groups(b)
        retina(b)
        ordering(b)
        allocation(b)
        budget(b)
        site_example(b)


def validity(b):
    data = []
    values = fullrows()
    for n in DESC:
        y = [t for (pr,m,c),t in values.items() if n==pr]
        assert len(y)==21
        data.append((link(n),*(sum(int(t[k])==36 for t in y)
                              for k in ("visible","same_set","exact","valid")),
                     sum(int(t["active"])==0 for t in y),
                     sum(int(t["nonpositive"])==0 for t in y),
                     sum(t["decision"]=="unstable" for t in y)))
    panel = []
    for cfg,title in CONFIGS.items():
        q = [v for (n,m,c),v in values.items() if c==cfg]
        for key,name in (("decision","1%"),("decision2","2%"),("final_only","仅末端")):
            count = Counter(t[key] for t in q)
            panel.append((title,name,*(count[k] for k in REASON)))
    keep = [v for v in values.values() if int(v["nonpositive"])==0]
    b.add("audit","nms-eligibility","最终框一样，中间筛选结果也一样吗？",f"""
    一格是一个检测器、一个候选配置和一项 PR，共 36 张图。两份父实现和新版都要过检查。每次计时前后核对模型最终输出、每次调用的框和分数、保留索引的顺序，并在原模型捕获的输入上单独核对。各模型均与发布版输出比较。

    {tab("每项 21 格|末端|同集合|全程|含单测|无切换|正宽高|不稳",data)}

    末端检查所有返回张量，含实例掩码。同集合单看中间保留的索引集合。全程还要求输入、索引次序及最终张量完全相同。含单测为正式口径。无切换按两轮确认中实际命中的请求数判定。列间有重叠，不能相加。无须把有同分候选的差异全部归因于同分。

    {tab("配置|判据|慢|快|限内|未定|无切换|数值|不稳",panel,"llrrrrrrr")}

    仅末端保持 ±1% 性能门槛，单独放宽数值检查作对照。另有 {len(keep)}/105 格的所有框宽高都严格为正，其中 {sum(t["decision"]=="loss" for t in keep)} 格确认变慢，{sum(t["decision"]=="gain" for t in keep)} 格确认变快。裁剪导致的零面积框只说明在检测器实发输入上的表现。
    ""","NMS_MODELS.md nms_model_effects nms_model_requests nms_model_arms",kind="dense")


def budget(b):
    tags = dict(pr="all",config="all")
    group = [t for t in rows("nms_model_pricing",**tags) if t["rule"] in RULES]
    assert len(group)==10
    pool = {(t["rule"],int(t["budget"])):t for t in group}
    comp = []
    for k in (2,4):
        for rule,title in RULES.items():
            t = pool[rule,k]
            comp.append((k,title,fmt(t["flagged"]),fmt(t["false_alarm"]),
                         fmt(t["mae_pp"]),fmt(float(t["total_timed_ms"])/1000,1)))
    info = group[0]
    for key in ("screen","usable","unresolved","losses","others"):
        assert len({t[key] for t in group})==1
    assert int(info["usable"])==sum(int(info[k]) for k in ("unresolved","losses","others"))
    b.add("testing","nms-budget","两次局部测试能预警新图上的整模损失吗？",f"""
    首轮取 12 张图，每个模型收集 12 或 24 个 NMS 输入。给定旧版整模中位耗时，抽取若干次局部调用，算平均增时乘以位置数再除以旧版整模时间。预测增加逾 1% 就报警。另两轮用 24 张不同的图验证实际结果。五种选择规则共享旧模型的轨迹，均不能访问确认轮。

    **共同分母。** 105 格中 {info["screen"]} 格有完整筛选输入和旧版，其中剔除无切换、数值失败和不稳后有 {info["usable"]} 格。真警以其中 {info["losses"]} 格确认变慢为分母，误警以 {info["others"]} 格变快或被限制在 ±1% 内为分母。另有 {info["unresolved"]} 格未定，只计入误差，不当作安全。

    {tab("次数|策略|真警数|误警数|绝对误差 pp|选测秒数",comp,"rlrrrr")}

    随机穷举所有等概率子集，给出期望数。最小最大按框数交替取两端。边界按到分派门槛或 64 框分块的距离。分支轮换覆盖首轮见过的路径对。位置平分预算，每处按框数取中部分位点。

    绝对误差是预测和确认点估计之间的平均绝对差，单位为百分点。秒数加总局部三臂计时，采集轨迹和旧版整模时间另计。这里只评估一条共享历史，不能据此认定某条规则适用所有 PR。
    ""","NMS_MODELS.md nms_model_budgets nms_model_pricing nms_model_effects",kind="dense")


def total_percentage(v):
    return fmt(100*float(v),1,signed=True)


def groups(b):
    past = rows("nms_model_effects")
    values = {(t["name"],t["model"],t["config"], t["scope"] if t["phase"]=="full" else t["phase"]+"-op"):t
              for t in past}
    assert len(values)==len(past)
    focus = []
    for n in DESC:
        for m in DUAL:
            def get(k):
                return values["p"+str(n),m,"default",k]
            both = get("all")
            valid = int(both["both_valid"])==36 and all(
                get(tag)["decision"] not in ("unstable","invalid") for tag in ("all","rpn","roi"))
            focus.append((link(n),MODELS[m],*(mark(get(k)) for k in ("rpn","roi","all")),
                          *(total_percentage(both[k+"_point"]) if valid else "—" for k in ("extra","residual"))))
    local = rows("nms_model_additive",sites=2)
    assert len(local)==3*3*5*24
    data = []
    for cfg,t in CONFIGS.items():
        usable = [x for x in local if x["config"]==cfg and yes(x,"valid")
                  and x["goal"] not in ("invalid","unstable","inactive")]
        def err(k):
            return fmt(median(float(x[k+"_error"]) for x in usable)) if usable else "—"
        data.append((t,len(usable),err("first"),err("sum")))
    b.add("models","nms-both","同一张图的两处调用能直接乘二吗？",f"""
    两阶段检测器默认配置。分别改提议网络、分类头和两处，均相对两处都旧。前三列是实测整模变化（%）。增量是已改提议后再加分类的变化。交互是两处改动的增时减去只改单处的两项增时。后两列在同一组内按全旧耗时归一，单位为百分点。

    {tab("PR|模型|提议|分类|两处|增量|交互",focus,"llrrrrr")}

    {CAPTION} 有数值失败或基线不稳的对照不展示增量。交互保留点估计，不能从点估计推出两个位置必然互相影响。

    {tab("两处均替换|图像对照数|首处乘二|逐处之和",data)}

    按确认轮同一张图的局部增时估计完整增时，以旧版整模时间归一。末两列是相对实测的绝对误差中位数（百分点）。只用整格证据有效、稳定且至少一次触发的配置和通过检查的图。图片重复用于不同改动。这是事后核算。
    ""","NMS_MODELS.md nms_model_effects nms_model_additive nms_model_requests",kind="dense")


def switches(b):
    values = fullrows()
    plans = []
    for c,cfg in CONFIGS.items():
        for m,label in MODELS.items():
            pool = [values[n,m,c] for n in (3426,4990,8925)]
            plans.append((cfg+" · "+label,*(str(t["active"]) for t in pool),
                          *(str(t["screen_active"]) for t in pool)))
    stats = []
    for n in (3426,4990,8925):
        cells = [t for (pr,m,c),t in values.items() if pr==n]
        absent = sum(not int(t["screen_active"]) and int(t["active"])>0 for t in cells)
        gone = sum(int(t["screen_active"])>0 and not int(t["active"]) for t in cells)
        stats.append((link(n),sum(int(t["active"])==0 for t in cells),
                      sum(0<int(t["active"])<24 for t in cells),
                      sum(int(t["active"])==24 for t in cells),absent,gone))
    b.add("models","nms-activation","分支覆盖到了多少张新图？",f"""
    对三次修改分派的 PR，统计至少一个位置真正切换路径的图片。左边三列是 24 张确认图，右边是 12 张筛选图。三列依次对应 {link(3426)}、{link(4990)} 和 {link(8925)}。一张图最多记一次。仅按执行记录统计，不依赖计时和判定。

    {tab("配置与模型|3426|4990|8925|初 3426|初 4990|初 8925",plans)}

    {tab("每项 21 格|从未切换|部分|全部|初无后有|初有后无",stats)}

    末表前三列把确认轮按触发图片数分成 0、1 至 23、24。后两列给出筛选轮与确认轮之间路径覆盖发生变化的格数。两轮样本量不同，不能由此推算部署中的切换概率。
    ""","NMS_MODELS.md nms_model_calls nms_model_effects nms_model_requests",kind="dense")


def separate(b):
    """The stricter mask is symmetric, so a mismatch is not always on the new arm."""
    pool={(t["pr"],t["config"]):t for t in rows("nms_stock_exclusions")}
    grouped=[]
    all_=pool["all","all"]
    assert int(all_["observations"])==3780
    def line(tag,t):
        return (tag,*(t[k] for k in ("observations","valid_pass","valid_parent_only","valid_merged_only",
                                     "valid_both","valid_copy_disagreement","valid_stock","hidden")))
    for p in DESC:
        grouped.append(line(link(p),pool[str(p),"all"]))
    grouped.append(line("总计",all_))
    panel=[]
    for k,title in (*CONFIGS.items(),("all","总计")):
        t=pool["all",k]
        assert int(t["valid_settings"])==sum(v["decision"]=="invalid" for (_,_,cfg),v in fullrows().items()
                                              if k in ("all",cfg))
        panel.append((title,*(t[q] for q in ("settings","final_settings","valid_settings","only_hidden_settings",
                                            "valid_images","hidden_images"))))
    b.add("audit","nms-reference","比较被排除，能直接归因于新版吗？",f"""
    **事后分解。** 对同一张图，把历史父版、重复的父版和合并版分别与当前检测器比较。要求各处输入、索引顺序、最终张量和局部重放都满足原验证规则。第一张表每行包含 7 个检测器 × 3 种设置 × 36 张图片。逐一核对原表中的全换比较，保留所有失败。

    {tab("PR|记录|均过|仅父失配|仅新失配|均失配|副本|原生|隐藏",grouped)}

    如果原检测器自身复测不一致，先记原生。其次，两份父版的通过状态不同记副本。余下按父版和合并版的通过状态分四类。隐藏指最终输出都相同，更严格检查仍淘汰的记录，它与其他列重叠。

    ### 失败集中在多少设置和图片上

    {tab("配置|总设置|末端淘汰|严格淘汰|额外淘汰|失败图片|隐藏图片",panel)}

    设置按 PR、检测器和配置计，一次失配就淘汰整个设置。图片按 COCO 编号去重。每个配置都复用这 36 张图片。末端只检查最终输出，额外淘汰按全部 36 张图原本都能通过末端检查的设置计。

    **解释限制。** 仅父版与参考不一致的记录有 {all_["valid_parent_only"]} 个，说明不能把所有淘汰归因于合并版。两边都失配也不能推出两边相同或不同。此表按历史版本对当前参考的一致性分组，不改变任何性能门槛。
    ""","NMS_ELIGIBILITY.md nms_stock_exclusions nms_stock_checks nms_model_arms",kind="dense")


def allocation(b):
    """Only the allocator's live bytes are observable here."""
    if not (TABLES/"nms_model_peaks.csv").is_file():
        return
    from book import one
    def show(t,k):
        return fmt(float(t[k])/2**20,2)
    def read_case(base,model,setting,n):
        def fields(phase):
            return one(base+"_peaks",model=model,config=setting,phase=phase,pr=n)
        first,full=fields("rpn"),fields("full")
        def time(t):
            return pct(t["ratio"],2) if t["memory"] in ("identical","higher","lower","mixed") else "排除"
        return ("#"+str(n),time(first),show(first,"median_old"),show(first,"median_new"),
                time(full),show(full,"median_old"),full["different"])
    lengths=[]
    for model,label in (("faster","Faster"),("mask","Mask")):
        for n in (3426,4990):
            lengths.append((label,*read_case("nms_model",model,"default",n)))
    lengths.append(("Faster¹",*read_case("nms_model","faster","limit",8925)))
    refs="NMS_PEAK.md nms_model_peaks nms_model_peak_pairs nms_model_observations"
    follow=""
    if (TABLES/"nms_cap_peaks.csv").exists():
        lengths.append(("Faster²",*read_case("nms_cap","faster","4000",8925)))
        follow="² 再用 36 张新图，只提高框数上限。"
        refs+=" nms_cap_peaks"
    views=[]
    pairs=rows("nms_model_peak_pairs")
    assert len(pairs)==105
    for num in DESC:
        all_rows=[v for v in pairs if int(v["pr"])==num]
        assert len(all_rows)==21
        views.append((link(num),*(sum(int(v[k]) for v in all_rows) for k in
                                  ("usable","local_only","both","full_only","neither"))))
    b.add("models","nms-peak","一次调用少分配显存，整模峰值也会降吗？",f"""
    两个 R50 模型默认各有约 4,500 至 4,900 个提议框。{link(3426)} 从单次处理转到逐组调用。{link(4990)} 把门槛从 1,000 框改为 5,000 框，同样的输入又回到单次处理。分别与各自的父提交配对。

    {tab("模型|改动|局部耗时|旧峰值|新峰值|整模耗时|整模旧峰|变化图数",lengths,"llrrrrrr")}

    局部只看第一次提议调用，整模为两处全换。耗时列是相对变化。峰值为各自 36 张图新增活跃分配的中位数（MiB），末列为整模新旧峰值不等的图数。¹ 调限且降低分数门槛。{follow}

    ### 回到第一批七个模型，各有三种配置

    {tab("每项 21 格|可比|仅局部变|两者变|仅整体变|都未变",views)}

    限定至少一个位置触发改动，通过数值和耗时对照，且两份旧版峰值在每张图上完全相同。只要一张图有差异就计为变。完整前向的最高值可能出现在别处。各位置的峰值不能直接相加。

    **事后分析。** 单独调用时先同步，清零峰值统计，再从结束时的最高活跃分配扣去起始值。只覆盖 PyTorch CUDA 分配器可见的增量。没有统计常驻权重、空闲保留池或设备总占用，也不能据此确定部署的容量上限。
    """,refs,kind="dense")


def retina(b):
    if not (TABLES/"nms_model_contrasts.csv").is_file():
        return
    detail=[]
    checks=[]
    sel=dict(model="retina",pr=1704)
    costs=rows("nms_model_effects",**sel)
    for cfg,cap in (("low","1,000"),("limit","4,000")):
        op,=[t for t in costs if t["config"]==cfg and t["scope"]=="site"]
        full,=[t for t in costs if t["config"]==cfg and t["scope"]=="all"]
        req=rows("nms_model_requests",config=cfg,**sel)
        obs=[int(t["n"]) for t in req if t["phase"]=="head"]
        assert len(obs)==36 and int(op["valid"])==int(full["valid"])==36
        detail.append((cap,f"{min(obs):,} 至 {max(obs):,}",pct(op["ratio"]),fmt(op["delta"],1,signed=True),
                       fmt(100*float(op["old_us"])/float(full["old_us"]))+"%",pct(full["ratio"]),
                       fmt(full["delta"],1,signed=True)))
    assert yes(full,"strict_gain")
    obs=rows("nms_model_contrasts",change="limit",**sel)
    title={"relative":"局部相对 pp","absolute":"局部增时 µs","scaled":"归一估计 pp","full":"实测整模 pp"}
    for t in obs:
        assert t["state"]=="eligible"
        def rg(left,right):
            return fmt(t[left],2,signed=True)+" 至 "+fmt(t[right],2,signed=True)
        checks.append((title[t["metric"]],fmt(t["point"],2,signed=True),
                       rg("lo","hi"),rg("joint_lo","joint_hi"),t["npos"],t["nneg"]))
    fcos={t["metric"]:t for t in rows("nms_model_contrasts",model="fcos",pr=1704,change="limit")}
    f={(t["config"],t["scope"]):t for t in rows("nms_model_effects",model="fcos",pr=1704)}
    assert fcos["relative"]["npos"]==fcos["full"]["nneg"]=="24"
    assert fcos["relative"]["robust"]=="1" and fcos["full"]["over1"]=="-1"
    assert all(t["valid"]=="36" for t in f.values()) and yes(f["limit","all"],"strict_gain")
    b.add("models","nms-retina","局部降幅缩小，整模反而省得更多",f"""
    {link(1704)} 在 RetinaNet R50 v2 只有一处调用。固定 0.001 置信门槛、同一批图和权重。每个特征层的候选上限从 1,000 提到 4,000。两种配置各有 36 张图在旧版、重复旧版和新版上精确通过中间与末端检查。

    {tab("每层上限|实发框数范围|局部|增时 µs|时间比|整模|增时 µs",detail,"rlrrrrr")}

    时间比是旧版局部单测耗时与旧版完整前向耗时之比。两者分开计时，不能把这个比值当作轨迹实测占比。两配置的模型输出可以不同。上表的节省都相对本行的旧实现，不能推断提高上限会加快整模。

    **逐图做差。** 在每张确认图上取上限 4,000 的 PR 效果减去 1,000 的效果。增时为新版减旧版，负值表示更多节省。归一估计先将每个配置的局部增时除以该配置旧版整模时间。pp 是百分点。与先汇总再相减会略有差异。

    {tab("变化量|配对估计|分轮包络|联合检查|正|负",checks,"lrrrrr")}

    分轮取两轮中位数的均值及四种旧版组合的区间包络。联合检查在 24 张图中取第 3 和第 22 位，覆盖 70 对配置 × 4 个指标 × 4 种旧版组合 × 两端。末两列按原旧版计图。

    **FCOS 上也看到这一排序。** 局部从 {pct(f["low","site"]["ratio"])} 到 {pct(f["limit","site"]["ratio"])}，整模从 {pct(f["low","all"]["ratio"])} 到 {pct(f["limit","all"]["ratio"])}。24 张确认图逐张均如此。两个模型共享 PR 和图片。本页的事后分析比较收益大小，两个配置里优化方向一致。
    ""","NMS_SENSITIVITY.md nms_model_contrasts nms_model_differences nms_model_effects nms_model_requests",kind="dense")


def ordering(b):
    if not (TABLES/"nms_model_direction.csv").is_file():
        return
    records=rows("nms_model_contrasts",metric="full")
    prediction=rows("nms_model_direction")
    assert len(records)==70 and len(prediction)==630
    tally=[]
    for c,label in (("score","置信门槛"),("limit","候选上限")):
        group=[t for t in records if t["change"]==c]
        assert len(group)==35
        counts=Counter(t["state"] for t in group)
        tally.append((label,*(counts[k] for k in ("invalid","unstable","aa_shift","inactive","eligible")),
                      *(sum(x[k] in ("-1","1") for x in group) for k in ("robust","over1"))))
    summary=[]
    for tag,name in (("separate","分轮"),("robust","加联合检查"),("over1","另需逾 1 pp")):
        for metric,title in (("relative","局部相对"),("absolute","局部增时"),("scaled","归一估计")):
            tests=[x for x in prediction if x["gate"]==tag and x["metric"]==metric]
            v=Counter(t["label"] for t in tests)
            outcomes=[v[k] for k in ("correct","wrong","abstain")]
            summary.append((name,title,sum(outcomes),*outcomes,v["open"]))
    b.add("testing","nms-ranking","哪种局部指标能排对整模收益的大小？",f"""
    对每个 PR 和模型，比较两对仅改变一个参数的配置。先在同一张图上算每个配置的新版相对旧版的整模耗时变化，再比较这两个变化。研究 PR 更适合哪种输入。正负两种结果都计入。

    {tab("每项 35 对|数值|不稳|漂移|无切换|可用|定向|逾 1 pp",tally)}

    两端任何一个位置数值或重复基线检查失败就剔除。漂移指两配置的整模重复基线比在任一确认轮的配对差中位数偏离零至少 1 个百分点。无切换指两端的确认轮均无切换。定向要求两轮和合并后的联合检查都同向。

    {tab("确认条件|首轮选择依据|已定向|排对|排错|弃权|未定",summary,"llrrrrr")}

    首轮在 12 张图上按差值的中位数排序，换旧版分母后方向不一致或为零就弃权。相对变化按局部旧版时长加权。增时用各处微秒差之和。归一再除以各自的旧整模时间。用另 24 张图验证。未定只计可用但未过该条件的对照。

    这是观察到 RetinaNet 现象后的探索。多个对照共享实现和图片，表中次数不代表可推广的预测准确率。
    ""","NMS_SENSITIVITY.md nms_model_direction nms_model_contrasts nms_model_differences",kind="dense")


def site_example(b):
    cfg=dict(pr=3426,config="low",model="faster")
    screen=rows("nms_model_requests",run=0,scope="site",**cfg)
    calls={t["slot"]+":"+t["phase"]:t for t in screen}
    assert len(calls)==len(screen)==24
    def title(k):
        row=calls[k]
        return ("提议" if row["phase"]=="rpn" else "分类")+" "+f'{int(row["n"]):,}'+(" *" if yes(row,"active") else "")
    budget=rows("nms_model_budgets",budget=2,**cfg)
    evidence=[]
    for t in budget:
        if t["selected"]:
            a,z=t["selected"].split("|")
            evidence.append((RULES[t["rule"]],title(a),title(z),fmt(t["predicted_pp"],3),
                             fmt(t["mae_pp"],3),fmt(float(t["timed_us"])/1000,1)))
    changes=[]
    for code in ("default","low"):
        r=rows("nms_model_effects",model="faster",config=code,pr=3426,phase="full")
        for tag,name in (("rpn","仅提议"),("roi","仅分类"),("all","全部")):
            v,=[q for q in r if q["scope"]==tag]
            assert v["valid"]=="36"
            changes.append((CONFIGS[code],name,v["active"],pct(v["ratio"]),pct(v["lo"]),pct(v["hi"]),
                            STATUS[v["decision"]]))
    low_total=fullrows()[3426,"faster","low"]
    check=[t for t in rows("nms_model_requests",**cfg) if t["run"]!="0"]
    full={v["slot"]:v for v in check if v["scope"]=="all"}
    second=[v for v in check if v["phase"]=="roi"]
    assert len(second)==len(full)==24
    info=[]
    for active in (False,True):
        cases=[v for v in second if yes(v,"active")==active]
        count=len(cases)
        n=[int(q["n"]) for q in cases]
        y=median(float(full[v["slot"]]["ratio"]) for v in cases)
        info.append(f'{count} 张（{min(n):,} 到 {max(n):,} 框）为 {pct(y)}')
    b.add("testing","nms-sample","两次最接近门槛的调用都没切换分支",f"""
    Faster R‑CNN R50 v2 中的 {link(3426)} 在多于 1,000 个框时逐类执行。默认与低分仅相差最终置信门槛，从 0.05 降为 0.001。两处都旧作对照。下表的改变次数按 24 张确认图中实际切换的图数算。

    {tab("设置|替换范围|切换图数|前向变化|下界|上界|判定",changes,"llrrrrr")}

    {CAPTION} 低分组只改提议耗时仍约多 1%。分类调用没有切换的 {info[0]}，有切换的 {info[1]}。这两项按两处全换的逐图变化合并取中位数，条件分组只用于解释区间宽度。

    {tab("选择策略|首轮调用一|首轮调用二|预报 %|绝对误差 pp|成本 ms",evidence,"lllrrr")}

    在首轮的 12 张图中各挑两次调用。数字是实际框数，星号代表确实切换。低分整模的实测增时为 {pct(low_total["ratio"])}。分支和两端规则虽能报警，但都只测到没有切换的分类调用。按位置取中间输入时，两处都切换。不能把能报警等同于能估计损失大小。
    ""","NMS_MODELS.md nms_model_budgets nms_model_requests nms_model_effects",kind="dense")
