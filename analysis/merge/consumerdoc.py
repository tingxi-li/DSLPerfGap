"""End-to-end follow-through for all 17 eligible changes, including negative local screens."""
from book import TABLES,fmt,figure,rows,one,pct,tab
from lightdoc import ALGO
import coverage_figure

STUDIES={"original":"原 8 项","additional":"新增 8 项","rms":"另测 RMSNorm","complement":"新增 9 项","all":"全部 17 项"}
NAMES={"10441":"取最大值","103314":"前缀和","115013":"上三角掩码","32396":"对数概率",
       "4233":"四维转置","10891":"三维转置","125362":"深度卷积","51131":"PReLU","77098":"RMSNorm"}
MODELS={"10441":"两种解码器","103314":"两种解码器","115013":"两种解码器","32396":"两种解码器",
        "4233":"SSD 系列","10891":"SSD 系列","125362":"MobileNetV2","51131":"SRVGG","77098":"两种解码器"}
PANEL={"later":"后续组","framework":"Paddle"}


def ready():
    return (TABLES/"consumer_changes.csv").exists()


def pr(q):
    return f"[#{q['pr']}]({q['url']})"


def scope(tag,sample="all"):
    return one("consumer_groups",group=tag,sample=sample)


def coverage(b):
    if not ready():
        return
    u,v,w=scope("original"),scope("complement"),scope("all")
    assert (u["settings"],v["settings"],w["settings"])==("552","72","624")
    coverage_figure.chart()
    b.add("models","consumer-complete","局部测试没有报警的改动，模型会怎样？",f"""
    公开与本机原例均达标的 17 项改动全部接入带权重的模型。**最初 16 个局部补测中有回归的 8 项，{u["any_loss"]} 项至少在一个模型设置变慢。其余 9 项里也逐一实测，{v["any_loss"]} 项出现模型回归。** 这里说的局部结果均经复测确认。

    {figure(coverage_figure.FIG,"左侧分别是原有留出输入及首次出现的参数改动中的慢例数。中间每行含该 PR 的全部模型设置。右侧在各自的模型清单里均匀抽 1 或 4 个设置，计算至少含一项确认变慢的概率。")}

    模型以 ±1% 为界。两组分别有 552 和 72 个模型设置，不宜直接比较发生率。完整计算包括任务规定的最后一步，例如选词或检测头。不涉及在线服务。
    ""","CONSUMER_COVERAGE.md consumer_changes consumer_settings consumer_draws",kind="dense")


def complement(b):
    if not ready():
        return
    seq=sorted((t for t in rows("consumer_changes") if t["study"]!="original"),
               key=lambda q:(q["study"]=="rms",q["sample"]=="framework",int(q["pr"])))
    assert len(seq)==9
    def entry(t):
        p=t["pr"]
        return (pr(t),NAMES[p],MODELS[p],t["settings"],t["loss"],t["gain"],t["bounded"],t["unresolved"],
                int(t["invalid"])+int(t["unstable"]))
    v=scope("complement")
    b.add("models","consumer-new","九项原先未确认局部回归的模型实验",f"""
    按原来的筛查结果选入这 9 项。再测的单参数改动中，#77098 出现慢例，另外 8 项没有。对 #77098 只用自然对齐的全换结果。其余 8 项先固定模型和条件，再测全部 56 个设置。

    {tab("改动|替换|模型|总数|慢|快|界内|未定|排除",[entry(t) for t in seq],"lllrrrrrr")}

    72 个模型设置，{v["eligible"]} 个通过数值检查及旧版重复对照。区间全在 ±1% 内才是界内。数值失败或对照不稳记排除。跨设置有快也有慢的改动有 {v["both"]} 项。没有观测到回归不等于所有条件都安全。

    前四种语言任务接 TinyLlama 与 Qwen2.5。前缀和位于 Top-p 过滤，包含排序与掩码。上三角任务显式构建稠密掩码。RMSNorm 另用 TinyLlama 与 SmolLM2。

    两个转置使用 SSD 与 SSDLite 的评分头，不含候选框筛选。深度卷积覆盖分类器的 17 处调用。PReLU 覆盖四倍超分模型的 33 处调用。实际接入同一份历史算子，未运行各项目的整套旧发行版。
    ""","UNFLAGGED.md RMS_MODELS.md consumer_settings unflagged_sites.csv unflagged_weights.csv",kind="dense")


def scope_checks(b):
    if not (TABLES/"unflagged_changes.csv").is_file():
        return
    seq=sorted(rows("unflagged_changes"),key=lambda t:int(t["pr"]))
    def detail(t):
        def count(k):
            return t[k+"_loss"]+"/"+t[k+"_gain"]
        single=t["pr"] in ("10441","103314","115013","32396")
        return (pr(t),t["settings"],count("local_label"),"—" if single else count("first_label"),
                count("full_label"),t["full_band2_loss"],t["full_band5_loss"],t["full_joint_label_loss"])
    def total(k):
        return sum(int(x[k]) for x in seq)
    b.add("models","consumer-scopes","同一份模型输入，按调用范围复查",f"""
    新增 8 项的每一行都用相同文档或图像。先从模型里取实际输入，测相应的算子调用序列。再测从模型入口到任务输出的时间。对于执行多次的改动，另做只替换第一处的完整推理。

    {tab("改动|总数|局部慢/快|首处慢/快|全换慢/快|慢逾 2%|慢逾 5%|同时慢",[detail(t) for t in seq])}

    局部慢要求增时超过 20%，快要求至少 1.10 倍加速。首处和全换均用模型的 1% 界限。首处一栏的横线代表只调用一次。末三列使用全换。最右侧按全部 160 个对照收紧区间。

    在这些设置中，局部和全换方向相反的有 {total("local_flip")} 个。只换第一处与全换方向相反的有 {total("first_flip")} 个。两边都须确认且一快一慢。局部序列抽走了其他算子，不能把两列之差直接解释为某一项开销。

    这组实验单独选定，数值门槛、执行图和调用位置均有记录。#10441 首轮局部门槛用直接调用，这里用完整图回放。保留这项执行差异。
    ""","UNFLAGGED.md unflagged_changes unflagged_settings unflagged_effects unflagged_checks",kind="dense")


def opportunities(b):
    if not ready():
        return
    names={"original":"原 8 项","complement":"新增 9 项","all":"全部 17 项"}
    def entry(key,sample):
        t=scope(key,sample)
        return (names[key],PANEL.get(sample,"合计"),t["changes"],t["settings"],t["any_loss"],
                *(fmt(t[x]) for x in ("any_loss1","any_loss4","both4","rejected_draw4")))
    data=[entry(k,s) for k in names for s in (*PANEL,"all")]
    u=scope("original")
    assert int(u["any_loss"])==6
    b.add("models","consumer-counts","多测几种模型设置，会多看到多少回归？",f"""
    每项改动的模型清单有 4 至 120 个设置。测得越多，看到至少一次回归的机会通常越多。对每项改动都均匀抽同样数量的设置，不放回。原 8 项全测发现 6 项，**每项测 1 个设置只期望发现 {fmt(u["any_loss1"])} 项，测 4 个为 {fmt(u["any_loss4"])} 项。**

    {tab("范围|来源|改动|设置|全测慢|抽 1 慢|抽 4 慢|抽 4 两向|抽 4 有排除",data,"llrrrrrrr")}

    末四列是精确期望，单位为改动。两向要求抽中至少一次加速和一次变慢。有排除要求抽到至少一个数值检查未过或对照不稳的设置。没有先把这些项剔除。合计行和分组行不能相加。

    若清单有 N 项，其中 M 项确认变慢，抽 k 项全未命中的比例等于从 N−M 项选 k 项的组合数除以从 N 项选 k 项的组合数。各改动分别取补数，再相加。控制了测试次数，时间、覆盖的模型和输入分布仍有差异。
    ""","CONSUMER_COVERAGE.md consumer_groups consumer_draws check_consumer_coverage.py",kind="dense")


def warning(b):
    if not (TABLES/"consumer_warnings_policies.csv").exists():
        return
    for panel,title in PANEL.items():
        def get(policy,scope):
            return one("consumer_warnings_policies",sample=panel,group="all",exposure=scope,policy=policy)
        def entry(policy):
            t=get(policy,"full")
            return (ALGO[policy],*(fmt(t[k]) for k in ("all_stop_s","alarm","located","after_gate")),
                    fmt(get(policy,"one")["located"]),fmt(get(policy,"four")["located"]))
        a=get("uniform","full")
        b.add("decisions","consumer-warning-"+panel,f"{title}　模型变慢时，再测两次能从局部发现吗？",f"""
        {title}的 {a["changes"]} 项改动均做过模型实验，{fmt(a["positive"],0)} 项至少有一处确认变慢。在这些有模型回归的改动中，测完原来 16 项局部输入可定位 {fmt(a["held"],0)} 项，测完单参数改动可定位 {fmt(a["edited"],0)} 项，两套合并可定位 {fmt(a["either"],0)} 项。

        {tab("补测顺序|秒|报警|定位|再过门槛|限 1 个模型设置|限 4 个模型设置",[entry(k) for k in ALGO])}

        各策略先测全部原例，再测两个输入。首次报警即停。秒数是覆盖该组所有改动的额外成本。前三个计数均只考察有确认模型回归的改动。定位要求报警输入的局部回归通过独立确认。再过门槛还要求该轮原例仍然达标。

        各计数是三个实测进程的平均数，均匀随机也使用三次实测。末两列把定位数按统一模型预算下能抽中回归的概率加权。关联只到 PR 这一级。局部报警的输入与模型变慢的调用不必相同，不能据此归因。
        ""","CONSUMER_WARNINGS.md consumer_warnings_prs consumer_warnings_policies public_chain_jobs",kind="dense")
