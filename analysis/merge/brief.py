"""A short, self-contained paper briefing with the same traceable data as the audit volume."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from book import Book, ROOT, TABLES, TOGETHER, IBM, figure, fmt, link, one, pct, rows, tab, yes
from typeset import render
from kvdoc import mixed_case
from sitedoc import full
from changes import P, path as upstream
import figures
import briefmore
import prefixdoc
import lightdoc
import publisheddoc
import latergriddoc
import interventiondoc
import detectdoc
import capdoc
import heapdoc
import deploymentbudgetdoc
import rankdoc
import longdoc
import trafficdoc
import frameworkdoc
import suitedoc
import alertdoc
import retentiondoc
import widthdoc
import augmentdoc
import scoredoc
import lanedoc
import recurrencedoc

MD=ROOT/"analysis/merge_brief_zh.md"
PDF=ROOT/"work/merge-brief.pdf"


def start(b):
    t=one("counts",subset="released")
    assert (t["attempted"],t["admitted"],t["harms"],t["n_held"],t["n_harm_held"])==("60","50","6","477","11")
    gate=rows("group_mechanism_gates",phase="published")
    assert len(gate)==3 and all(yes(s,"pass_gate") for s in gate)
    first,all_sites=(full("resnet",288,1,k) for k in ("first","all"))
    from opening import scope_line
    line,refs=scope_line()
    lead=line or '60 项公开任务中，50 项达到研究设定的开发门槛，6 项在其他输入上确认回归。换回原始 Git 代码，5 项在同一输入上复现。另从 FlagGems 历史取得 20 项通过门槛的改动，确认 2 项。'
    b.add("start","brief","一次通过性能测试的改动，值得合并吗？",f"""
    **A100 实测。** {lead}

    {figure(alertdoc.plot() if alertdoc.ready() else figures.cover(),alertdoc.caption() if alertdoc.ready() else "图示 A、B 两批中的 8 项回归。横轴为新耗时除以旧耗时。每个 PR 取确认最强的输入，按两轮下界中较小者排序，画出两轮点估计中较小者。实线为持平，虚线为慢 20%。")}

    [Liger-Kernel #1112](https://github.com/linkedin/Liger-Kernel/pull/1112) 改写了 GroupNorm。重放七组公开测试，三轮均约 1.26×。在 ResNet-50 上，只替换第一处，前向耗时增加 **{fmt(100*(float(first["ratio"])-1))}%**。替换全部 53 处，耗时却减少 **{fmt(100*(1-float(all_sites["ratio"])))}%**。两次均用相同的提取实现、全旧基线和单张 288 × 288 图像。

    **合并前应补测实际执行路径，并在目标模型上核对计划替换的全部位置。**
    ""","counts transport_prs group_mechanism_gates model_baselines"+refs,kind="cover")


def method(b):
    original=rows("original_prs")
    assert len(original)==34 and len(rows("original_prs",complete_pilot=1))==32
    labels=[]
    for k,label in (("pilot","A　旧试点保留"),("short","A　此前短列表"),("new","A　新增"),
                    ("released","A　合计"),("history","B　FlagGems")):
        r=one("counts",subset=k)
        labels.append((label,r["attempted"],r["complete"],r["admitted"],r["harms"],
                       r["n_harm_held"]+" / "+r["n_held"],r["repeat_harm"]+" / "+r["repeat"]))
    b.add("changes","changes","RQ1　换一个输入，收益还在吗？",f"""
    研究单位为一次上游代码改动。在同一硬件和软件栈上，比较修改前后的 GPU 推理实现。一次通过指在指定数值容差下验证正确性，且开发输入上测得加速比至少 1.10×。这一门槛是为了重放维护者可能作出的决定。仅凭合并记录无法知道项目是否执行过同样的检查。

    {tab("样本|尝试|可比|放行|回归|回归输入 / 留出|三轮均放行时",labels)}

    末列为确认回归的 PR 数除以三轮都满足开发门槛的 PR 数。若同一 PR 有四个回归输入，在 PR 列仍只计一项。A 的合计包含前面三行。

    ### 固定评价规则，分开筛查和确认

    令 r 为新旧耗时比，越小越快。每轮先算配对比值再取中位数。第 0 轮用开发输入作决定，再用其他输入补测，r > 1.20 时报警。完整复测所有留出输入，包括未报警的输入。在两个新进程中，同一输入的 95% 配对区间下界都超过 1.20 才算**确认回归**。区间描述给定输入下的时序波动。

    ### 32 个原试点与新样本的关系

    [公开任务库]({IBM}) 的 160 个任务中，按架构、推理适用性、历史比较对象与 PR 去重等条件保留 60 项。原试点完成 32 项，9 项超出推理范围，6 项缺少合适历史对照。保留的 17 项重测后，开发决定 17/17 一致，85 个原留出输入的回归判断全部一致。另有两次未完成尝试始终单列。

    **独立性。** A 的 4 个新增回归来自 35 项新改动。另两项是已知案例。B 来自独立仓库历史，两项均为跨轴归约。不能把同一代码家族、输入数量和重复计时当作独立样本量。
    ""","COHORT.md BRIDGE.md HISTORY.md frame.csv original_prs original_matched counts stats.py")


def sources(b):
    cases=rows("transport_prs")
    table=[]
    for x in cases:
        pr=x["pr"]
        t=one("prs",id=x["id"],study="cohort")
        table.append((upstream(t),P[pr][0],x["n"],fmt(1/float(x["git"]))+"×",
                      x["selected_git_loss"]+" / "+x["signals"],"保留" if yes(x,"joint_path") else "未保留"))
    assert sum(int(z["joint_path"]) for z in cases)==3
    s=rows("transport_cases",signal=1)
    assert len(s)==11 and all(yes(t,"task_loss") for t in s) and sum(yes(t,"git_loss") for t in s)==8
    b.add("changes","evidence","用原始代码能复现多少，作者报告过什么？",f"""
    对 A 的全部六个回归逐一取得合并提交和第一父提交。在相同的 71 个输入上交错测量提取版前后、Git 版前后和重复的 Git 旧版。六项在两种来源上都达到开发门槛。公开任务的 11 个回归输入全部在提取版重现，换回 Git 实现后还剩 **8 个，涉及 5 项改动**。

    {tab("原始 PR|操作|输入|Git 加速|复现 / 原回归|同值复现",table,"llrrrl")}

    “同值复现”还要求开发输入和至少一个复现输入的两端按来源逐值相同。#2752 的回归输入与 #13321 的开发输入不满足此条件。#6818 在 Git 发布式构建上没有复现。算子模型、调用接口或同步方式的改变足以影响对回归的判断。

    ### 正文出现前后数值，证据会更强吗？

    A 新增的 35 项中，20 项在 PR 正文可读到前后性能数字，其中 17 项达到研究门槛，3 项回归。进一步要求含算子层数字，14 项中 11 项达到门槛，只有 1 项回归。B 的两项回归在正文中均未找到可比数字。缺失数字可能来自外链、截图或披露不足。

    > **推断边界**　这里只对已发现回归的六项换回 Git，无法据此推断提取过程漏掉多少回归。正文数据可能在合并后编辑。本文区分已合并、报告过性能、CI 有记录和本次重放达标。
    ""","EVIDENCE.md TRANSPORT.md evidence_counts transport_cases transport_prs transport_bounds")


def mechanisms(b):
    def point(k,arm):
        return one("group_factorial",per_group=4,prep="evict",length=k,arm=arm,baseline="old")
    cases=[]
    for n in (2047,2048,2049,4095,4096,4097):
        u=point(n,"new")
        cases.append((n,f'{int(u["block"]):,}',fmt(u["old_us"],1),fmt(u["new_us"],1),
                    fmt(u["ratio"],3),fmt(point(n,"new_small")["new_us"],1),fmt(point(n,"both")["new_us"],1)))
    g=rows("group_factorial",prep="evict",baseline="old")
    harms=lambda arm:sum(yes(q,"harmed") for q in g if q["arm"]==arm)
    assert (harms("new"),harms("both"))==(27,0)
    b.add("mechanism","mechanism","RQ2　跨过分块边界，为什么会慢六倍？",f"""
    {link("Liger",1112,"Liger-Kernel #1112")} 的公开测试把总通道数从 32 增至 2,048。每组固定 4 个通道，每通道长度 512，因而每组的元素数一直是 2,048。我们固定批量 16 和 12 个组，围绕 20 个中心点改变通道长度 H，记录相邻两侧。以下是每组 4 个通道的两个边界。

    {tab("H|默认块|旧 µs|新 µs|新 / 旧|固定小块 µs|固定 W、C µs",cases)}

    新旧均按组大小 W 向上取到二的幂作为分块，在此范围尚未触顶。H 增一，**每组多 4 个元素**。前 3 行的小块为 8,192，后 3 行为 16,384。最后一列改为在编译时给定组大小 W 与组内通道数 C。所有干预均在同一输入上配对。

    ### 在同一输入上改变分块和尺寸信息

    **2,048 → 2,049。** 新版默认耗时从 23.6 增至 229.4 µs，改回小块后只需 31.7 µs。切换分块可以解释大部分开销。

    **4,096 → 4,097。** 改回小块仍需 429.1 µs。把 W 与 C 同时设为编译期常量后降至 32.8 µs。只给出除数 H，虽然生成代码中对应的整数除法消失，仍需 396.3 µs。4,095 和 4,096 的默认块一样，耗时却相差约六倍。

    60 个定向配置有 27 个确认回归，改为同时特化两个尺寸后为 0 个。计时前扫过 256 MiB。结果描述已预热调用，不能直接支持为任意尺寸无限制地生成专用代码。
    ""","GROUP.md group_mechanism_gates group_edges group_factorial group_mechanism_checks")
    items=[]
    for k,h in ((0,8),(0,16),(1,8),(1,16)):
        a=mixed_case(k,h)
        z=mixed_case(k,h,1)
        empty=mixed_case(k,h,arm="force_old")
        view=mixed_case(k,h,arm="hybrid")
        assert yes(a,"harm20") and yes(z,"gain10")
        items.append(("甲" if k==0 else "乙",h,fmt(a["ratio"],3),fmt(z["ratio"],3),
                      fmt(empty["delta"],2,signed=True),fmt(mixed_case(k,h,arm="value")["ratio"],3),
                      fmt(view["ratio"],3)))
    b.add("mechanism","attention","多一个 token 改变了谁的执行路径？",f"""
    {link("vLLM",16828)} 更换了分页注意力的读写路径。固定三条序列的最终长度与页映射，把查询长度从 (1, 1, 1) 改为 (1, 1, 2)。第三条序列少预存一个 token，随后多处理一个查询。各组只改变这一步的工作，重叠位置的数据相同。

    {tab("序列|Q 头|1 个 token|2 个 token|空启动 µs|旧版改 V|新版复原 V",items)}

    甲为 (1328, 18, 463)，乙为 (523, 37, 2011)。BF16、2 个 KV 头、头宽 128、页长 32，计时包含写入和读取。以同一请求的旧版为分母。最后两列都是单 token，每次仅切换 V 的布局。表中空启动增量单独比较旧版的两种分派。

    ### 让分支启动，也让它真的工作

    乙、16 个查询头时，旧版从 171.52 增至 3,171.33 µs，新版约为 369 µs。旧版遇到多 token 才进入预填充计算。只提高长度上界让它空跑，各项仅增加 3–4 µs。实际新增的计算路径能解释方向反转，额外的启动成本解释不了它。

    ### 在两侧各动一次 V 布局

    对单 token 输入，旧算法仅改用新 V，耗时超过两倍。保持新算法和新 K，恢复旧 V 后耗时比回到 0.96–0.97。只看写入无法复现。数据支持读取对布局敏感，无法从耗时推算硬件缓存命中率。

    > 三轮 96 次原版和合并版写后读的 FP32 参考比较均通过相对 L2 ≤ 0.005。若收紧到 0.002，有 86 次超出，16 项条件均无法判定。真实模型的 FP16 复核另报。
    ""","CACHE.md LAYOUT.md kv_mixed_summary kv_mixed_checks kv_git.py")


def inputs(b):
    pattern=(("real","真实"),("shuffle","随机置换"),("sort","排序"),("relabel","同步重排权重与编号"),
             ("one","固定一行"),("hot64","64 个热行"),("uniform","均匀抽样"),("distinct","全部不同"))
    data=[]
    for k,name in pattern:
        v=one("lookup_summary",pr=4579,model="tiny",length=2048,phase="lookup",prep="evict",arm="new",pattern=k)
        data.append([name,fmt(v["old_us"],3),fmt(v["new_us"],3),fmt(v["ratio"],3)])
    cmp=rows("index_effect",pr=1046)+rows("index_effect",pr=4579)
    assert len(cmp)==168 and not any(int(x["both_x10"]) for x in cmp)
    assert sum(1/1.1<=float(x["both_lo"])<=float(x["both_hi"])<=1.1 for x in cmp)==137
    b.add("mechanism","distribution","输入改变绝对延迟，也改变优化效果吗？",f"""
    把两个 FlagGems 的索引改动接入预训练语言模型的词嵌入层。固定模型、权重和索引个数，分别改变访问顺序、重复程度和访问的行集合。下表是 {link("FG",4579,"#4579")} 在 TinyLlama 上读取 2,048 个 token 的结果。FP16 词表有 32,000 行，每行 2,048 个元素。

    {tab("索引分布|旧 µs|新 µs|新 / 旧",data)}

    **检验交互作用。** 同一条请求内，先算各分布下的新旧耗时比，再除以真实输入下的新旧耗时比。若两版都变慢 31.25%，这个交互比仍为 1。随机置换保留索引频次，排序也保留频次，同步重排编号与权重还保留了逐元素输出。单纯换成均匀随机会一起改变访问的行与频次。

    ### 先确定能排除多大的变化

    两项改动、两个模型、三个长度、两种缓存准备、七种相对真实输入的变换，共 168 个比较。以 1/1.10 到 1.10 为交互比范围，**137 项区间完全在内，31 项跨界，没有一项确认超界**。区间覆盖两轮确认和重复旧基线。该交互分析在部分数据可见后设计。

    **模型复核。** 连同重复旧版和原生参照，7,776 项输出检查均完全相等。12 个整模设置均只替换一处，每条确认请求相对两份旧基线的变化都在 ±0.41% 以内。这一结论限于所测词表与图回放。
    ""","DISTRIBUTION.md INDEX.md lookup_summary lookup_selection index_effect model_baselines")


def models(b):
    sc=one("transfer_summary",pr=29512)
    assert sc["eligible"]=="28" and sc["diluted_gain"]=="25"
    table=[]
    for k,n in ((1,1),(16,1),(64,1),(1,128),(1,512),(1,2048)):
        cond=dict(pr=29512,model="q25_3",path="decode" if n==1 else "prefill",batch=k,tokens=n)
        x=one("transfer_settings",**cond)
        q=one("lm_scope_summary",phase="module",arm="new",**cond)
        table.append(("解码 B"+str(k) if n==1 else "预填充 "+str(n),
                      fmt(float(x["model_old_us"])/1000),pct(x["local_ratio"]),pct(q["ratio"]),
                      pct(x["one_ratio"]),pct(x["full_ratio"])))
    hist=rows("historical_decisions",model="qwen",site="swiglu",phase="replay_evict",tokens=8192,
              tolerance="protocol",gate="1.1")
    assert len(hist)==2
    b.add("models","models","RQ3　局部加速去了哪里？",f"""
    [Together 的前向评估]({TOGETHER})提示我们检验调用环境。把模型的一次前向分成多个观察层次，在同一层次内配对新旧版本。计时 CUDA 图回放，不包含权重加载、排队或网络服务。对整模采用 ±1% 的实际差异带，不能直接套用算子门槛。

    ### 效应稀释　从激活到完整模型

    先导的单点选型实验为不同请求选择最快的有效实现。Qwen2.5‑0.5B、8,192 个 token 时，两轮激活耗时分别变化 {pct(1/float(hist[0]["gain"]))} 和 {pct(1/float(hist[1]["gain"]))}，留出文档上的整模变化为 {pct(hist[0]["relative"],3)}、{pct(hist[1]["relative"],3)}。这是早期未锁频的实现选择结果，以下单独考察一次真实改动。

    ### 相同 PR 从一处扩大到全部 36 处

    {link("vLLM",29512)} 改变了门控激活的加载方式。在 Qwen2.5‑3B 的第 19 层取得真实激活，测该算子、所在 MLP、仅替换这一处的整模和替换全部 36 处的整模。解码保留 128 个历史 token，预填充批量为 1。

    {tab("请求|旧模 ms|激活|MLP|单处整模|全换整模",table)}

    将这项提取实现扩至五个模型，30 种设置中两种旧基线不稳定。其余 28 种里，26 种确认局部加速，25 种单处整模在 ±1% 内。全部替换后有 7 种确认收益累积，16 种仍处于带内。每项的全换结果都与同样拼接权重的旧版输出完全相等。
    ""","BRIDGE.md historical_decisions LM.md lm_scope_summary transfer_summary transfer_settings fidelity")

    projection=[]
    for n in (1,2,128):
        u=one("git_attention_projection",model="q25_3",length=2048,chunk=n,arm="new")
        projection.append((n,fmt(u["old_ms"]),pct(u["first"]),pct(u["half"]),pct(u["even"]),pct(u["full_ratio"])))
    only=one("transfer_settings",pr=16828,model="q25_3",study="kv_history",length=2048,chunk=1)
    assert only["one"]=="unresolved" and only["full"]=="slower"
    valid=rows("model_baselines",study="kv_history",primary=1)
    assert [sum(t["every"]==s for t in valid) for s in ("slower","faster","invalid")]==[12,11,1]
    b.add("models","accumulation","效应累积　同一请求从一层改到三十六层",f"""
    固定 Qwen2.5‑3B 的总长度为 2,048，改动 {link("vLLM",16828)} 的历史后端和缓存写入。先在原生实现上构造前缀，再计时最后 1、2 或 128 个 token 的前向。固定最终位置及实际文档。使用 FP16、批量 1。每条曲线均相对自己对应的全旧基线。

    {figure(figures.attention_prefix(),"从前到后逐步替换。标记为实际测量，连线只帮助定位。未测试的位置没有计入统计。")}

    {tab("后缀|旧整模 ms|首层|前 18 层|交替 18 层|全部",projection)}

    **只测一层不能判定单 token 的损失是否超过 1%。** 两轮、两份父版的区间外界为 {pct(only["one_lo"])} 到 {pct(only["one_hi"])}。全部替换后确认慢 47.22%。两个 token 则确认加速。结果只适用于指定的历史 Triton 后端。

    ### 四个模型、两种长度和三种后缀

    单 token 的 8 个设置全部变慢。两个 token 的 7 个有效设置全部加速，另一个旧版输出超出容差，予以保留并排除。128 个 token 的 8 个设置有 4 个变慢、4 个变快。独立复核提取实现，与 Git 版在 23 个有效设置上给出相同方向。它们都来自同一个 PR。
    ""","CACHE.md kv_fidelity git_attention_projection model_baselines fidelity transfer_settings")
    flips=rows("model_reversals",op="gn",model="resnet",arm="first",flip_every=1)
    assert len(flips)==3
    table=[]
    for n,k in ((224,1),(224,16),(288,1),(288,16)):
        x=[full("resnet",n,k,key) for key in ("first","last","quarter","half","all")]
        table.append((n,k,*(pct(v["ratio"]) for v in x)))
    b.add("models","flip","方向反转　首处和全网可以给出相反建议",f"""
    把 GroupNorm 的公开提取实现接到带该算子的 ResNet‑50。每项测量取相同权重和 Imagenette 输入，旧模型中 53 处都用旧版。改动首处与末处构成一次**等数量、不同位置**的比较。这里的百分比为整模耗时变化，负值表示加速。

    {tab("分辨率|批量|首处|末处|前 14 处|前 27 处|全部",table)}

    {figure(figures.trace_gn(),"同形状、步幅、精度、分组和参数的位置共用一份局部时间差估计。按实际前向次序累加，除以旧模型耗时。实测只覆盖标出的替换范围。")}

    四个设置中，三个确认首处变慢而全换变快，两方向都超过 1%。224 × 224、批量 16 时，开头 5 处预计多用 2.985 ms，其他 42 处节约 2.803 ms，6 处差值为零。合计预测慢 1.09%，实测慢 1.17%。这说明单次调用的方向和调用次数都不足以决定全网方向。
    ""","SITES.md model_baselines model_reversals site_signatures site_composition",kind="dense")


def first_budget(b):
    items=[]
    for k,name in (("minimum","最小"),("maximum","最大"),("extremes","大小交替"),
                   ("boundary","边界优先"),("path","路径优先"),("uniform","随机")):
        def s(g):
            return one("policies",subset=g,policy=k,unit="queries",budget=2)
        x,y=s("released"),s("history")
        items.append((name,fmt(x["hit"]),fmt(x["located"]),fmt(x["false"]),fmt(x["seconds"],1),
                      fmt(y["located"]),fmt(y["seconds"],1)))
    def reject(series=None):
        group=[t for t in rows("prs",study="cohort",admit=1) if not series or t["series"]==series]
        worst=max(float(t["dev_gain"]) for t in group if yes(t,"harm"))
        return sum(not yes(t,"harm") and float(t["dev_gain"])<=worst for t in group)
    assert (reject(),reject("new"))==(27,8)
    b.add("testing","budget","提高加速门槛，还是多测两个输入？",f"""
    **先固定当前已放行的改动。** A 有 50 项，其中 6 项确认回归。这 6 项里，最大的开发加速约为 3.31×。如果单靠提高门槛挡下全部 6 项，即使事后知道结果，也至少要同时拒绝 **27 / 44** 项没有确认回归的改动。只看新增样本，这一代价为 8 / 26。未确认只针对当前留出输入。

    ### 每项最多补测两个输入，第一次报警就停止

    {tab("优先规则|A 命中|A 定位|A 误报|A 秒|B 定位|B 秒",items)}

    **命中**只要求报警的 PR 确实存在回归。**定位**还要求报警的输入本身能通过两轮确认。误报指其余 PR 却触发报警。A、B 的可定位上限分别为 6、2。随机按无放回顺序计算精确期望，其余为固定排序。路径优先尝试覆盖另一种语义分支，边界优先考虑分块或整除关系。

    ### 选中正确 PR 也可能没有找到证据

    {link("vLLM",13321)} 按路径优先先试宽度 1,024、分组 64。筛查 r 为 1.207，随后只有 1.138 和 1.179。真实回归输入排在第五。即使给五个名额，只要报警即停仍然无法定位。实践中应先复核报警，未确认时继续使用剩余预算。

    **预算的单位。** 秒数取全部放行改动的增量成本，包括输入生成、热身、校验与计时。最小优先在 A 的 342 秒中，有约 300 秒来自一项旧代码开销极大的改动。输入数相同，时间开销可以相差很多。
    ""","policies policy_prs counts prs pairs")


def history_case(b):
    g=one("ort_gates",pr=11053,gate="public",phase="graph")
    target=rows("rollback_cases",phase="graph")
    assert g["examples"]=="18" and yes(g,"primary") and yes(g,"repeated")
    assert max(float(g["worst"+str(i)]) for i in range(3))<1.
    assert len(target)==156 and sum(yes(t,"repaired") for t in target)==25
    rows2=[]
    for i,title in ((60,"1 行，宽 12,800"),(61,"5 行，宽 12,800"),
                    (10,"1 行，宽 1,023"),(11,"1 行，宽 1,024"),(12,"1 行，宽 1,025"),
                    (64,"3 个输入"),(65,"87,384 个输入")):
        t=one("rollback_cases",phase="graph",index=i)
        rows2.append((title,("200" if 60<=i<62 else "512" if i<60 else "87,384" if i==64 else "3"),
                      t["blocks"],*(fmt(t[x],2) for x in ("old_us","new_us","fix_us","before"))))
    b.add("mechanism","tile","一项有公开基准和后续修复的真实改动",f"""
    从 ONNX Runtime 的 CUDA 张量目录历史抽取 20 项优化，15 项放行，3 项在各自 16 个留出输入中确认回归。最值得核实的是 {link("ort",11053,"Tile #11053")}。它的 18 个公开尺寸在三轮重放中都更快，几何平均加速 1.50–1.51×。合并九天后，项目在 {link("ort",11187,"#11187")} 中说明小输入拖慢了部分客户模型，并修订了分工方式。没有公开客户的具体输入。

    ### 还原优化前、合并后和修复后三份代码

    {tab("输入|重复数|输入块|旧 µs|合并 µs|修复 µs|合并 / 旧",rows2)}

    **旧测试就能揭示差异。** 前两行来自更早的 {link("ort",6376,"#6376")} 和 {link("ort",6561,"#6561")}。宽度与重复次数相同，行数不同，优化方向逆转。最后两行的输出形状、内容完全相同，输入越少，分给每个线程的复制工作越多。时间列取独立中位数，最后一列为配对比值。

    **只换并行划分。** 旧版按输出分配，优化后按输入向量分配。宽 1,024 与 1,023 相差一个元素，前者因向量化只启动 1 个输入块。固定在 1,024，强制按输出分工，耗时从 60.42 降到 8.19 µs。修复版在输入块少于 128 时切换策略。

    在 156 个定向输入中，两种计时确认了相同的 25 项回归，后续修订全部解除。修复没有增加独立样本数。客户报告和本地测量提供两种证据，两者的工作负载不能等同。
    ""","ort_summary ort_gates ort_public.csv ROLLBACK.md rollback_cases rollback_layouts")


def transfer_case(b):
    summary=rows("zoo_transport",arm="new")
    assert len(summary)==32 and sum(int(x["single_harms"])>0 for x in summary)==26
    assert sum(x["direction"]=="slower" for x in summary)==4
    compare=[]
    for k,bs,n,label in ((3,32,256,"BERT"),(10,4,1023,"T5"),(10,4,1024,"T5"),
                         (10,4,1025,"T5"),(10,4,2048,"T5")):
        u=one("zoo_transport",entry=k,batch=bs,size=n,arm="new")
        fix=one("zoo_transport",entry=k,batch=bs,size=n,arm="fix")
        compare.append((label+" "+str(bs)+" × "+str(n),fmt(u["single_worst"])+"×",
                        fmt(float(u["old_us"])/1000),fmt(u["delta"],1,signed=True),pct(u["ratio"],3),pct(fix["ratio"],3)))
    b.add("models","model-tile","单处回归什么时候足以拖慢模型？",f"""
    把同一项 Tile 改动带回 ONNX 模型。先检查图优化后的实际调用和设备选择，再把三版实现接到相同的执行位置。固定 ONNX Runtime 1.22.0，其他节点不变。五张图共 32 个设置，672 次请求与实现核对均完全相同。

    {tab("图及输入|局部比值|旧图 ms|整图差 µs|整图变化|修复后",compare)}

    {figure(figures.t5_decoder(),"仅看 T5。菱形为单算子时间差除以旧解码器耗时，圆点为解码器实测，横线为确认轮区间外沿。T5 的计时范围是完整解码器打分，编码器预先运行。")}

    26 个设置至少有一处局部回归。只有 T5 的 4 个长输入设置确认整图慢 1% 以上，另外 28 个整图变化区间在 ±1% 内。应用历史修复后 32 个设置都落在 ±1% 内。即便只发生一次，局部损失的绝对时间相对整图足够大时，也值得优先处理。
    ""","ZOO_REPLAY.md zoo_profiles zoo_checks zoo_transport zoo_summary",kind="dense")


def sites(b):
    from site_time_doc import counts,costs,METHODS
    observed=rows("site_settings",prep="evict")
    assert [sum(int(t[k]) for t in observed) for k in ("n","unique")]==[974,175]
    items=[]
    for m in ("first","minimum","maximum","extremes","boundary","frequency","volume","uniform"):
        x=counts(m)
        items.append((METHODS[m],fmt(counts(m,1)["error_pp"]),fmt(x["error_pp"]),
                      fmt(costs(m,"1")["error_pp"]),fmt(costs(m,"2")["error_pp"]),
                      fmt(float(x["located"])*100,1)+"%",fmt(x["calibrate_s"],3)))
    b.add("testing","sites","按调用位置选两个测试，能预测整模表现吗？",f"""
    目标是预测一次前向的全网耗时变化。在 3 个 PR、6 个模型、19 个设置中，把 974 个调用位置按形状、步幅、精度和参数归并为 175 类。每类取六份真实激活。只在筛查轮估计单次差值，乘以调用次数，按类相加后除以旧整模时间。未测类别的差值暂记零。

    {tab("排序|测 1 类|测 2 类|限 1 秒|限 2 秒|定位|计时秒",items)}

    前四列为全换预测的平均绝对误差，单位是百分点，越小越好。先在每个模型内平均，再等权平均各模型，最后等权平均 PR。随机结果来自所有可能组合的精确期望。限时测试最多测两类，计入预热和捕获，超时测量无效。最后两列均为不限时测两类，定位按有局部回归的设置汇总，计时不含图捕获和热身。

    ### 固定次数和固定时间的答案不同

    **两项配额。** 按每类元素数乘以调用频次排序，误差由随机的 3.73 降到 2.25 个百分点。约 91% 的改进来自 GroupNorm。只想定位一个实际回归时，优先最大形状更好。只测一类时，总元素量优先输给随机。

    **限时复核。** 上限 1 秒，按总元素量的误差又高于随机。放宽到 2 秒，排序再次变化。这里按实测成本离线重放，未计追踪调用和数值校验的固定成本。一次排序在三个 PR 中的结果，不足以确立新的通用测试方法。
    ""","SITES.md SITE_TIME.md site_settings site_policies site_time site_time_settings")


def close(b):
    b.add("decisions","merge","合并之前，维护者可以做的四个检查",f"""
    ### 1　记录测试究竟覆盖了哪条路径

    记录新旧提交、实际编译选项、硬件、输入生成器和数值要求。标明尺寸来自作者的公开测试、项目中的模型配置，还是研究者自选。确认推理时会调用目标实现，包括设备分配、融合和缓存分派。

    ### 2　让新增输入检验一个具体假设

    {tab("源码变化|优先补的对照|需要固定的条件",[
        ("分块或整除分支","边界前、边界、边界后","批量、其他维度与重叠数据"),
        ("缓存读写或分派","单 token、混合批次、预填充","最终序列长度、页映射"),
        ("索引或采样","真实频次、置换、压力分布","形状、访问集合或预期输出"),
        ("按输入或输出分工","相同输出、不同重复次数","输出总量、数据类型"),
        ("大量重复调用","关键位置、计划中的全部位置","同一全旧基线、真实权重")],"lll")}

    ### 3　报警之后先复核，再决定是否拦截

    先复现相同输入，检查两端正确性和重复旧版的波动。若未确认，继续使用剩余测试预算。相对回归幅度与新增微秒都要报告。分别检验“有问题的 PR 被标记”和“复现输入已定位”，记录实付的秒数。

    ### 4　用计划上线的替换范围验证收益

    新增耗时可能被整模稀释，也可能随层数累积。位置间的正负效应还会相互抵消。若只在部分路径回归，可缩小适用范围，保留原实现作对照，然后重做数值和整模性能测试。

    **范围。** 新测量来自一张 A100‑SXM4‑40GB，SM 频率 1,215 MHz。驱动 580.105.08、PyTorch 2.8.0+cu126、Triton 3.4.0、NVCC 12.8.93。没有使用硬件性能计数器。GH200、RTX 6000 Ada 等待同协议复测。完整数据、失败项、时间成本与逐项分析收录在[审计报告](merge_study_zh.md)中。
    ""","environment.txt README.md")


def assemble():
    b=Book()
    start(b)
    method(b)
    briefmore.inventory(b)
    sources(b)
    frameworkdoc.overview(b)
    alertdoc.precision(b)
    retentiondoc.condensed(b)
    widthdoc.main(b)
    augmentdoc.focus(b)
    first_budget(b)
    briefmore.budget(b)
    sites(b)
    suitedoc.reversal(b)
    mechanisms(b)
    latergriddoc.primary(b)
    interventiondoc.tradeoff(b)
    briefmore.paired_groupnorm(b)
    if (TABLES/'recurrence_controls.csv').exists():
        recurrencedoc.shared(b)
    inputs(b)
    lanedoc.distribution(b)
    rankdoc.spread(b)
    rankdoc.star(b)
    history_case(b)
    models(b)
    briefmore.deployed_norm(b)
    publisheddoc.chain(b)
    publisheddoc.layout(b)
    lightdoc.forecast(b)
    prefixdoc.primary(b)
    transfer_case(b)
    briefmore.decode(b)
    longdoc.highlight(b)
    briefmore.addresses(b)
    briefmore.family(b)
    briefmore.estimate(b)
    scoredoc.strict_prompts(b)
    briefmore.native(b)
    briefmore.broad(b)
    trafficdoc.impact(b)
    heapdoc.headline(b)
    detectdoc.headline(b)
    detectdoc.retina(b)
    capdoc.cap(b)
    deploymentbudgetdoc.headline(b)
    close(b)
    return b


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--preview",type=Path)
    cli.add_argument("--lenient",action="store_true")
    a=cli.parse_args()
    assert not a.lenient or a.preview
    v=assemble()
    v.save(a.preview/MD.name if a.preview else MD)
    render(v,a.preview/PDF.name if a.preview else PDF,proof=a.preview,strict=not a.lenient)
