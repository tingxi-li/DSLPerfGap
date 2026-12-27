"""What a maintainer can learn by changing the gate, coverage or sample count."""
from math import comb
from statistics import median

from book import EXP, IBM, figure, fmt, link, load, one, pct, rows, tab, yes
from figures import Canvas, TEAL, RUST, GREY, INK, PAPER, BLUE, LINE, PALE, GBG, RBG, NAMES, threshold

POLICIES = {
    "minimum": "从小到大", "maximum": "从大到小", "extremes": "两端交替",
    "boundary": "边界优先", "path": "路径优先", "uniform": "均匀随机",
}
DRIVER = "https://github.com/IBM/swe-kernel-bench-harness/blob/347c8188ab124311ecf535f81c43a86533cde012/src/swe_kernel_bench_harness/driver_utils.py#L1266-L1270"


def count(x):
    return str(int(float(x))) if float(x).is_integer() else fmt(x)


def pair(r, key="hit", alt="located"):
    return count(r[key])+" / "+count(r[alt])


def ranks():
    c=Canvas("ranks","各策略第一次触发报警需要的额外输入数",350)
    x=[241+j*94 for j in range(5)]
    c.text(4,19,"改动",16,INK,700)
    for a,title in zip(x,POLICIES.values()):
        c.mid(a,19,title,15,INK,700)
    c.end(771,19,"随机定位率",15,INK,700)
    data=rows("pairs",dev=0)
    pr_list=["6818","2752","13321","20331","1112","16828","952","12859"]
    for i,pr in enumerate(pr_list):
        pool=[r for r in data if r["pr"]==pr]
        assert len({r["study"] for r in pool})==1
        alarms=[r for r in pool if yes(r,"alarm")]
        y=48+33*i+(6 if i>=4 else 0)+(6 if i>=6 else 0)
        c.text(4,y+5,"A+" if i<4 else "A" if i<6 else "B",14,GREY,700)
        c.text(39,y+5,NAMES[pr]+" #"+pr,15,INK,700)
        for a,method in zip(x,POLICIES):
            first=min(alarms,key=lambda r:int(r[method]))
            k=int(first[method])
            ok=yes(first,"harmed")
            fill=(TEAL if ok else RUST) if k<=2 else PALE
            c.rect(a-43,y-14,86,29,fill)
            c.mid(a,y+5,str(k)+("" if ok else " *"),16,PAPER if k<=2 else INK,700 if k<=2 else 400)
        n,m=len(pool),len(alarms)
        prob=(1-comb(n-m,2)/comb(n,2))*sum(yes(r,"harmed") for r in alarms)/m
        c.end(763,y+5,fmt(100*prob,1)+"%",16,BLUE,700)
        if i in (3,5):
            c.line(4,y+20,770,y+20,LINE)
    c.rect(4,322,19,14,TEAL)
    c.text(32,335,"前两项内定位",15)
    c.rect(204,322,19,14,RUST)
    c.text(230,335,"* 首报输入未确认",15)
    c.rect(460,322,19,14,PALE)
    c.text(487,335,"至少要再加第三项",15)
    return c.finish()


def testing(b):
    choices=[]
    for k,label in (("original","原开发输入"),("maximum","最大"),("minimum","最小"),("uniform","均匀随机")):
        a=one("choice",subset="new",rule=k)
        r=one("choice",subset="released",rule=k)
        choices.append((label,count(a["admitted"]),count(a["admitted_with_loss"]),
                        count(r["admitted"]),count(r["admitted_with_loss"])))
    b.add("testing","gain","更高的加速门槛能替代跨输入测试吗？",f"""
    固定开发输入，只改变最低加速要求。新增 35 个改动中，即使要求翻倍，仍会放行一个在其他输入上回归的改动。在所列档位中，3× 首次排除全部四例。它也挡下 20 个未确认回归的改动，其中 5 个原本就达不到 1.10×，另 15 个是提高门槛的代价。

    {figure(threshold(),"每次只改放行线，回归线固定为耗时增加超过 20%。未确认回归的改动仍可能没有收益。")}

    ### 换一个开发输入也会改变结论

    固定 1.10×，把每一个输入轮流当作唯一的开发基准，再去其余输入查找独立确认的回归。随机列按每个 PR 等概率选一项，表中小数是期望个数。以工作量估计值比较大小，并列时按清单顺序。

    {tab("开发输入|新增组放行|其中有回归|全 A 放行|其中有回归",choices)}

    换成最小输入会挡住更多有风险的改动，同时比原规则少放行 11 个新增改动。**拒绝一个优化不等于发现了回归**。开发输入只是没达到要求，与构造出可以复现的失败用例是两个结果。
    ""","sensitivity choice reassign_cases analyze.py robustness.py")

    assert one("pairs",study="cohort",pr=13321,index=2)["path"]=="1"
    b.add("testing","rank","同样报警，可能指向另一个输入",f"""
    主分析回到原先的开发基准。放行之后，在额外输入中从头测到首次耗时比超过 1.20。若该 PR 在其他进程中有任一确认回归，记为**检出**。若首报的输入本身通过复核，记为**定位**。后者可直接交给开发者复现。

    {figure(ranks(),"数字为首次报警的位置。A+ 标出 A 的新增部分。末列为随机不放回抽两项且遇警即停的精确定位概率。")}

    ### 一个误指的报警

    对 {link("vLLM",13321)}，路径优先首先测到分组 64、宽度 1024 的 BF16 输入。初测为 1.207，复核为 1.138 和 1.179。真正确认的配置宽度为 128，分组为 128，排在第五。即使有五项预算，按首报停止仍然错过它。

    反过来，{link("FI",2752)} 的唯一回归在路径序列中排第十，{link("vLLM",20331)} 排第十三。后者的开发输入和回归输入均满足向量读取对齐要求，区别之一是 FP16 换成了 FP32。只记录是否整除会把两者放在同一类。
    ""","pairs policy_prs budget_bounds COHORT.md")

    budget=[]
    for policy,title in POLICIES.items():
        cells=[]
        for sample,cap in [("new",1),("new",2),("new",3),("new",5),("released",2),("history",2)]:
            r=one("budget_bounds",subset=sample,k=cap,policy=policy)
            assert float(r["false"])==0
            cells.append(pair(r))
        budget.append([title,*cells])
    b.add("testing","budget","两项预算，没有跨样本稳定领先的规则",f"""
    **新增 A 的四个回归中，优先小输入能定位两个，优先大输入一个也找不到。** 在 B 组两个改动上，只有路径优先在前两项内全部定位。B 的两例同属 FlagGems 归约算子，重复出现的是相近的轴切换。

    {tab("额外输入上限|新增 1|新增 2|新增 3|新增 5|全 A 2|B 组 2",budget)}

    单元格为检出数 / 定位数。新增 A 共放行 30 个，其中 4 个回归。全 A 为 6/50，B 为 2/20。随机按每个 PR 内独立、不放回的所有顺序算期望。表中没有在无确认回归的 PR 上报警。这里重放第 0 轮，所有输入仍用两次独立确认。

    ### 为什么边界优先未必有优势

    按工作量从小到大、从大到小、从小端起两端交替构成三个基线。边界优先先选宽度至少 7 且距 2 的幂恰好为 1 的尺寸，再选不能被 8 整除的尺寸、2 的幂和其他尺寸。路径优先选开发输入未覆盖的语义类别，同级按两端交替。类别来自源代码和形状预先定义的特征，未动态追踪每个分支。

    新增 A 的 30 个 PR 中，边界优先前两项与两端交替**顺序也相同**的有 17 个，路径优先有 16 个。对于仅提供单一类别或没有临界点的输入池，调整顺序无法测到缺失的那条路径。

    ### 随机抽样追平的机会

    每个 PR 有 n 项，其中 m 项会报警，任取 k 项，至少报警一次的概率为 1 − C(n−m,k) / C(n,k)。再乘以报警项中通过复核的比例即定位概率。将各 PR 概率作卷积，随机测两项在新增 A 检出至少两例的概率为 **39.3%**，在 B 检出两例为 **14.5%**。这是固定输入池上的随机化参照，无法据此断言某个规则普遍更好。
    ""","budget_bounds policies COHORT.md design.py policies.py robustness.py")

    timing=[]
    for policy,label in POLICIES.items():
        a=one("budget_bounds",subset="new",policy=policy,k=2)
        assert a["max_pr"].endswith("/vllm/pull/3")
        m=[one("policies",subset="new",policy=policy,unit="seconds",budget=k) for k in (.25,1.,5.)]
        timing.append((label,fmt(a["median_pr_s"]),fmt(a["seconds"],1),
                       fmt(float(a["seconds"])-float(a["max_s"]),1),*[count(v["located"]) for v in m]))
    b.add("testing","time","按输入个数分配，所需时间相差悬殊",f"""
    新增 A 放行的 30 个 PR，把所有额外输入各测一次，边际时间合计 **1,037 秒**，按 PR 取中位数仅 2.15 秒。以下左半表限制每个 PR 最多加两项，右半表改用每个 PR 的时间预算，允许继续测到用完时间。首报即停。

    {tab("策略|中位秒|总秒|除 #3 后|0.25 s|1 s|5 s",timing)}

    左侧“除 #3 后”为其余 29 个 PR 的总秒数，右侧为按时定位的 PR 数，分母是四个确认回归。随机的左半表取每个 PR 的期望成本，再取中位数或总和。右半表对至多七项的输入池全排列，更大输入池各模拟两万次。

    ### 一个任务占了九成时间

    在 {link("vLLM",3)}，旧实现按输入逐步构造注意力输出。单次旧调用在约 4.4 至 4.6 秒之间，完成 3 对预热和 31 对计时后，一个输入就要约 150 秒。按最小优先，两项预算的 320.9 秒里有 300.3 秒来自它。该 PR 没有确认回归，保留在主分析里。

    ### 时限只约束何时能启动下一项

    每项在截止前启动的测试都计入全部开销，晚到的报警不计入检出。比如设为每项改动 1 秒，按最小优先仍有 23 个 PR 在最后一次调用越过时限。若 CI 能强制终止，就要另外处理没有完成数值检查的用例。

    时间来自第 0 轮原始顺序下的实际观测，包括输入准备、预热、检查、计时及当时发生的延迟。排除共用开发输入、进程启动和预先构建。改变顺序会改变缓存和专门化开销，因此后面另用新进程按策略实跑。
    ""","budget_bounds policies policy_prs pairs ORDER.md")

    quick=[]
    for method,title in {"quick":"外部短清单",**POLICIES}.items():
        ext=one("quick_summary",subset="new",policy=method)
        gate=one("decision",subset="new",policy=method,rule="mean_and_veto",level=1.1)
        assert ext["scheduled"]=="71" and gate["cases"]=="90"
        quick.append((title,pair(ext),fmt(ext["seconds"],1),count(gate["pass0"]),
                      count(gate["accepted_positive"]),count(gate["blocked_silent"]),
                      count(gate["benefit_rejected"])))
    b.add("testing","quick","现成短清单的表现取决于怎样使用",f"""
    [公开任务库]({IBM}) 的每个任务都有一组较短的输入，[驱动程序]({DRIVER})可直接选择。逐项验证短清单与完整清单的名称和参数相同。这是第三方的选择，有可能已参考其他环境的测试结果。这里做事后比较，不能把它当成开发者原有的 CI 配置。

    {tab("策略|补测检出 / 定位|补测秒|放行|误放|静默挡下|错失",quick)}

    ### 作为补测，已放行 30 个改动，另排 71 项

    左边两列保留原门槛，从短清单删除已测过的开发输入，遇警即停。所有方法在每个 PR 上分配相同的额外项数。短清单定位 **3/4**，漏掉 INT8 量化。随机期望 1.11，优先小输入定位 2 个。

    ### 单独作门槛，从 35 个改动开始，共测 90 项

    右边四列取消开发输入，改用整个短清单的长度为每个 PR 分配预算。跑完所选的每一项，要求几何平均加速至少 1.10×，且没有一项耗时比超过 1.20。误放指放行了完整清单中有确认回归的 PR。静默挡下指同类 PR 没在所选项报警，因平均收益不足而被拒。

    **短清单零误放，仍只定位三例。** {link("vLLM",20331)} 所选四项最慢比旧版高 11.1%，几何平均加速仅 1.089×，因此被挡下。单看平均值会放行 {link("FI",2752)}，虽然其中一项慢 31.4%。

    “错失”以全量初测能过门槛且没有确认回归的 27 个 PR 为参照，数其中被短测试拒绝的个数。这个参照不衡量模型收益。扩到全 A，短清单放行 45/60，其中 44 个还有未测项，漏过了 GroupNorm。
    ""","QUICK.md quick.csv quick_prs quick_tests quick_summary decision decision_prs")

    source=load(EXP/"test_sources.csv")
    def at(i,token):
        r,=[x for x in source if x["id"]==str(i) and x["cells"]==token]
        return r["link"]
    group=rows("origin_prs",kind="strict")
    assert (len(group),sum(int(r["inside"]) for r in group),sum(int(r["inside"])>0 for r in group))==(60,228,37)
    cells=rows("origin_cells")
    assert len(cells)==642 and sum(x["kind"]=="tuple" and yes(x,"harmed") for x in cells)==9
    bad=[]
    for pr in ("6818","2752","13321","20331","1112","16828"):
        r=one("origin_prs",pr=pr,kind="strict")
        loss=[x for x in cells if x["pr"]==pr and yes(x,"harmed") and not yes(x,"dev")]
        matched=[x for x in loss if x["kind"]=="tuple"]
        src=(matched or loss)[0]["link"]
        bad.append((f'[{NAMES[pr]} #{pr}]({src})',r["other"],r["opportunities"],len(loss),len(matched)))
    b.add("testing","source","有多少回归已经藏在数值测试的参数里？",f"""
    [任务提取流程（图 10）](https://arxiv.org/pdf/2612.21630#page=21)允许参考多种来源。为区分性能脚本和真正有数值对照的配置，另查 60 份任务说明和各自的合并版本。查到完整参数组合的有 **37/60 个 PR、228/642 个输入**。主样本 11 个确认回归输入中，9 个有这样的来源。

    {tab("回归 PR 与测试源|额外输入|匹配|回归输入|其中匹配",bad)}

    计入测试默认参数积和脚本中实际比较数值的调用。要求维度、精度、布局、开关和任务暴露的其他参数相符。逐行算子可合并批量与长度。排除设备条件会跳过的配置。表格链接指向相应源码，包括只部分相关的 #13321。

    ### 三种容易误判的来源

    [路由测试]({at(8,"2-5")})使用了 72 个专家，但这些参数所属的实现要求更新的 GPU。[量化 MoE 测试]({at(106,"0,2,4")})的上投影输出宽度为 2n，单次 GEMM 取 128 意味着 n 为 64，超出了测试中的参数积。[LoRA 基准]({at(146,"2,6,9")})实际对三种模型预设各有一个检查入口，会打印偏差但不会因偏差直接阻止合并。

    这里交叉核对的是参数，未证明上游 CI 运行了这些配置。提取出的计时程序可能改变生成器、调用层次与数值标准。没有找到对应项也只能记为未知。人工核对是在看到回归后开展的，保留源文件哈希、行号和判断理由供复审。
    ""","TEST_ORIGIN.md test_sources.csv origin_cells origin_prs origin.py")

    labels={"linked":"匹配项顺序","linked_uniform":"匹配内随机","original":"清单顺序",**POLICIES}
    rates=[]
    for method,title in labels.items():
        vals=[]
        for sample in ("new","released"):
            for cap in ("1","2","all"):
                r=one("origin_summary",kind="strict",subset=sample,scope="all",cap=cap,policy=method)
                vals.append(count(r["located"]))
        rates.append([title,*vals])
    b.add("testing","reuse","只补计时，最多能找到哪些问题？",f"""
    在已有额外输入中，完整匹配的参数给新增 A 的 18/30 个 PR 提供了 102 项补测，给全 A 的 29/50 个提供了 159 项。无匹配的 PR 按零项保留。固定各 PR 的项数，再比较从匹配项里选和从整个额外清单中选。下表是**首报输入能通过复核**的 PR 数。

    {tab("选择次序|新增 1|新增 2|新增全测|全 A 1|全 A 2|全 A 全测",rates)}

    前两行只从匹配项里选，第一行按提取清单原有顺序。其余策略均可选所有额外输入，但每个 PR 的预算与前两行相同。上限一项、两项和不限时，新增 A 共计划 18、33 和 102 项，全 A 分别为 29、55 和 159 项。假设计时脚本已经准备好，未计找测试和适配成本。

    ### 排除没有选择空间的 PR

    新增 A 中，有 14 个改动既有匹配项，也有未匹配的额外输入，涵盖全部 4 个回归。在这 14 个上把匹配的 73 项测完，仍定位 3 个，与最小优先、清单顺序相同。全 A 限此子集后剩下 22 个改动，5 个回归，复用匹配项定位 4 个，最小优先定位 3 个。

    如果连部分匹配也纳入，新增 A 按清单顺序可以定位 4 个，但预算涨到 165 项，且加入了实际层测试并不具备的投影尺寸。**现存数值测试值得用作候选池，结论对“相同输入”的定义敏感。**
    ""","origin_summary origin_policies TEST_ORIGIN.md policies.py")

    cut=[]
    for r in rows("prefixes",subset="released",floor=0):
        if int(r["pairs"]) in (1,3,7,11,15,31):
            cut.append([r[k] for k in "pairs pr_flag pr_hit pr_false alerts unsupported".split()])
    allocation=[]
    for policy in ("minimum","path","uniform"):
        out=[one("repetitions_screen",study=ss,policy=policy,rule="alarm",cap=k)
             for ss in ("cohort","history") for k in (1,2)]
        allocation.append([POLICIES[policy], *[count(r["located"]) for r in out]])
    b.add("testing","repeats","再测一个输入，还是多重复几次？",f"""
    **固定覆盖，减少重复。** 对全 A 放行的 50 个改动测遍 477 个额外输入，取第 0 轮每个输入的前几对计时重算报警。这里不会因报警而提前停止。复核仍然使用另外两轮的全部数据。

    {tab("计时对数|报警 PR|检出 PR|误报 PR|报警输入|其中未确认",cut)}

    只用首对就能在这批数据里检出全部六例，但会额外误报六个 PR。前 15 对之后未见 PR 级误报，仍有两个报警输入没有通过复核。短于 10 对只是对已有计时做诊断，原始数值检查仍全部保留。这些观测不足以确定一个通用的最短测量长度。

    ### 固定调用次数，改变覆盖

    每个 PR 再给 34 对新旧调用。方案一测一个输入，预热 3 对、测量 31 对。方案二测两个输入，每个预热 3 对、测量 14 对。只有一个额外输入时退回方案一。每个输入做 10 次数值检查。表中为第 0 轮重放的首报定位数。

    {tab("策略|新增 A 一项|新增 A 两项|B 一项|B 两项",allocation)}

    在 B，路径优先测到第二项才触及归约轴的切换。在新增 A，最小和路径两种规则都没有从第二项得到额外定位。均匀随机的期望有所增加。新增 A 完整分配下两种方案各用 1,020 对调用，数值检查数却从 300 增到 590，不能用调用数代替时间。后续按策略新跑的是这一组 34 对预算对比。
    ""","prefixes STABILITY.md REPETITIONS.md repetitions_screen repetitions_screen_prs")


def opportunities(b):
    z={r["budget"]:r for r in rows("opportunity",subset="released",minimum=5,policy="uniform")}
    assert list(z)==["1","2","3","5","all"] and z["all"]["k"]=="451"
    assert all(r["changes"]=="40" for r in z.values())
    c=Canvas("coverage","同一批 40 个 PR，随机抽查额外输入后能看到什么",232)
    c.text(3,18,"每项 PR",15,GREY,600)
    c.text(99,18,"抽到的每项都加速　/　40",16,TEAL,700)
    c.text(438,18,"看到至少一项回归　/　6",16,RUST,700)
    for i,(cap,r) in enumerate(z.items()):
        y=45+38*i
        c.text(3,y+5,"全部" if cap=="all" else cap+" 项",16,INK,700)
        for left,key,n,color in ((99,"win",40,TEAL),(438,"harm",6,RUST)):
            c.rect(left,y-9,247,18,PALE)
            c.rect(left,y-9,247*float(r[key])/n,18,color)
            c.end(left+304,y+5,count(r[key]),16,color,700)
    table=[]
    for mode,title in POLICIES.items():
        q=one("opportunity",subset="released",minimum=5,budget=2,policy=mode)
        table.append([title,*[count(q[k]) for k in ("win","other","harm","hidden_win")]])
    b.add("testing","opportunities","抽到的测试都变快，能排除回归吗？",f"""
    为了排除测试机会多少的差别，固定 A 中至少有 5 个额外输入的 **40 个放行 PR**。它们包含全部 6 个确认回归。每个 PR 从自己的清单均匀不放回抽取 k 项，直接读取两轮确认标签。先假定所抽输入都能判对，只看选哪些输入的影响。

    {figure(c.finish(),"横条按各自分母显示随机抽查的期望数。完整清单共 451 项。每次选择都用已有标签，未模拟噪声或首次报警停止。")}

    **两项测试能产生怎样的印象？** 在以下六种规则下，每个 PR 选两项。前三个数值列互斥。末列从第一列中单独取出那些在未选输入上确认回归的 PR。随机行是所有可能选择的精确平均。

    {tab("顺序|两项都快|其余未见回归|看到回归|两项都快但漏报",table)}

    **按大输入优先最容易高估迁移。** 测最大的两项会让 33 个改动看起来都能保持加速，其中 4 个还藏有回归。测完全部额外输入，能始终保持加速的只有 17 个。只抽一项与测完整清单的差异，在 B 的 20 个放行 PR 上也有体现，平均 13.33 个变为 5 个。

    若一个 PR 有 n 个额外输入、g 个确认加速、h 个确认回归，抽 k 项全加速的概率为 C(g,k)/C(n,k)，至少抽到一项回归的概率为 1 − C(n−h,k)/C(n,k)。这是给定清单的覆盖率，不含对未测输入的预测。
    ""","OPPORTUNITY.md opportunity opportunity_prs",kind="dense")
