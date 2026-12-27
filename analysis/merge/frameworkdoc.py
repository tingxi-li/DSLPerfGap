"""Study extension. Do not pool the earlier reviewed samples and the two additional frameworks."""
from collections import Counter
from book import TABLES, figure, fmt, one, rows, tab, yes
from figures import BLUE, GREY, INK, TEAL, LINE, PALE, RUST, Canvas

FS="framework_"
PROJ={"of":"OneFlow","pd":"Paddle"}
TYPE={"layer":"LayerNorm","fused_layer":"融合 LayerNorm","rms":"RMSNorm","group":"GroupNorm",
      "prelu":"PReLU","gather":"Gather","gather_nd":"GatherND","segment":"分段求和",
      "topk":"TopK","softmax":"Softmax","logsoftmax":"LogSoftmax"}
BASIS={"proxy":"代理","pair":"配对","flag":"开关","shape":"尺寸","variant":"变体"}
ORDER={"uniform":"随机","minimum":"从小到大","maximum":"从大到小","extremes":"两端交替",
       "boundary":"幂次边界","path":"分支代理","observed":"实际启动"}


def ready():
    return (TABLES/"fw_published_gates.csv").is_file()


def summary(subset="all",phase="graph",gate="dev",selection="primary",src=FS):
    return one(src+"summary",phase=phase,gate=gate,subset=subset,selection=selection)


def entries(name="changes",phase="graph",**criteria):
    return rows(FS+name,phase=phase,**criteria)


def value(pr,i,phase="graph"):
    return one(FS+"inputs",phase=phase,pr=pr,index=i)


def link(t):
    return '[#' + t["pr"] + '](' + t["url"] + ')'


def as_ratio(s):
    return fmt(s)+"×" if s else "—"


def mark(x,key):
    if x[key]=="":
        return "—"
    return "是" if yes(x,key) else "否"


def fixed(b):
    source=summary()
    assert tuple(int(source[k]) for k in ("attempts","complete","primary","harm","input_n","harmful_inputs"))==(40,37,22,8,352,24)
    stats=[]
    for s,label in (("project=of","OneFlow"),("project=pd","Paddle"),("all","合计")):
        z=summary(s)
        stats.append((label,*(z[k] for k in ("attempts","complete","primary","harm","adjusted","robust","harmful_inputs"))))
    extra=[]
    for t in entries(primary=1,harm=1):
        extra.append((link(t),TYPE[t["op"]],BASIS[t["kind"]],as_ratio(t["speed0"]),t["gains"],t["harmful_inputs"],
                     t["robust_inputs"],as_ratio(t["worst"])))
    b.add("changes","fw-extended","两个新项目中，22 项放行，8 项确认回归",f"""
    **独立扩样。** 另取 OneFlow 和 Paddle，按主线历史标题和改动文件筛选。114 条候选，40 个已合并 PR 有可提取的父版和合并版前向路径。每项固定一个开发输入和 16 个留出输入。单列此批，无需改变前 174 项的定义或标签。

    {tab("项目|尝试|可比|放行|回归|校正|严检|慢点",stats)}

    开发输入在第 0 轮加速至少 1.10× 才放行。慢点要求同一留出输入在其余两个进程中，新版与旧版耗时比的区间下界都超过 1.20。352 个留出输入中，24 个满足，涉及 8 个 PR。8 项在两个复测进程的开发输入上也都过线，各自至少有一个慢点增时下界超过 2 µs。

    {tab("PR|算子|依据|开发加速|快点|慢点|严检慢点|最慢比",extra,"llrrrrrr")}

    快点要求两轮区间上界都低于 1 / 1.10。最慢比为三轮配对比中位数的最大值。**7 个 PR 在留出集中同时有快点和慢点。** 配对指有原作者前后耗时和匹配的维度、精度。尺寸或开关存在额外假设。代理来自改动目标。均不保证曾在相同环境通过项目 CI。

    校正采用全表同时单侧界。严检还要求两份旧版、绝对增时与基线稳定同时满足。计时使用 A100 图回放。两项目选择和算子覆盖有偏，个别 PR 共享实现，不能据此推算总体回归率。
    ""","FRAMEWORKS.md FRAMEWORK_EXEC.md framework_changes framework_summary framework_inputs",kind="dense")


def matrix(data):
    c=Canvas("framework-pairs","三个公开配对反例与留出集中的正负方向",228)
    for x,desc,col in [(106,"确认加速",TEAL),(289,"未过任一门槛",PALE),(511,"确认回归",RUST)]:
        c.rect(x,7,16,15,col)
        c.text(x+24,21,desc,15)
    for x,amount,desc in [(110,10,"匹配的公开配置"),(378,16,"额外的 16 个测试")]:
        c.mid(x+(amount*24-3)/2,55,desc,16,INK,700)
        c.line(x,64,x+amount*24-3,64,GREY,.9)
    for j,p in enumerate(data):
        y=79+48*j
        c.text(0,y+21,"#"+p["pr"],17,INK,700)
        q=entries("inputs",pr=p["pr"])
        for xs,bag,k in ((110,[t for t in q if int(t["public"])],"public"),
                         (378,[t for t in q if yes(t,"core") and not yes(t,"dev")],"index")):
            for i,t in enumerate(sorted(bag,key=lambda s:int(s[k]))):
                color=TEAL if yes(t,"gain") else RUST if yes(t,"harmed") else PALE
                x=xs+i*24
                c.rect(x,y,21,32,color)
                c.mid(x+10.5,y+21,str(t[k]),12.5,"#ffffff" if color!=PALE else INK,700)
    return c.finish()


def paired(b):
    work=rows("fw_published_panels")
    strict=[p for p in work if yes(p,"strict")]
    bad=[p for p in strict if yes(p,"harm")]
    assert len(strict)==6 and len(bad)==3
    tests=[]
    labels={"38602":"1 × 4,096 × 128，轴 1","40941":"32,768 个值，取 1","78409":"512 × 3,000，取 16"}
    for p in bad:
        q=value(p["pr"],p["worst_index"])
        tests.append((link(p),p["examples"],as_ratio(p["shown_worst"]),as_ratio(p["local_worst"]),
                    labels[p["pr"]],as_ratio(q["ratio"]),fmt(q["delta"],1)))
    b.add("changes","fw-paired","公开输入逐个都快，另外 16 个还安全吗？",f"""
    **更接近开发者实际展示的证据。** Paddle 的 11 个 PR 给出了可配对的原版与优化版耗时，找到 90 个能映射的配置。每个配置在原表和本机图回放中都加速至少 1.10× 且整套测试有效，剩下 6 个 PR，共 47 个配置。另测 96 个配置，3 个 PR 出现共 6 个确认回归。

    {figure(matrix(bad),"每格一个输入，数字为对应清单中的编号，颜色按 A100 两轮同点复测。空白处表示公开行数较少。仅画出有回归的三项。")}

    {tab("PR|公开数|原表最低|本机最低|最慢留出输入|耗时比|增时 µs",tests,"lrrrlrr")}

    两列最低加速分别来自原报告和第 0 轮。后三列为 FP32 留出输入和三轮配对中位数。47 个公开输入的加速和 6 个留出慢点在更保守的同时检验下仍成立。另 3 项没有确认回归，分别为 LogSoftmax、PReLU 和 RMSNorm。

    **边界。** 原作者的数值没有本研究的区间。#40941 报告用 V100。#78409 只选其 A100 表中双方支持的 FP32 行，1 < k < 行宽 / 4。采用两版都能执行的前向绑定、合成数值和相同工具链。留出与公开清单在每个 PR 内互斥，不同 PR 可以出现同一尺寸。
    ""","FW_EVIDENCE.md fw_public_numbers.csv fw_published_panels fw_published_gates framework_inputs",kind="dense")


def public(b):
    tests=[]
    for t in rows("fw_published_panels"):
        tests.append((link(t),t["examples"],fmt(t["shown_speed"]),fmt(t["shown_worst"]),fmt(t["speed0"]),
                      fmt(t["local_worst"]),mark(t,"paired"),mark(t,"all_pass"),t["hits"] or "—"))
    counts=[]
    for t in rows("fw_published_gates"):
        desc={"complete":"数值完整","mean":"几何均值","paired":"再限单点增时",
              "all_pass":"逐项 1.10×","repeated":"逐项三轮","strict":"逐项严检"}[t["criterion"]]
        counts.append((desc,*(t[k] for k in ("admitted","examples","harm","robust","held","hits"))))
    b.add("changes","fw-numbers","11 个公开配对 PR，从开发者原表到本机重测",f"""
    逐行用作者表中的旧版耗时除以新版耗时。正文 32 行，截图 58 行。表中为加速几何均值和最小值。本机列取第 0 轮。组过要求原表和本机均值都至少 1.10×，且无单项慢逾 20%。全过则要求两者逐项至少 1.10×。两项都要求全部留出输入有效。

    {tab("PR|行|原均|原低|本均|本低|组过|全过|慢点",tests)}

    {tab("条件|PR|公开行|有回归|严检回归|留出行|慢点",counts)}

    对于 #46535，能重测公开行，两个留出输入不满足向量对齐要求，因此不作迁移判定。逐项三轮再要求两次独立测量全部达到门槛。逐项严检要求两份旧版分母的同时上界也能确认加速。严检回归另含增时下界 2 µs 和 A/A 稳定约束。原表缺乏逐点重复样本，只按展示值判断。
    ""","FW_EVIDENCE.md framework_images.csv framework_records.csv fw_published_rows fw_published_gates",kind="dense")


def roster(b):
    for group,prlist,title in (("earlier",lambda t:int(t["pr"])<=32396,"OneFlow 与 Paddle 较早的 20 项"),
                               ("later",lambda t:int(t["pr"])>32396,"Paddle 另 20 项")):
        view=[]
        for u in entries():
            if not prlist(u):
                continue
            group_loss=u["harmful_inputs"] or "0" if u["complete"]=="1" else "—"
            view.append((PROJ[u["project"]],link(u),TYPE[u["op"]],BASIS[u["kind"]],u["matched"],
                         fmt(u["speed0"]) if u["speed0"] else "—",mark(u,"primary"),group_loss,
                         fmt(u["worst"]) if u["worst"] else "—"))
        assert len(view)==20
        b.add("changes","fw-"+group,title,f"""
        数为匹配的公开配置数，0 表示用代理开发输入。开发列为指定输入的首轮加速倍数，需达到 1.10 才放行。慢点是 16 个留出输入中复测确认的个数。最慢列为新版耗时与旧版之比。未放行时仍列出可用的留出结果。

        {tab("项目|PR|算子|依据|数|开发|放行|慢点|最慢",view,"lllrrrrrr")}

        配对、尺寸、开关、变体四类证据共 18 个 PR。变体是对另一实现的比较，尺寸未充分报告精度，开关涉及默认与指定选项的差别。计时使用 CUDA 图。缺失表示有数值或路径问题，详见失败记录。按 PR 编号排列，编号仅在项目内可比。
        ""","FRAMEWORKS.md framework_frame.csv framework_sources.csv framework_grid.csv framework_changes",kind="dense")


def inventory(b):
    tests=[]
    for k in TYPE:
        t=summary("op="+k)
        tests.append((TYPE[k],*(t[n] for n in ("attempts","complete","primary","harm","robust","all_loss","all_reversal"))))
    c=summary()
    b.add("changes","fw-coverage","从 47,729 条主线提交到 40 个改动",f"""
    按 2019 年起的主线标题同时检索优化词和目标算子，保留每项排除理由。人工核对 50 个 PR 的合并记录，其中 10 个排除。用落地提交与它在主线上的父提交配对。排除项包括无既有实现、仅错误处理、无目标 CUDA 改动、仅反向或其他平台。候选来自有选择的两个项目，标题筛选会遗漏未点明算子的优化。

    {tab("算子|尝试|可比|放行|回归|严检|含慢点|有反转",tests)}

    末两列看所有可比改动，含未放行的。含慢点指留出集中至少一个确认回归，有反转指留出中同时有确认回归和确认加速。分别有 {c['all_loss']} 项和 {c['all_reversal']} 项。每个 PR 只取一个目标操作。跨项目共享思路，项目内也有连续修改。8 项放行后回归涉及 6 类操作和 6 个项目内作者标识，标识按 Git 字段匿名区分。

    Paddle #76890 随后被回退，#77337 重新启用部分实现。删去前者，余下 39 次尝试、36 项可比，放行与回归集合均不变。#43118 合并版停用一个宽度 1,024 的路径。保留其实际开关，开发输入未过门槛。
    ""","FRAMEWORKS.md framework_frame.csv framework_records.csv framework_summary",kind="dense")


def lineage(b):
    if not (TABLES/"fw_lineage_panels.csv").is_file():
        return
    x=rows("fw_lineage_changes")
    assert len(x)==40 and sum(yes(t,"base_parent") for t in x)==12
    def count(mode,gate="dev",rule="primary"):
        t=one("fw_lineage_panels",phase="graph",gate=gate,criterion=rule,mode=mode)
        return t["harm"]+" / "+t["admitted"]
    table=[]
    for mode,name in [("all","主线落地"),("exact_source","编译单元相同"),("exact_files","相关文件全同")]:
        c=one("fw_lineage_panels",phase="graph",gate="dev",criterion="primary",mode=mode)
        table.append([name,c["n"],c["complete"],count(mode),count(mode,"reported","paired"),
                      count(mode,"reported","all_pass")])
    parts=[(q["pr"],q["side"],int(q["changed"])) for q in rows("fw_lineage_compiled")]
    assert parts==[("32396","old",11),("32396","new",11),("38992","new",0)]
    b.add("changes","fw-lineage","PR 分支和主线落地是同一份实现吗？",f"""
    全部计时都比较落地提交与它的直接父提交。GitHub 所列基线与该父提交在 OneFlow 的 12 项中全部一致，在 Paddle 的 28 项中全部不同。**提交号不同，还要看真正构建的代码。**

    在 PR 分支末端与其相对主线父提交的共同祖先分别重建新旧绑定，核对提取时读取的每个文件。再把 GitHub 所列基线当旧版复查，排除集合相同。下表后三列均为确认回归数除以通过该列门槛的改动数。最后两列限有配对性能数字的子集。

    {tab("保留条件|尝试|可比|开发输入|公开配对|公开逐项",table)}

    五项有文件变化。只有两项影响生成的编译单元。固定工具链重新编译，先核对主线重建与实测库的宿主和设备代码段。#38992 新版因条件编译等差异导致源码不同，65 个 GPU 代码段仍全部相同。#32396 的写入边界在主线两版都多了批次判断，旧版 28 段、新版 13 段中各有 11 段不同。

    **最严格的排除保留原来的每个回归。** 分母随之变小，三行样本重叠。无法由此确定作者测速时的具体提交，#32396 的后续结果也只针对落地版本。这里没有重新测量 PR 分支的运行时间。
    ""","FW_LINEAGE.md fw_lineage_changes fw_lineage_compiled fw_lineage_panels",kind="dense")


def validity(b):
    x=entries("inputs")
    assert (len(x),sum(yes(t,"valid") for t in x))==(900,895)
    assert all(t["valid"]==t["distribution"] for t in x)
    assert Counter(t["pr"] for t in x if yes(t,"valid") and not yes(t,"duplicate"))=={"39596":32}
    settings=[]
    for name,desc in (("all","原协议"),("ordinary","只接受普通方差"),("distribution","另验概率质量与 L2"),
                     ("duplicate","两份旧版逐项相同"),("retained","去除回退项")):
        t=summary(name)
        settings.append((desc,*(t[k] for k in ("complete","primary","harm","floor","both","adjusted","robust"))))
    wrong=[]
    for t in x:
        if not yes(t,"valid"):
            detail={"initial":"双版本输出偏差","launch":"双版本启动失败","vector_alignment":"新路径对齐限制"}
            wrong.append((t["pr"],t["index"],TYPE[t["op"]],t["t"].upper(),t["m"],t["n"],detail[t["error"]]))
    b.add("changes","fw-checks","没有把五个失败配置计为性能回归",f"""
    900 个预定配置中，895 个通过三轮数值检查。每个配置在独立参考下检查输出、输入是否被改写及分配区两端。普通浮点输出参考使用双精度计算再舍入。TopK 使用已知秩的无重复输入。失败影响整个 PR 的放行资格。

    {tab("PR|编号|操作|精度|行|宽|处置",wrong,"rrllrrl")}

    Paddle #46535 按行访问的向量要求 16 字节对齐。32 行半精度曾在预检触发错误。另一例按相同地址约束拒绝，没有运行可能出错的新路径。#43226 的均值、方差与主输出均有误。#65711 对应 131,072 字节动态共享存储，原路径未另行申请许可，启动返回错误 1。

    {tab("限制|可比|放行|回归|加 2 µs|双分母|校正|合并严检",settings)}

    26 个有效输入的至少一侧用逆标准差作辅助输出，另按普通方差复核。两份旧版不完全相等的 32 个输入均来自 #39596，仍在容差内。Softmax 额外要求行和偏差与相对 L2 各不超过 0.002。

    校正覆盖 900 个输入、两种计时、两个旧版分母、两轮确认和三个单侧方向，共 21,600 项。31 个块中取第 3 小值作同时下界。合并严检要求双分母的相对和绝对下界均过线，且旧版重复中位漂移在 1.05 倍内或小于 2 µs。推断条件为给定进程中的独立块。
    ""","FRAMEWORK_CHECKS.md framework_check.py framework_inputs framework_summary",kind="dense")


def budgets(b):
    table=[]
    detail=[]
    for key,name in ORDER.items():
        def match(k,subset="all"):
            return one(FS+"policies",policy=key,phase="graph",subset=subset,budget=k)
        def number(t):
            return fmt(t,2) if key=="uniform" else str(round(float(t)))
        t=match(2)
        table.append((name,*(number(match(k)["joint"]) for k in (1,2,3,5,8,16)),number(match(2,"pair")["joint"])))
        detail.append((name,*(number(t[k]) for k in ("hit","located","unconfirmed","false","cases")),
                       fmt(t["seconds"]),fmt(t["extra_s"])))
    b.add("changes","fw-budget","多测两个输入，能找到几个回归？",f"""
    每项放行改动有 16 个留出输入。下表为在预算内至少有一处同时满足首轮报警与独立确认的 PR 数。分母是 8。配对列只看有前后数字与精度的子集，按单开发输入放行后有 4 个回归，预算为 2。随机无放回使用精确期望。

    {tab("选择顺序|1|2|3|5|8|16|配对 2",table)}

    ### 每项最多两个，遇首次报警停止

    {tab("顺序|命中|定位|未证实|误报|调用数|耗时 s|额外 s",detail)}

    命中指有回归的 PR 出现报警，定位还要求首个报警点本身获复测确认。未证实计所有首个报警点中未确认的，误报只计没有确认回归的 PR。调用数按被测输入计，每个输入含多次计时。耗时为 22 项合计的进程内准备、核对与首轮计时，未计编译、加载和确认。

    按输出量排序。分支代理用预先登记的路径条件，实际启动用两版捕获图中的核函数、线程块、共享内存等签名，忽略网格尺寸。要先跑完 16 项的准备和检查，额外列给出相对只准备所选输入的成本。**仅凭这里的 8 个反例无法确立通用最优策略。**
    ""","FRAMEWORK_EXEC.md framework_grid.csv framework_strategy framework_policies policies.py",kind="dense")


def overview(b):
    if ready():
        fixed(b)
        paired(b)


def main(b):
    if ready():
        overview(b)
        public(b)
        budgets(b)
        inventory(b)
        lineage(b)
        roster(b)
        validity(b)


def matched(b):
    totals=[]
    keys=[(40941,"有序→选集"),(50362,"默认→快速"),(72225,"第 0→第 1 轴")]
    for p,name in keys:
        q=entries("matched",pr=p)
        assert q and all(yes(x,"valid") for x in q)
        totals.append(("#"+str(p),name,len(q),
                       *(sum(yes(x,k) for x in q) for k in ("gain","harm","alt_gain","alt_harm","same_old","same_new"))))
    def line(p,i):
        x=one(FS+"matched",phase="graph",pr=p,index=i)
        shape=x["n"]+" / "+x["k"] if p==40941 else (
            x["m"]+" × "+x["n"] if p==50362 else x["inner"]+" / "+x["dist"])
        return (shape,*(fmt(x[k],3) for k in ("ratio","alt","old_factor","new_factor")))
    top=[line(40941,i) for i in (2,4,5,13,14,15,0)]
    b.add("mechanism","fw-arguments","只换一个参数，快慢会对调吗？",f"""
    在 3 个 PR 内逐对固定尺寸、数据、精度和代码版本。每个版本单独切换一个参数，用不同进程重抽输入。相同的参数对共享随机种子，检查输入前缀。下面是每侧确认的收益与回归次数。末两列计各自改参后核函数、线程块和共享内存签名相同的对数，不比较网格大小。

    {tab("PR|参数|对数|原赢|原亏|改赢|改亏|旧同|新同",totals)}

    ### #40941 的可选排序

    每组用单行 FP32。第二、三列分别是要求有序结果和仅要求选出最大 k 个时的新旧耗时比。后两列在同一版内用选集耗时除以有序耗时，取三进程中位耗时之比。

    {tab("长度 / k|有序|选集|旧版内|新版内",top)}

    **8,192 取 8** 时，父版启动签名与耗时都基本不变。新版省去结果排序后耗时降至原来的约 58%，两侧由确认回归切换为确认收益。**32,768 取 1** 时，取消排序后仍慢约 56%。仅用最后的排序无法解释这组回归。

    排序选项改变了调用方的输出契约。只对消费无序集合的下游有替换意义。主面板维持原有排序要求，诊断数据不并入主分母。
    ""","FRAMEWORK_EXEC.md framework_paddle.py framework_matched framework_inputs",kind="dense")
    layer=[line(50362,i) for i in (1,5,6,7,8,9,10,11,12,13,14)]
    gather=[line(72225,i) for i in (9,10,11,12,13,14,15,16)]
    b.add("mechanism","fw-branches","选择快速路径会暴露新的边界",f"""
    ### #50362 的 LayerNorm

    以下为 FP16，最后一行是 FP32。前两列比值为默认、打开快速开关时的新旧耗时比。末两列分别在每个版本内算打开与关闭之比。

    {tab("行 × 宽|默认|打开|旧版内|新版内",layer)}

    开关关闭时 24 组均未触发收益或回归判决。打开后出现 15 组收益和 3 组回归。宽度从 511 增至 512 时，同一版内开关的影响从延时增约 27% 变为降约 68%。这项改动默认未通过开发门槛，不能把这 3 组追加为主样本漏检。

    ### #72225 的 Gather

    取 8,192 行中的 4,096 个索引。FP16 输入在最外面加一个长度为 1 的轴，把被索引的维度从第 0 轴改到第 1 轴。扁平数据与输出保持一致。

    {tab("内宽 / 索引|轴 0|轴 1|旧版内|新版内",gather)}

    全部 11 对中，旧版签名都改变，新版签名都相同。两个轴在内宽 7、8 都能复现损失。只更换轴未能消除回归。
    ""","FRAMEWORK_EXEC.md framework_matched framework_inputs framework_nodes",kind="dense")
