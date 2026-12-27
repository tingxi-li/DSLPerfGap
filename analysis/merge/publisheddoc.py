"""The link from developers' own results to individual deployments."""
from book import TABLES, fmt, figure, rows, one, tab
import published_figure
import coat_figure


def ready():
    return (TABLES/"published_models.csv").is_file()


def pr(t):
    return f"[#{t['pr']}]({t['url']})"


def chain(b):
    if not ready():
        return
    records=published_figure.data()
    slow=sum(int(t["loss"])>0 for t in records)
    both=sum(int(t["both"]) for t in records)
    quick=sum(int(t["gain"])>0 for t in records)
    valid=sum(int(t["eligible"]) for t in records)
    assert len(records)==8 and sum(int(t["settings"]) for t in records)==552
    published_figure.chart()
    b.add("models","published-models","原例加速、补测回归，放进模型会怎样？",f"""
    有 8 项改动在作者给出的数字和 A100 上重放的原例中都达标，另测 16 项时又确有回归。我们为这 8 项逐一接入实际模型。**{slow} 项至少在一个设置中确认变慢，{quick} 项至少在一个设置中确认变快，{both} 项同时出现两种结果。**

    {figure(published_figure.FIG,"左侧两列是公开样例的几何平均加速。中间每格一个补测输入，橙色表示比父版慢逾 20%。右侧按各自的模型设置计数，分界为整模增减 1%。")}

    右侧分母包含未定、数值检查未过和对照不稳。552 个设置中有 {valid} 个可比。各行测试的模型和输入不同，不能按整列相加估计回归概率。历史算子替换到真实权重的消费者，计时范围包括完整前向或指定的打分与过滤过程。

    这是已知算子风险后的定向验证。该问题提出时，已有 7 项模型结果。最后补做的是 Paddle #38602 的非末轴 Softmax。三个 TopK 改动来自同一个项目，不能视作三个独立开发团队。
    ""","PUBLISHED_MODELS.md published_models published_deployments augment_panels",kind="dense")


def coverage(b):
    if not ready():
        return
    values=published_figure.data()
    def entry(t):
        return (pr(t),t["models"],t["settings"],t["loss"],t["gain"],t["bounded"],
                t["unresolved"],t["invalid"],t["unstable"])
    b.add("models","published-context","哪些设置可以直接判断，哪些需要保留未定？",f"""
    {tab("PR|模型|设置|慢|快|带内|未定|无效|不稳",[entry(t) for t in values])}

    慢和快分别要求确认增时或减时超过 1%。带内要求整个区间位于 ±1% 内。有效且对照稳定，但区间跨过判定线时保留未定。各案例沿用各自的数值门槛、计时方式和复测设计。

    ### 消费者范围

    * Tile 覆盖 BERT、SSD、T5 等五张执行图。T5 测解码器打分。GroupNorm 覆盖 ResNet、BiT 与 U-Net。PyTorch Softmax 对应语言模型显式注意力路径，未通过数值门槛的设置保留在表里。
    * Paddle Softmax 替换 CoaT Lite 内部对键向量的归一化，以八个头合在一起的布局为主。Gather 使用 14 个图像分类器，计入实际执行查表的设置。缓存掉查表的对照另计。
    * 三项 TopK 接入下一词过滤器。仅计同一 k 的有序结果，保留完整前向和过滤开销。未混入改变输出约定的干预版。

    算子回归和模型测试按同一 PR 对接。原先触发回归的尺寸不一定出现在这些模型里。没有确认慢点的行只说明此处未达到门槛。
    ""","PUBLISHED_MODELS.md DEPLOYMENT_WARNINGS.md BIAS.md WARPER.md COAT.md published_deployments",kind="dense")


def grouping(b):
    if not (TABLES/"coat_transfer.csv").is_file():
        return
    samples=rows("coat_transfer")
    assert len(samples)==60
    def read(mode):
        return [r for r in samples if r["layout"]==mode]
    def outcome(mode,contrast):
        columns=["loss","gain","bounded","unresolved","unstable","invalid"]
        return tuple(sum(q[contrast+"_label"]==c for q in read(mode)) for c in columns)
    names={"together":"合头","split":"分组"}
    rowspec=[(names[k]+" · "+label,*outcome(k,tag)) for k in names
             for tag,label in (("first","第一处"),("rest","其余位置"),("new","全部"))]
    interaction=outcome("interaction","new")
    b.add("models","coat","同一批键向量，如何把八个头交给 Softmax？",f"""
    [Paddle #38602](https://github.com/PaddlePaddle/Paddle/pull/38602) 对非末轴 Softmax 引入新的 CUDA 实现。用 [CoaT](https://arxiv.org/abs/2104.06399) 分类器测试同一项改动，键张量按图像、头、词元和通道排列。模型对每个头的每个通道沿词元维归一化。两版都需要连续存储。

    1. 合头布局将八个头的通道排在同一行。分组布局每个头分开存放，通道为 40 时每四个头一组。两种方法保留同一组归一化对象。
    2. 固定输入和布局，比较历史父版和合并版。每次计入把张量组织成连续存储、恢复输出次序和完整分类前向的时间。
    3. 对 timm 的八个公开权重逐一检查。要求最后一块的每个横向线程都能参与同步。五个 Lite 模型的 86 处全部满足，另三个保留排除记录。

    {tab("布局与替换|慢|快|带内|未定|不稳|无效",rowspec)}

    每行是五个模型各测 FP16、FP32 和批量 1、8，共 20 个设置。固定一组图像，在计时块内计算合头布局的新旧耗时比，再除以分组布局的新旧耗时比。全换时 {interaction[0]} 组比值确认超过 1.01，{interaction[1]} 组低于 0.99。这个交互量比较同一改动的相对影响，不给出两种布局谁更快。
    ""","COAT.md coat_weights.csv coat_sites.csv coat_models coat_transfer",kind="dense")


def layout(b):
    if not (TABLES/"coat_layout_settings.csv").is_file():
        return
    records=rows("coat_layout_settings")
    choices=one("coat_layout_choices",sample="matched",basis="speedup",controls=0,joint=0)
    strict=one("coat_layout_choices",sample="native",basis="speedup",controls=1,joint=1)
    coat_figure.chart()
    assert len(records)==20 and choices["slower"]=="8" and strict["slower"]=="7"
    b.add("models","coat-layout","相对加速更大，合并版整模就更快吗？",f"""
    把 [Paddle #38602](https://github.com/PaddlePaddle/Paddle/pull/38602) 接入五个 CoaT-Lite 分类器。八个头一起处理或分组处理，同样沿词元轴做 Softmax。保持图像和权重相同，整模计入整理和还原张量的开销。固定布局比较 PR，再固定版本直接比较两种布局。

    {figure(coat_figure.FIG,"A 在各自的旧版上计算整模耗时变化，负数更快。B 首轮按相对加速选布局，另两轮直接比较合并版的分组与合头耗时。负数表示分组更快。橙色表示首轮选中的布局更慢。")}

    **同一 PR 的两个问题。** Tiny 用 FP16、批量 1 时，合头慢 2.25%，分组快 48.91%。批量改为 8 时，合头降幅更大，合并版的绝对耗时却高于分组。两种布局起点不同。

    按相对收益选择，20 个设置中有 {choices["faster"]} 个选得更快，{choices["slower"]} 个更慢，{choices["unstable"]} 个对照不稳。星号处两版都与原生 timm 出现首选类别差异。另要求与原生一致、加入对照二进制并作同时校正，仍有 {strict["slower"]} 个选得更慢。这是看到计时后的补充分析，只有一项代码改动。
    ""","COAT.md COAT_LAYOUT.md coat_layout_settings coat_layout_choices coat_transfer",kind="dense")


def layout_check(b):
    if not (TABLES/"coat_layout_settings.csv").is_file():
        return
    detail=[]
    for dtype in ("f16","f32"):
        for batch in (1,8):
            t=one("coat_transfer",model="lite_tiny",batch=batch,dtype=dtype,layout="interaction")
            def fmtval(k):
                z=one("coat_transfer",model="lite_tiny",batch=batch,dtype=dtype,layout=k)
                return fmt(100*(float(z["new_ratio"])-1),2,signed=True)+"%"
            detail.append((dtype.upper().replace('F','FP'),batch,fmtval("together"),fmtval("split"),fmt(t["new_ratio"],3),
                           fmt(t["new_lower"],3)+" 至 "+fmt(t["new_upper"],3)))
    choices=[]
    for basis,name in (("parent","旧版耗时短"),("speedup","相对加速大"),("merge","新版耗时短")):
        x=one("coat_layout_choices",sample="matched",basis=basis,controls=0,joint=0)
        y=one("coat_layout_choices",sample="native",basis=basis,controls=1,joint=1)
        choices.append((name,x["faster"],x["slower"],x["unstable"],y["faster"],y["slower"],y["unstable"]))
    b.add("models","coat-choice","把 PR 的效应和布局的效应分开检验",f"""
    **问题一　更换实现时，哪种布局获益更多？** 每个配对块先取合头布局的新版与旧版耗时比，再除以分组布局的耗时比。比值大于 1 表示分组的相对获益更大。下表为 CoaT-Lite Tiny，各处全换。

    {tab("精度|批量|合头增时|分组增时|比值|同时界限",detail)}

    20 组中两组确认一快一慢，都是表中批量 1。FP16 合头增时超过 1%，改用 2% 门槛后未定。FP32 合头仍确认超过 2%。两种精度都没有超过 5% 的合头回归。

    **问题二　哪种布局最终耗时更短？** 各轮有九批图像，同一批在同一计时块内交换两个布局，计算分组除以合头的耗时。按首轮选一个布局，在另两轮只用新版比较选中与未选中者。切换旧版和新版后，批量 1 的全部十组都从合头更快变成分组更快。

    {tab("首轮依据|选快|选慢|不稳|严格选快|严格选慢|不稳",choices)}

    **比较资格。** 540 个配对批次跨布局核对首选类别和相对 L2。Lite Mini、批量 8、FP16 有一批的两版两种布局都与原生模型首选类别不一致。严格列排除该设置，保留 19 组并使用未改几何的对照构建、320 个尾界的同时校正。若对照不稳，保留该行并暂停判断。

    后两轮没有参与各项选择。比较规则是看到数据后提出的，不能据此估计新模型上的选对概率。
    ""","COAT_LAYOUT.md coat_layout_requests coat_layout_settings coat_layout_choices coat_checks",kind="dense")


def policy(b):
    if not (TABLES/"public_chain_ledger.csv").is_file():
        return
    from neighborsdoc import METHODS, PANELS
    subset=rows("public_chain_ledger",selected=1)
    risk=[x for x in subset if x["model_status"]=="loss"]
    with_loss=[x for x in risk if int(x["edit_all_loss"])]
    units=[x for x in risk if int(x["edit_unit_reversal"])]
    def line(t):
        return (pr(t),t["op"],t["public"],t["loss_inputs"],t["edit_additional"],
                t["edit_all_loss"],t["edit_unit_reversal"],t["loss"],t["gain"],t["settings"])
    b.add("testing","public-chain","从作者样例出发，能找到有整模风险的改动吗？",f"""
    在 17 个同时通过原表与本机门槛的改动中，先只看早期 16 个补测输入里有确认回归的 8 个。**{len(risk)} 个至少有一次整模变慢，{len(with_loss)} 个既有整模变慢，也能从原例仅改一个整数参数找到算子回归。**

    {tab("PR|算子|原例|原慢|新测|慢|±1|整慢|整快|设置",[line(t) for t in subset])}

    原慢是原有 16 项中的回归数。新测是从各自原例编辑出的不同补测输入数，慢指其中确认回归的数目。±1 还要求同一来源在原表与 A100 上都快，只改一个参数一单位就变慢。按目标输入去重。

    **限定在有整模回归的改动。** 其中有 {len(units)} 个能找到 ±1 的直接反转。这一联系只依赖 PR 身份，补测输入与部署中的输入可能不同。整慢与整快按 1% 判定。其余设置还包括无效、漂移和未定。未覆盖的另外 9 项保留在逐项表中。
    ""","PUBLIC_CHAIN.md public_chain_ledger published_models neighbors_panels",kind="dense")
    def item(s,k):
        t=one("public_chain_policies",scope="loss",sample=s,policy=k)
        return tuple(fmt(t[v]) for v in ("alarm","located","replay"))
    def results(s):
        t=one("public_chain_policies",scope="loss",sample=s,policy="uniform")
        return f"{PANELS[s]} {t['n']} 项"
    b.add("testing","public-warn","两个补测能拦下哪些后来在整模上变慢的 PR？",f"""
    每项重跑原表，再测两个额外输入。只纳入至少一个整模设置确认变慢的改动，{results("later")}，{results("framework")}。按原有放行记录确定分母。每个策略独立运行三轮，取每轮命中的 PR 数均值。

    {tab("顺序|后续报警|定位|回放|Paddle 报警|定位|回放",
          [(v,*item("later",k),*item("framework",k)) for k,v in METHODS.items()])}

    报警指补测首次观测到比父版慢逾 20%，定位还要求该输入在全清单的独立复测中确认回归。回放使用清单首轮的同一判据。随机回放给出无放回抽取的精确期望，实测只有每项三次抽签。

    这检验的是能否提醒维护者检查该改动。即使定位也不代表找到了造成整模问题的那个输入。按模型结果筛选后样本很少，未测模型的改动没有用作真阴性。
    ""","PUBLIC_CHAIN.md public_chain_policies public_chain_jobs author_decisions",kind="dense")
    for s in ("later","framework"):
        lines=[]
        for k,v in METHODS.items():
            q=one("public_chain_policies",scope="loss",sample=s,policy=k)
            lines.append((v,*(fmt(q[t]) for t in ("none_on_grid","not_selected","silent","other_alarm",
                                                   "located","new_location","after_gate","stop_s"))))
        b.add("testing","public-miss-"+s,PANELS[s]+"的两次补测，哪一步没找到反例？",f"""
        同一策略内每项改动权重相同。每行前五个数之和等于有整模回归的 PR 数，{results(s)}。三轮实测对相同输入也可能给出不同结果。

        {tab("顺序|表中无|未选|未报|报错点|定位|新点|仍放行|秒",lines)}

        **把漏掉的原因分开。** 表中无指整张补测清单均无确认的算子回归。未选表示清单里有，但拟测的两个都没有。未报表示拟测输入确有回归，实测都没报警。报错点表示两项中有回归，首次报警却落在未经确认的输入上。

        新点和仍放行是定位列的子集，分别要求报警输入在原测量计划中未出现，以及同一进程重放作者的全部原例时仍能达到放行条件。秒为首次报警就停时，这组补测开销之和的三轮均值。实际执行了完整的两项。
        ""","PUBLIC_CHAIN.md public_chain_policies public_chain_jobs author_jobs",kind="dense")
