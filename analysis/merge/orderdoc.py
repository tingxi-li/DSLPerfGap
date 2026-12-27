"""Counterbalanced predecessors, re-evaluated labels and the same two-query choices."""
from book import TABLES,fmt,one,rows,yes,tab

REG={"original":"原记录","two_old":"两旧一新","two_new":"两新一旧","pair":"一旧一新",
     "after_old":"都接旧","after_new":"都接新","self":"各接自身","opposite":"各接对方","balanced":"等权"}
GROUPS=(("predecessor","K–M","all"),("predecessor","原例","trigger"),
        ("predecessor","其余","other"),("preceding_inputs","I、J","all"),
        ("preceding_inputs","I","ggml"),("preceding_inputs","J","ort"))
STRATEGIES={"minimum":"最小","maximum":"最大","extremes":"两端","boundary":"边界","path":"分支","uniform":"随机"}


def main(b):
    if not (TABLES/"order_review_counts.csv").exists():
        return
    pairs=[]
    movement=[]
    for study,name,subset in GROUPS:
        for key,cs in (("old","旧"),("new","新"),("two_old","副本"),("self","前序")):
            s=one(study+"_counts",comparison=key,subset=subset)
            if key in ("old","new"):
                pairs.append((name,cs,s["prs"],s["n"],s["larger"],s["smaller"],s["sensitive_prs"],
                              s["material"],s["material_prs"]))
            else:
                movement.append((name,cs,s["n"],s["sensitive"],s["material"],s["harmed_change"],
                              s["plus2_change"],s["gain_change"],s["reversal"],s["alarm_change"]))
    b.add("testing","pred-method","前一个调用，能否改变同一份代码的计时？",f"""
    固定目标、输入与准备工作，每次计时前额外执行旧或新实现，顺序随机。在每个块中，旧版、新版以及各自副本都经历两种前序。前一次调用在计时外。目标开始前仍重置可变输入并扫过 256 MiB。预热后记录 31 块。

    {tab("组|目标|PR|输入|延长|缩短|受影响 PR|再过 2|对应 PR",pairs,"llrrrrrrr")}

    表中比值是**前次用新 / 前次用旧**。区间下界大于 1.10 为延长，上界小于 1/1.10 为缩短。要求两份相同实现和两个确认进程全部同向。再过 2 要求时间差也在同方向越过 2 µs。原例为 LMDeploy #3465，因早期观察而选入。其余为 K–M 中另外 22 项。

    ### 两组都覆盖开发输入和全部留出输入

    **K–M。** 23 项，在同一抓取环境中固定六张图。各项都采用原来的输入生成器，并核对图节点、输入和可变缓冲。单个测量中仅有一次目标调用。
    **I、J。** 另 27 项。I 保留直接提交，可能包含 CPU 间隙，原日志只保留种子。J 沿用图回放，原有 54 个配置含额外诊断实现，复测只含历史两端。

    同时区间在 K–M 和 I、J 中分别控制。每组按四份目标、两种指标、两侧和两个确认进程校正，均取第 4 至 28 个顺序统计量。依赖独立块的条件假设。观测到的变化可能包括设备状态、内存或调度等因素。
    ""","PREDECESSOR.md PRECEDING_INPUTS.md predecessor_counts preceding_inputs_counts predecessor_effects preceding_inputs_effects",kind="dense")

    example=[]
    for idx,n in enumerate((1,63,64,65,127,128,129),start=1):
        z=lambda regime:one("predecessor_pairs",pr=3465,index=idx,phase=regime)
        y=one("predecessor_effects",pr=3465,index=idx,side="old")
        assert yes(y,"valid")
        example.append((n,fmt(y["old_us"],1),fmt(y["new_us"],1),
                        *(fmt(z(ph)["ratio"]) for ph in ("original","two_old","two_new","self","opposite","balanced"))))
    b.add("testing","pred-contrast","重复旧版当作噪声对照，会影响新旧比值吗？",f"""
    用同一组输入做两次比较。**副本**从各块里旧、旧、新随机排列换成新、新、旧镜像排列。**前序**从每种实现紧接自己换为各自紧接对方。后一种直接利用指定前次调用的测量。

    {tab("组|比较|输入|移动|再过 2|慢变|慢变 2|快变|反转|报变",movement,"llrrrrrrrr")}

    移动指比较后的新旧比值相对原比值的同时区间越过 1.10 或 1/1.10。再过 2 加入差值移动门槛。保守地传播两套区间。后五列单独统计确认回归、再加 2 µs 的回归、确认加速、加速与回归互换、首轮报警的变化个数。阈值标签变化未必有显著移动。

    {tab("长度|前旧|前新|原记录|两旧|两新|自身|对方|等权",example)}

    下表单看 LMDeploy #3465 预填路径。前旧和前新是旧版目标在两种前序后的微秒数，余列为各计时安排的新版 / 旧版。同一块内先对两种前序的时间取平均再算比值，得到等权列。两种测量安排的差异不能直接解释成部署成本。
    ""","PREDECESSOR.md predecessor_pairs predecessor_counts preceding_inputs_counts predecessor_shifts preceding_inputs_shifts predecessor_stats.py",kind="dense")
    admissions(b)
    sensitivity(b)


def admissions(b):
    selections=[]
    moved=[]
    for regime,label in REG.items():
        gates=lambda key:one("order_review_gates",sample="IJKLM",phase=regime,gate=key)
        f=gates("fixed")
        g=gates("anchor")
        h=gates("repeat")
        selections.append((label,g["complete"],g["admissions_changed"],f["n"],f["harmed_prs"],
                           g["n"],g["harmed_prs"],h["n"],h["harmed_prs"]))
        moved.append((label,f["harmed"],f["harmed_added"],f["harmed_lost"],f["plus2"],
                      f["plus2_added"],f["plus2_lost"],f["alarm"],f["gain"]))
    b.add("testing","pred-admission","哪些改动会放行，固定放行后又会发现多少回归？",f"""
    I–M 的 50 项有效改动各有一个开发输入与 16 个留出输入。每一行先要求整组完整，再分别保持原始放行名单、在新计时下重做首轮放行、要求三轮都放行。每种放行后只查相应计时下的留出回归。慢指至少一处确认回归的 PR 数。

    {tab("计时|完整|改放行|原放行|慢|新放行|慢|三轮|慢",selections)}

    变动包括从通过到未通过以及反向变化。都接旧和都接新为两版目标指定相同的前序版本。各接自身和各接对方给两种目标指定不同前序。等权代表两个指定前序的均摊情形。

    {tab("计时|回归|新增|消失|再过 2|新增|消失|报警|加速",moved)}

    下表固定原始放行。单位换成留出输入，各行取本次计时的报警与确认。变动相对原始记录。再过 2 列仅计入确认回归且差值区间也超过 2 µs 的输入。这是对计时设计的敏感性检查，论文主分母和主标签保持不变。
    ""","PRECEDING_INPUTS.md order_review_panels order_review_gates order_review.py",kind="dense")


def metric(regime,policy,labels="retest",target="relative"):
    return one("order_review_counts",target=target,phase=regime,labels=labels,policy=policy,sample="IJKLM")


def display(n):
    return f"{n:.2f}" if not n.is_integer() else str(int(n))


def sensitivity(b):
    rows_a=[]
    rows_b=[]
    for target,title in (("relative","仅相对门槛"),("plus2","再要求超过 2 µs")):
        block=[]
        for ph,name in REG.items():
            d=metric(ph,"uniform",target=target)
            def value(k):
                return display(float(metric(ph,k,target=target)["found"]))
            block.append((name,d["n"],round(float(d["harm"])),*(value(k) for k in STRATEGIES)))
        if target=="relative":
            rows_a=block
        else:
            rows_b=block
    header="计时|PR|有慢点|"+"|".join(STRATEGIES.values())
    b.add("testing","pred-replay","对每种计时重做确认后，哪两项测试能定位回归？",f"""
    在原始放行的 I–M 修改中，仅保留九种计时均有效的完整面板。对同一计时的首轮记录报警，再用该计时后两轮作确认。每项 PR 最多测两个留出输入，遇首次报警停止。只有报警的输入本身被确认才算定位成功。随机列枚举每项 PR 的 240 个不放回有序对，报告定位 PR 数的期望。

    {tab(header,rows_a)}

    上表仅看 20% 相对回归。下表增加绝对差 2 µs，在首轮和确认轮都要求超过该值。两表中有慢点列均为相应规则下含确认回归的 PR 数。

    {tab(header,rows_b)}

    同一行可以比较策略。跨行时，待检出的 PR 和输入都可能发生变化。要判断报警本身是否稳定，需固定确认标签再作一次比较。
    ""","PRECEDING_INPUTS.md order_review_counts order_review_decisions charge_menus",kind="dense")
    changed=[]
    located=[]
    for ph,label in REG.items():
        a=[metric(ph,p,"fixed") for p in STRATEGIES]
        changed.append((label,*(display(float(z["changed"])) for z in a)))
        located.append((label,*(display(float(z["found"])) for z in a)))
    header="计时|"+"|".join(STRATEGIES.values())
    b.add("testing","pred-warning","固定历史确认，首个报警的位置会变吗？",f"""
    仍用同一批完整、原本放行的 PR，每个策略保留相同的两个输入与测试次序，两张表都只看相对门槛。表中数值按 PR 计，随机列为精确期望。

    {tab(header,changed)}

    第一表比较原始首报与新的首报。变化包括新出现、原有消失、同一 PR 仍有报警但位置改变三类。原始记录不报警且这次也无报警，视为一致。

    {tab(header,located)}

    第二表固定原始确认标签，检查新的首报有多少能在原记录中定位到同一输入的回归。这里保留对照口径，不把原始记录当作所有计时场景的真值。重复执行与更换计时安排同时发生。两次结果不一致时，应先区分测试的目标场景。
    ""","PRECEDING_INPUTS.md order_review_counts order_review_decisions order_review.py",kind="dense")
