"""Which failures can still escape when every observed launch class is tested?"""
from book import TABLES,fmt,one,pct,rows,tab,yes

NAMES={"proxy":"静态分组","functions":"函数与块","grid":"加网格","combined":"再加静态","shape":"相同行列"}


def get(prefix,rule,anchor="none",endpoint="primary",phase="graph",subset="gate"):
    return one(prefix+"_launch_adequacy",rule=rule,anchor=anchor,endpoint=endpoint,phase=phase,subset=subset)


def section(b):
    if not (TABLES/"fw_launch_adequacy.csv").is_file():
        return
    info=[]
    for r in list(NAMES)[:4]:
        for state,name in (("none","补测"),("credit","抵扣")):
            t=get("fw",r,anchor=state)
            assert (t["units"],t["n"],t["affected"],t["changed_g"])==("22","352","8","0")
            info.append((NAMES[r],name,t["k"],t["joint_forced"],t["silent"],fmt(t["joint_avg"]),
                         fmt(t["joint_uniform"]),fmt(t["mean_cost"],1),fmt(t["given_cost"],1)))
    b.add("testing","launch-cover","每类启动至少测一次，保证发现回归吗？",f"""
    给 22 项放行改动的 352 个留出输入分组。每一组在组内随机取一个代表，全部测完。补测要求在留出输入里覆盖每一组。抵扣允许开发测试充当它所在组的代表。比较同一 PR 用相同次数从整个清单随机抽取的结果。

    {tab("分组|方式|次数|必检|可静默|组内|随机|用时 s|随机 s",info)}

    8 项确认回归中，必检要求无论怎么选代表，都有输入首轮报警且同点复现。可静默表示存在测遍各组而没有任何报警的选法。组内和随机均为精确期望。用时统计首轮补测总秒数。实测分组需先准备所有输入。随机列假定已知每项应测几次，不收费获取次数。

    **定义覆盖的粒度很重要。** 函数与块按两版内核名称、线程块尺寸和动态共享内存配对，保留节点数量。加网格进一步匹配网格尺寸，最后加上静态条件。每组只看节点多重集，不能等同于覆盖内核内部所有分支。
    ""","PATH_COVERAGE.md launch_classes.py fw_launch_adequacy fw_launch_coverage framework_runs",kind="dense")

    data=[]
    for p,indices in ((40941,(4,13,14)),(78321,(3,8,10))):
        g=one("fw_launch_classes",pr=p,endpoint="primary",anchor="none",rule="grid",group=indices[0])
        assert tuple(map(int,g["indices"].split("|")))==indices
        for idx in indices:
            t=one("framework_inputs",pr=p,phase="graph",index=idx)
            data.append((p,idx,f'{t["m"]} × {int(t["n"]):,}',t["k"] if p==40941 else "—",
                         *[pct(t[key],1) for key in ("ratio0","ratio1","ratio2")],
                         "是" if yes(t,"alarm") else "否","是" if yes(t,"robust") else "否"))
    cover=one("fw_launch_coverage",pr=40941,endpoint="primary",anchor="none",rule="grid")
    assert cover["alarm_example"]=="1|2|14|6|7|15|16"
    b.add("testing","launch-choice","组内代表恰好没报警，也可能报警却无法复现",f"""
    每个 PR 内下面三个输入的两版启动记录分别一致，网格也相同。百分比为新旧耗时差相对父版。严列要求同时界、绝对增时超过 2 µs、两份分母和重复对照稳定。

    {tab("Paddle|编号|行 × 列|k|初测|复测 1|复测 2|报|严",data)}

    **#40941 可以完全静默。** 16 个留出输入产生 7 组启动。选 1、2、6、7、14、15、16，均不报警。把 14 换成 13，行列数和启动类别不变，却能检出真实慢例。选取静默集合时使用了结果，它只用来说明存在这样的选法。

    **#78321 会报，但未必能在原点复现。** 选编号 3，首轮超过 20%，两次复测不能都确认。另两个代表可以确认。这是同一批历史记录的事后分析。
    ""","fw_launch_classes fw_launch_coverage framework_inputs framework_nodes",kind="dense")
    if (TABLES/"vtrace_launch_adequacy.csv").is_file():
        actual(b)


def actual(b):
    data=[]
    for scope,label in (("gate","放行"),("all","全部")):
        for r,name in NAMES.items():
            z=get("vtrace",r,phase="cold",subset=scope)
            data.append((label,name,z["k"],z["affected"],z["unknown"],z["mixed"],z["joint_forced"],
                         z["silent"],fmt(z["joint_avg"]),fmt(z["joint_uniform"])))
    b.add("testing","launch-actual","把相同的覆盖要求用在真实激活上",f"""
    在分类器回放正式计时前，锁定了同一套计算规则。按 PR 和精度分别分组，保留所有批量 1 的真实调用。一次代表测试只换一次实际输入。没有免费代表。表中为单次图回放。

    {tab("范围|分组|次数|有慢|未知|同组反转|必检|静默|组内|随机",data)}

    未知为没有确认回归且存在缺失或不稳的组合。同组反转表示至少一组有确认的回归和收益。必检要求每种选法都能在同一点报警并确认，静默表示存在完全不报警的选法。末两列为期望定位的组合数，随机项在每项改动和精度上匹配测试次数。

    按函数和块分组时，即使覆盖所有 62 组，放行集合中两组风险都可能没有报警。加上网格能保证两组都有报警且确认，但需要 437 次测试。全体 17 项中，按行列取代表也可能在两组存在回归时保持静默。

    每个缺失的启动签名单独成组。不同位置可能使用相同的计算形状。两种精度、相邻的改动和共享权重的模型不提供独立的发生率估计。
    ""","PATH_COVERAGE.md vtrace_launch_adequacy vtrace_launch_coverage vtrace_launch_classes",kind="dense")
