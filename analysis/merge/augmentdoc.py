"""What if maintainers add the worst possible workload to their published panel?"""
from book import TABLES,figure,fmt,one,rows,tab
from augment_figure import chart


def focus(b):
    if not (TABLES/"augment_sum_panels.csv").is_file():
        return
    panel=rows("augment_panels",harm=1)
    assert len(panel)==8 and all(t["one_pass"]=="1" and t["strict"]=="1" for t in panel)
    assert [t["pr"] for t in rows("augment_sum_panels",strict_both=1)]==["38602","40941","45312","78409"]
    a=one("augment_panels",pr=11053)
    assert a["panel"]=="18" and a["first_reject"]=="2"
    chart()
    b.add("testing","add-slowest","把最慢的反例放回原表，平均加速仍然达标",f"""
    保留所有可配对公开输入。本机和原报告都满足几何平均加速至少 1.10 倍且没有一项慢逾 20%。后批 9 项有 3 项另有回归，两个新框架的 8 项有 5 项另有回归。现在为每个 PR 挑最能降低本机平均加速的额外输入。

    {figure("merge-augmentation","首轮实测。G 为几何平均加速，T 为父版总耗时除以合并版总耗时。先保留原表，再挑任意非空子集。")}

    **每个 PR 只加一个反例，3 项和 5 项全部仍过平均门槛。** 例如 ORT #11053，初测最慢输入为旧版的 {fmt(a["maximum"])} 倍，与原 {a["panel"]} 项一起算仍加速 {fmt(a["one"],3)} 倍。逐项检查就能报出，换总耗时也降到 1.092 倍。

    **任意加测也有漏检。** 每项 16 个额外输入，穷举 65,535 个非空子集。4 项 Paddle 改动在两种汇总下都始终达标，逐项看却各有确认回归。图中每列独立取最不利的组合，T 按每项各运行一次估算。项目实际 CI 未必按这些规则决策。
    ""","AUGMENT.md AUGMENT_SUM.md augment_panels augment_sum_panels augment_curves augment_sum_curves",kind="dense")


def details(b):
    if not (TABLES/"augment_sum_panels.csv").is_file():
        return
    d=[]
    for a in rows("augment_panels",harm=1):
        s=one("augment_sum_panels",pr=a["pr"])
        d.append((a["pr"],a["panel"],a["losses"],fmt(a["speed0"],3),fmt(a["only"],3),
                  a["first_reject"] or "无",fmt(a["lower"],3),fmt(s["strict_min"],3)))
    b.add("testing","add-limit","两个复测都能排除靠加测拉低整组分数吗？",f"""
    G 为几何平均加速，T 为总耗时之比。只加慢例一列只把后来确认的回归输入加到公开输入上。首拒为 G 首轮低于 1.10 所需的最少新增数。末两列是每种加法都成立的同时下界，包含不加测的情况。两列都用复测。

    {tab("PR|公开数|慢例|原 G|只加慢例|首拒|G 下界|T 下界",d)}

    **如何核实。** 固定加测个数，G 的最小值来自耗时比最大的几项。要求 T 至少 1.10，等价于旧耗时总和的 10 倍减新耗时总和的 11 倍非负。若把所有负贡献加上仍非负，任何子集都达标。检查各自分数时可以选择不同子集。

    复测逐项取耗时比上界、旧耗时下界及新耗时上界，分别在两轮和两份父版计算。按 659 个计划输入、两轮、两侧和五种量校正，31 块取第 4 和第 28 顺位。每个 PR 都有同时下界超过 1.20 的额外输入。#38602 的 G 下界 1.102，接近门槛。

    PyTorch #46170 的 T 初测原本就只有 1.072，不能把拒绝归功于加测。T 用时长中位数，G 用配对比值的中位数。两者都不能用来推断实际部署频率。这里限固定输入清单，每项只加一次。
    ""","augment_inputs augment_sum_inputs augment_panels augment_sum_panels check_augment.py",kind="dense")

    data=[]
    for sample,name in (("later","后批"),("framework","框架")):
        for k in (1,2,4,8,16):
            x=one("augment_sum_summary",sample=sample,subset="all",k=k)
            data.append((name,k,x["harm"],*[fmt(x[j]) for j in ("bad_alarm","bad_mean_miss","bad_sum_miss",
                "bad_both_miss","bad_mean_guard","other_mean_guard")]))
    b.add("testing","add-random","随机加测中，已经报警但仍被整组放行的有多少？",f"""
    每个 PR 无放回补测同样多的输入。把所有子集等权计入，补测完再作判断。下表为 PR 数的精确期望。报警要求额外输入首轮慢逾 20%，且同一输入后来确认。只统计已经显示这个信号却被汇总放行的情况。

    {tab("样本|补测|有慢|报中|G 漏|T 漏|都漏|加限拦|另拦",data)}

    加限要求平均加速达标且每个输入都不能慢逾 20%。末两列为用这条规则拦下的有回归和未确认回归的 PR。后者可能确实没有足够的平均加速。两组 9 和 8 项分别有 9 和 16 个报警，逐个都确认，无额外误报。这个结果限于这两个子集。

    **更严格的公开证据。** 要求原报告和本机每行都加速至少 1.10 倍，后批剩 3 项，未检出回归。扩样剩 6 项，3 项有回归。后三项都是无论怎么补测，两种汇总都达标的案例。各组按 PR 计，输入不代表独立抽样。
    ""","review_panels fw_published_panels augment_summary augment_sum_summary augment_tests augment_sum_tests",kind="dense")

    if (TABLES/"add_one_panels.csv").is_file():
        adjacent(b)


def adjacent(b):
    data=rows("add_one_panels")
    assert len(data)==102 and len(rows("add_one_steps"))==1632
    positive=sorted({int(x["pr"]) for x in data if int(x["events"])})
    assert positive==[11053,46170,122970]
    assert all(t["metric"]=="G" and t["sample"]=="later" for t in data if int(t["events"]))
    q=one("add_one_examples",rule="simultaneous")
    assert q["before_ids"]=="12|13|16" and q["signal_ids"]=="13" and q["added"]=="2"
    rows1=[]
    for pr in positive:
        tests=[one("add_one_panels",pr=pr,metric="G",rule=rule)
               for rule in ("screen","repeated","simultaneous")]
        rows1.append((pr,*(f'{int(t["events"]):,}' for t in tests),
                      *(fmt(100*float(t["prob"]),3) for t in tests)))
    rows2=[]
    for a,title in (("before","原表加 12、13、16"),("after","保留上述各项，再加 2")):
        rows2.append((title,*(fmt(q[a+s],4) for s in ("","_repeat","_limit")),"拒绝"))
    b.add("testing","add-one","保留慢点，只多测一个输入，会从拒绝变成放行吗？",f"""
    可以。PyTorch #46170 的 GroupNorm 保留 3 个公开输入。再测下列组合。13 号在两次复测、两份父版的同时区间下界都比父版慢逾 50%。只加 2 号的 FP32 小输入，平均加速 G 就越过 1.10 倍。逐项上限仍会拦下 13 号。

    {tab("输入|首轮 G|复测 G|同时界|逐项上限",rows2)}

    复测和同时界分别取不利于确认翻转的方向。对加测前的值取最大值和上界，加测后取最小值和下界。六行变七行，13 号的计时完全没有变化。

    {tab("PR|首轮次数|复测次数|同时次数|首轮 %|复测 %|同时 %",rows1)}

    **次数。** 每份原表都考察 524,288 种加一行的方式。计数要求加测前已含报警并在同一行确认的输入，且 G 从低于 1.10 变为达标。复测还要求相同的加法在两轮及两份父版都翻转。同时界沿用第 4、28 位，慢点也要通过同时检查。

    **比例。** 对 16 个补测输入的所有排列，算至少遇到一次对应翻转的比例。同一顺序只记一次。#46170 同时判定仅为 1/7,280，适合说明存在性。没有据此估计实际发生率。

    其余后批 6 项及框架扩样 8 项均没有这种翻转。总耗时加速 T 在两批都没有。#46170 的 T 原表就未达标。始终放行也可能是漏检。
    ""","ADD_ONE.md add_one_examples add_one_panels add_one_steps check_augment.py",kind="dense")
