"""Testing a model operator when only a few call signatures can be measured."""
from math import isclose
from json import loads

from book import fmt, one, rows, tab, figure
from figures import Canvas, pos, TEAL, RUST, GREY, BLUE, INK, PALE, GBG

METHODS={"zero":"零变化","first":"首次出现","minimum":"最小","maximum":"最大","extremes":"大小交替",
         "boundary":"边界","frequency":"频次","volume":"总元素量","uniform":"随机","all":"全部"}
COST="site_time"
POLICY="site_policies"


def costs(m,t="none",n=2,charge="with_capture",prep="evict",pr=""):
    return one(COST,cap=n,charge=charge,budget=t,prep=prep,pr=pr,strategy=m)


def counts(m,n=2,pr="",prep="evict"):
    return one(POLICY,strategy=m,pr=pr,prep=prep,budget=n)


def share(value):
    return fmt(100*float(value),1)+"%" if value else "—"


def contribution(settings):
    """One of the high-leverage examples behind the mean error."""
    sigs=sorted(rows("site_signatures",**settings), key=lambda q:int(q["index"]))
    assert len(sigs)==11 and sum(int(s["count"]) for s in sigs)==49
    c=Canvas("site-volume","BiT 批量 4 的 11 类 GroupNorm 调用对前向耗时的预计贡献",346)
    columns=[(11,"类"),(68,"C × H × W"),(238,"次数"),(335,"元素量 / 百万"),(758,"贡献 / 百分点")]
    for i,(h,name) in enumerate(columns):
        (c.text if i<2 else c.end)(h,23,name,15,GREY,700)
    x=pos(-20,8,367,685)
    for j,s in enumerate(sigs):
        y=51+25*j
        if j in (1,4):
            c.rect(2,y-18,766,24,GBG)
        elif j%2==0:
            c.rect(2,y-18,766,24,PALE,.45)
        v=float(s["contribution_pp"])
        col=RUST if v>0 else TEAL
        c.text(13,y,j,16,INK,700 if j in (1,4) else 400)
        c.text(65,y," × ".join(str(v) for v in loads(s["shape"])[1:]),16)
        c.end(235,y,s["count"],16)
        c.end(332,y,fmt(int(s["count"])*int(s["elements"])/1e6,1),16)
        c.rect(min(x(v),x(0)),y-12,abs(x(v)-x(0)),12,col)
        c.end(758,y,fmt(v,signed=True),16,col,700)
    c.xaxis(x,(-20,-15,-10,-5,0,5),29,316)
    return c.finish()


def predict(b):
    settings=dict(model="bit",pr=1112,prep="evict",batch=4,size=448)
    examples={}
    for m in ("first","maximum","frequency","volume","all"):
        x=one("site_policy_settings",budget=2,strategy=m,**settings)
        assert isclose(float(x["full_pp"]),-16.24265,abs_tol=1e-4)
        examples[m]=[METHODS[m],"、".join(map(str,loads(x["selection"]))) if m!="all" else "11 类",
                     fmt(x["predicted_pp"],signed=True),fmt(x["error_pp"]),
                     fmt(float(x["calibrate_s"])+float(x["capture_s"]))]
    b.add("models","sites-cost-example","同样测两类调用，为什么预测相反？",f"""
    BiT 在 448 像素、批量 4 下调用 49 次 GroupNorm。按形状、步长、精度和算子参数分成 11 类。用筛查轮的真实输入测每类第一次出现的位置。以 **单次新旧时间差 × 调用次数** 估计该类对全网的贡献，未测的类按零处理。下表与图都用留出轮全旧前向耗时 29.03 ms 作分母，仅用于事后换算。

    {figure(contribution(settings),"先按调用顺序编号。浅绿色行表示按总元素量选出的两类，向左节约时间，向右增加时间。")}

    {tab("选择规则|测哪几类|预测变化 / %|绝对误差 / 百分点|计时与准备 / 秒",examples.values(),"llrrr")}

    **全换实测 −16.24%。** 第二大的单次输入有两种形状。若按先后选第 2 类，只测到一次小幅回归。按总元素量会改选第 4 类，覆盖四次明显加速。全测仍有误差，第一次出现的张量未必代表其余位置，单测的执行环境也有差异。这里只解释一个误差较大的例子。
    ""","SITES.md site_signatures site_policy_settings sites_summary",kind="dense")

    active=rows("site_settings",prep="evict")
    assert len(active)==19 and sum(int(r["unique"]) for r in active)==175
    assert sum(int(r["n"]) for r in active)==974
    entries=[]
    for key,name in METHODS.items():
        s=counts(key)
        assert s["eligible"]=="19" and s["local_harm"]=="10" and s["signed"]=="13"
        sign=s["sign_correct"] if key in ("all","zero") else costs(key)["direction_both"]
        if key not in ("all","zero"):
            assert costs(key)["direction_both_n"]=="12"
        entries.append([name,*[fmt(counts(key,pr=r)["error_pp"]) for r in (1112,20331,8935,"")],
                        fmt(s["calibrate_s"],3),share(s["located"]),share(sign)])
    steps=[]
    for n in (1,2,3,5):
        steps.append((n,*[fmt(counts(m,n,prep=p)["error_pp"]) for p in ("evict","repeat") for m in
                              ("volume","uniform","extremes")]))
    b.add("models","sites-cost","预测整模变化和定位局部回归要测哪些调用？",f"""
    3 个 PR、6 个模型的 19 种设置中，974 个调用位置在各自设置内合并为 175 类。每类使用 6 个输入。先在筛查轮选择两类并估计时间差，再用两次留出轮检查。均匀随机不放回，穷举所有组合，先算每个组合的绝对误差，再取期望。每个模型内设置等权，每个 PR 内模型等权，最后 PR 等权。

    {tab("选法|GN|INT8|LN|总误差|计时 / 秒|定位|方向",entries)}

    **误差与耗时。** 前四列是全换的平均绝对误差，单位为百分点。GN、INT8 和 LN 分别对应 #1112、#20331 和 #8935。计时含三路交错测量，不含预热和图捕获。首尾两行是零测量及全部测量的参照。总元素量把误差从随机的 3.73 降至 2.25，三项差值合计约 91% 来自 GN。LN 未获益。

    **定位与方向。** 定位要求当场报警且同类在两轮中都确认回归。在有此类局部回归的 10 项中，优先测最大形状定位率最高。方向仅考察两份旧基线都支持全换超过 ±1% 的 12 项。两列都只涉及 GN 和 INT8。方向对了仍可能高估幅度。

    {tab("最多几类|总量|随机|交替|重复 · 总量|重复 · 随机|重复 · 交替",steps)}

    左侧三列是清缓存准备下的误差，右侧为连续调用。只测一类时，总元素量优先在两种准备下都输给随机。图捕获、调用追踪和测试上限还会影响可用预算。
    ""","SITES.md SITE_TIME.md site_policies site_policy_settings site_time",kind="dense")

    comparisons=[]
    for t in ("0.25","0.5","1","2","5","none"):
        for m in ("volume","uniform"):
            x=costs(m,t)
            comparisons.append(("不限" if t=="none" else t,METHODS[m],fmt(x["completed"]),share(x["overrun"]),
                               fmt(x["spent_s"]),fmt(x["error_pp"]),fmt(costs(m,t,5)["error_pp"]),
                               share(x["located"])))
    b.add("models","sites-budget","测试数量相等，花的时间相等吗？",f"""
    筛查两类时，总元素量优先平均用 0.563 秒，随机用 0.401 秒。为检验这个差异，给定相同时间上限，按实际记录的每类校准时间、预热时间和图捕获时间重放。计入先后顺序，来不及完成的测试照付时间，结果不能进预测。没有任何结果时预测零变化。

    {tab("上限 / 秒|选法|按时完成|超时|支出 / 秒|误差 2|误差 5|定位",comparisons,"rlrrrrrr")}

    误差 2 和 5 分别限制最多测两类、五类，单位为百分点。其余列均限制两类。超时表示已启动的最后一项未能按时完成。支出含该项完整耗时。按时完成列为可用的平均类别数。随机列对每一种可能的完成集合和下一项超时事件精确求期望。

    **1 秒时两类预测的排序反转。** 按总量优先的误差比随机高 0.28 个百分点。BiT 批量 4 的首项耗时 1.17 秒，按此顺序连第一项都无法使用。放宽至 2 秒时，按总量优先的误差低 0.32 个百分点。若只算计时，1 秒时为 4.23 对 3.93，2 秒时为 2.15 对 3.76。

    **使用范围。** 这里不计从模型提取调用、验证数值和进程启动的时间。更换测试顺序也可能改变成本。该事后分析能解释为什么两条建议在不同预算下排序不同。要交给 CI，仍需在其他改动上独立检验。
    ""","SITE_TIME.md site_time.py site_time site_time_settings test_site_time.py",kind="dense")
