"""Which performance promise is supported on the full held menu?"""
import json
from math import log2

from book import TABLES, fmt, rows, one, yes, tab, figure
from figures import BLUE, GBG, GREY, INK, LINE, PALE, PAPER, RBG, RUST, TEAL, Canvas, pos

SCOPES={"inventory":"全部","earlier":"A–F","later":"I–M","public":"双达标","repeated":"重复放行"}
TESTS={"mean":"几何平均","sum":"耗时求和","maximum":"单项上限","mean_guard":"几何平均 + 上限",
       "sum_guard":"耗时求和 + 上限","every":"逐项加速"}
REPO={"flashinfer-ai/flashinfer":"FlashInfer","vllm-project/vllm":"vLLM","microsoft/onnxruntime":"ORT",
      "pytorch/pytorch":"PyTorch","InternLM/lmdeploy":"LMDeploy"}


def ready():
    return (TABLES/"retention_summary.csv").is_file()


def condensed(b):
    if not ready():
        return
    table=[]
    for rule,label in TESTS.items():
        line=[label]
        for group in ("inventory","later"):
            r=one("retention_gates",rule=rule,scope=group)
            line.extend([r["allowed"],r["passed_loss"],r["denied_other"]])
        table.append(line)
    x=one("retention_changes",method="both",frame="L",pr=43354)
    y=one("retention_summary",scope="inventory",method="ordinary")
    z=one("retention_summary",scope="inventory",method="joint")
    assert int(z["coexist"])==5
    assert int(y["gain_and_loss"])==int(y["ceiling_contradicted"])==18
    b.add("changes","same-data","已经测完所有输入，平均加速还会掩盖回归吗？",f"""
    125 个放行 PR 中，{y["gate_supported"]} 项在全部额外输入上都能确认加速至少 1.10×。18 项同时有确认加速和回归。现在**测完同一份补充清单**，只改汇总方式。第 0 轮用全部额外输入重新决定是否放行，第 1、2 轮独立复核。

    {figure(hidden(),"几何平均过关却有确认回归的全部七项。每行两个点来自同一轮同一批输入。横轴取对数。")}

    {tab("补测后的条件|全部放行|漏报|误拦|后批放行|漏报|误拦",table)}

    漏报是放行后有确认回归的 PR，误拦是筛下却无确认回归的 PR。全部 125 项中有 18 项回归，后批 39 项有 10 项。后批每项均有 16 个额外输入。

    几何平均要求各输入加速比的几何平均 ≥ 1.10×。耗时求和将各输入旧版中位数求和，再除以新版之和，仍要求 ≥ 1.10×。单项上限要求每项增时 ≤ 20%。逐项加速则要求每项都加速 ≥ 1.10×。

    **整组加速，单项回归。** 图中有 {z["coexist"]} 项即使对两轮复测的上下界一起校正，几何平均仍达标，某个输入仍慢逾 20%。PyTorch [#43354]({x["url"]}) 加入重复旧版后，平均加速下界为 {fmt(x["geo_low"])}×，一个输入的耗时比下界为 {fmt(x["L"])}。

    这是看过数据后的分析。完整筛查在这里能报出全部 18 项，不能保证下一批输入也如此。
    ""","RETENTION.md retention_gates retention_changes retention_summary check_retention.py",kind="dense")


def hidden():
    group=rows("retention_changes",method="ordinary",mean=1,harm=1)
    assert len(group)==7 and all(yes(t,"first_harm") for t in group)
    group.sort(key=lambda t:float(t["worst0"]))
    c=Canvas("same-data","同一份输入清单上，整组几何平均过关却有单项回归",257)
    x=pos(.2,6,194,726,log2)
    c.rect(x(.2),41,x(1/1.1)-x(.2),190,GBG)
    c.rect(x(1.2),41,x(6)-x(1.2),190,RBG)
    c.point(17,17,TEAL,5)
    c.text(31,23,"整组几何平均",16,TEAL,700)
    c.point(181,17,RUST,6,"diamond")
    c.text(197,23,"增时最多的输入",16,RUST,700)
    c.end(725,23,"新 / 旧耗时，越小越快",16,GREY)
    c.xaxis(x,[.25,.5,1,2,4],41,231,1)
    for i,t in enumerate(group):
        label=REPO[t["repository"]]+" #"+t["pr"]
        y=56+i*26
        a,d=1/float(t["mean0"]),float(t["worst0"])
        assert .2<a<=1/1.10 and 1.20<d<6
        c.text(6,y+5,label,16,INK)
        c.line(x(a),y,x(d),y,LINE,2)
        c.point(x(a),y,TEAL,5)
        c.end(x(a)-9,y+5,fmt(a),15,TEAL,700)
        c.point(x(d),y,RUST,6,"diamond")
        c.text(x(d)+10,y+5,fmt(d),15,RUST,700)
    return c.finish()


def summary(b):
    g=one("retention_summary",scope="inventory",method="ordinary")
    def record(group,m,label):
        x=one("retention_summary",scope=group,method=m)
        def tuple3(z):
            return " / ".join(x[z+"_"+v] for v in ("supported","undecided","contradicted"))
        return (label,x["prs"],tuple3("gate"),tuple3("parent"),tuple3("ceiling"))
    data=[record(k,"ordinary",v) for k,v in SCOPES.items()]
    data.extend(record(k,"joint",SCOPES[k]+" · 校正") for k in ("inventory","later","public"))
    data.append(record("later","both","I–M · 双基线"))
    rows2=[]
    for frame in ("inventory","earlier","later","public"):
        q=one("retention_summary",scope=frame,method="ordinary")
        rows2.append((SCOPES[frame],q["held"],*(q["held_"+v] for v in ("gate_supported","parent_contradicted",
            "ceiling_supported","ceiling_undecided","ceiling_contradicted"))))
    b.add("changes","what-travels","未确认回归的 107 项，有多少保住了开发时的加速？",f"""
    107 项没有确认回归，其中 **{g["gate_supported"]} 项**在每个额外输入上都能确认至少 1.10× 的加速。看全部 125 项，{g["gate_contradicted"]} 项有明确的反例，另 {g["gate_undecided"]} 项证据不够。若把要求降到没有任何输入变慢，能确认的有 {g["parent_supported"]} 项。

    {tab("范围|放行|每项 ≥ 1.10×|每项不慢|每项增时 ≤ 20%",data)}

    每格依次为**全部满足 / 未定 / 有反例**。每项都要求两轮确认的区间上界支持。反例要求同一输入的两轮下界都否定该要求。双达标是 I–M 中公开数字和本地复测都通过整组门槛的 9 项。重复放行要求三轮开发门槛都通过。子集相互重叠。

    **下表改按留出输入计数。** 加速指确认至少 1.10×。变慢指确认新旧比大于 1。最后三列以增时 20% 为界，合计等于输入总数。

    {tab("范围|输入|加速|变慢|未超限|未定|超限",rows2)}

    超限的 18 项 PR 各自还能找到至少一个确认加速 ≥ 1.10× 的留出输入。逐输入看有 910 项达标，逐 PR 看只有 34 项始终达标。清单长短和难度各异。

    校正覆盖两轮、两端及后批备份旧版，共 12,008 个单侧界。每次用 31 个配对比中的第 4 和第 28 个。双基线再要求结论对两份旧版都成立。均以同进程内测量组独立且中位数稳定为条件。E 的开发门槛用一组输入，这里仍逐项判定。
    ""","RETENTION.md retention_cells retention_changes retention_summary",kind="dense")


def linked(b):
    focus=rows("retention_changes",method="joint",mean=1,harm=1)
    values=[]
    for r in focus:
        label=f'[{REPO[r["repository"]]} #{r["pr"]}]({r["url"]})'
        assert r["index_L"]==r["first"] and yes(r,"first_harm")
        values.append((label,r["held"],fmt(r["mean0"]),fmt(r["sum0"]),
                       fmt(r["geo1"]),fmt(r["geo2"]),fmt(r["geo_low"],3),fmt(r["L"],3)))
    strict=one("retention_changes",method="both",frame="L",pr=43354)
    inputs=sorted(rows("workload_index",frame="L",pr=43354,in_denominator=1),key=lambda t:int(t["index"]))
    panel=[]
    for q in inputs:
        args=json.loads(q["parameters"])
        if args["total"]!=2**20:
            continue
        v="均分" if args["values"]=="equal" else "首行"
        panel.append((q["index"],f'{args["shape"][0]:,}',v,fmt(q["old_us0"],1),fmt(q["new_us0"],1),
                      *(fmt(q[k],3) for k in ("ratio0","ratio1","ratio2"))))
    b.add("changes","same-data-check","整组加速和单项回归能同时通过复核吗？",f"""
    上一比较中，7 项几何平均放行却有回归。对各 PR 原封不动地复测额外输入。**首轮、求和、复测一和复测二为加速比**，复测两列仍按几何平均。最后两列分别是整组几何平均加速比和单个输入**新旧耗时比**的校正下界。

    {tab("PR|个数|首轮|求和|复测一|复测二|整组下界|单项下界",values)}

    每轮分别对每个输入的耗时比取上界，求几何平均再取倒数。两轮取较小值。单项下界对每个输入取两轮下界的较小值，再选最大。校正后仍有 5 项同时满足整组下界 ≥ 1.10 和单项下界 > 1.20。

    **PyTorch #43354。** 16 个留出输入中，以下 8 个都写入 1,048,576 个索引。首行指全部分给第一行。微秒来自第 0 轮，三轮比值都是新除旧。上下界另用全部 16 项。

    {tab("编号|输入行|分配|旧 µs|新 µs|首轮|复测一|复测二",panel,"rrlrrrrr")}

    只看首行分配，四个旧版调用各约 8 毫秒，主导了求和加速。第 {strict["index_L"]} 项两轮都慢五倍以上。要求对重复旧版也成立，平均加速下界约为 {fmt(strict["geo_low"])}×，这一项的耗时比下界约为 {fmt(strict["L"])}。测的是生成索引的历史实现，输入比例由测试清单决定。
    ""","RETENTION.md LANES.md retention_changes retention_cells workload_index",kind="dense")


def full(b):
    if ready():
        summary(b)
        condensed(b)
        linked(b)
