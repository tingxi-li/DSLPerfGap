"""A representative workload picked using the initial measurements only."""
from math import log2,ceil,floor
from book import TABLES,one,rows,fmt,tab,yes,figure
from figures import Canvas,INK,LINE,GREY,TEAL,RUST,GBG,RBG,NAMES,pos

POLICY={"ratio":"相对降速","delta":"增时 µs","uniform":"均匀随机"}
ORGS={"llama.cpp":"llama.cpp","onnxruntime":"ORT","pytorch":"PyTorch","lmdeploy":"LMDeploy"}


def ready():
    return (TABLES/"confirmation_cards.csv").exists()


def picked():
    a=rows("confirmation_cards")
    assert len(a)==len({t["url"] for t in a})==174
    return sorted((t for t in a if yes(t,"admitted") and int(t["alarms"])>0),
                  key=lambda t:(t["frame"],int(t["pr"])))


def caption():
    suffix="灰叉表示该输入未确认。" if any(not yes(t,"alert_harmed") for t in picked()) else ""
    return ("横轴为新旧耗时比。列出所有首轮有留出报警的已放行 PR。每项只按首轮相对降速选一个输入，"
            "显示其后两轮中较小的中位比。实线为持平，虚线为慢 20%。"+suffix)


def plot():
    chosen=picked()
    plotdata=[]
    for q in chosen:
        dev=1/float(q["speed0"])
        measure=min(float(q["alert_ratio1"]),float(q["alert_ratio2"]))
        assert 0<dev<1 and float(q["alert_ratio0"])>1.20
        org=q["repository"].split("/")[-1]
        org=NAMES.get(q["pr"],ORGS.get(org,org)) if q["frame"] in ("A","B") else ORGS.get(org,org)
        plotdata.append((q["frame"],org+" #"+q["pr"],dev,measure,yes(q,"alert_harmed")))
    step=22
    w=33+step*len(plotdata)
    low=min(-5,floor(log2(min(min(t[2:4]) for t in plotdata))))
    high=max(7,ceil(log2(max(t[3] for t in plotdata))))
    x=pos(2**low,2**high,187,603,log2)
    c=Canvas("alert-replication","按首轮选择最严重的报警，独立复测两轮",w+33)
    c.text(5,19,"来源与改动",15,INK,700)
    c.point(196,14,TEAL,4.7)
    c.text(207,19,"开发输入",15,TEAL,700)
    c.point(319,14,RUST,5.3,"diamond")
    c.text(332,19,"补测输入",15,RUST,700)
    c.end(607,19,"耗时比 · 对数轴",15,GREY)
    c.end(690,19,"开发",15,TEAL,700)
    c.end(770,19,"补测",15,RUST,700)
    c.rect(x(2**low),30,x(1)-x(2**low),w-30,GBG)
    c.rect(x(1.2),30,x(2**high)-x(1.2),w-30,RBG)
    ticks=[2**j for j in sorted(set(range(low,high+1,2))|{0,high})]
    c.xaxis(x,ticks,30,w,1,[f"1/{round(1/t)}" if t<1 else f"{t:g}" for t in ticks],14)
    c.line(x(1.20),30,x(1.20),w,RUST,1.3,"3 3")
    previous=""
    for i,(f,title,dev,value,confirmed) in enumerate(plotdata):
        y=43+i*step
        if previous and f!=previous:
            c.line(5,y-step/2,771,y-step/2,LINE,.9)
        previous=f
        color=RUST if confirmed else GREY
        c.text(5,y+5,f,14,GREY,700)
        c.text(26,y+5,title,15,INK,700)
        c.line(x(dev),y,x(value),y,GREY,1.4)
        c.point(x(dev),y,TEAL,4.4)
        c.point(x(value),y,color,5.5,"diamond" if confirmed else "cross")
        c.end(690,y+5,fmt(dev,3 if dev<.1 else 2),15,TEAL,700)
        c.end(770,y+5,fmt(value),15,color,700)
    return c.finish()


def stat(subset,method="ratio",budget=1,target="relative"):
    return one("confirmation_summary",subset=subset,policy=method,budget=budget,target=target)


def main(b):
    if not ready():
        return
    c=stat("inventory")
    a=picked()
    assert len(a)==int(c["signaled"])
    assert sum(yes(t,"alert_harmed") for t in a)==int(c["located"])
    plot_values=[]
    for t in a:
        low=min(float(t["alert_lo1"]),float(t["alert_lo2"]))
        dt=min(float(t["alert_delta1"]),float(t["alert_delta2"]))
        plot_values.append((f'[{t["frame"]} #{t["pr"]}]({t["url"]})',t["losses"]+" / "+t["n"],
                         t["alarms"],t["alert_index"],fmt(t["alert_ratio0"]),fmt(t["alert_ratio1"]),
                         fmt(t["alert_ratio2"]),fmt(low),fmt(dt),"是" if yes(t,"alert_harm2") else "否"))
    b.add("changes","alert-measure","每个报警的 PR 只追查一个输入，能复现多少？",f"""
    清单中有 {c["admitted"]} 项修改达到本机的开发门槛。把全部 {int(c["n"]):,} 个留出输入先各测一轮，{c["alerts"]} 个报警，涉及 {c["signaled"]} 项。每项只挑首轮耗时比最大的报警，保留后两轮独立复测的结果。选择输入时不看确认轮。表中列出所有有报警的 PR。

    {tab("修改|回归 / 总|报警|索引|首轮|复测 1|复测 2|下界|差 µs|加 2",plot_values)}

    回归和报警均按留出输入数统计。首轮与两轮复测均为新旧耗时比。下界为复测两轮区间下界较小者。差为两轮配对时间差中位数的较小者。加 2 表示相对回归与增时超过 2 µs 同时确认。索引沿用各组原表，开发输入不一定排第一个。

    这里用的是已测完整清单，复核仅面向首轮报警。所有确认标签仍由后两轮重建。该表不统计首轮完全没有报警的 PR。测试预算一节核算在选择复核输入之前已漏掉多少项。
    ""","ALERTS.md confirmation_cards confirmation_inputs confirmation_summary confirm_budget.py",kind="dense")
    cost(b)


def cost(b):
    comparison=[]
    for k,label in (("early","A–F"),("review","I–M"),("inventory","合计")):
        for ph,target in (("relative","相对"),("plus2","加 2")):
            v=stat(k,target=ph)
            show=lambda method,budget:fmt(stat(k,method,budget,ph)["located"],2 if method=="uniform" else 0)
            comparison.append((label,target,v["harm"],v["available"],*(show(p,n) for n in (1,2) for p in POLICY)))
    charge=[]
    for k,label in (("early","A–F"),("review","I–M"),("inventory","去重合计")):
        x=stat(k)
        charge.append((label,x["admitted"],x["n"],x["signaled"],x["false"],x["alerts"],x["extra"],
                       stat(k,budget=2)["extra"],int(x["alerts"])*2))
    demo=[]
    for q in rows("confirmation_inputs",frame="A",pr=13321,alarm=1):
        demo.append((q["index"],fmt(q["ratio0"],3),fmt(q["delta0"],3),
                     fmt(q["ratio1"],3),fmt(q["ratio2"],3),"确认" if yes(q,"harmed") else "未确认"))
    assert len(demo)==2
    b.add("testing","alert-budget","补测清单已跑完，只够复核一两个报警",f"""
    可复核指存在至少一个首轮报警且同一输入也确认回归的 PR。真值与可复核的差距来自首轮漏报。选法有三种。按首轮相对降速从大到小排，按增加的微秒数排，或在报警内均匀不放回抽取。数字 1 和 2 是能复核的不同报警数。末六列是准确定位的 PR 数，随机取精确期望。

    {tab("组|门槛|真值|可复核|相 1|时 1|随 1|相 2|时 2|随 2",comparison,"llrrrrrrrr")}

    单用 20% 相对门槛时，各项复核都需两轮。下表按相对报警列出首轮跑完的输入数和额外复测次数，一次复测指一个配置跑完整轮。误拦是有报警、无确认回归的 PR 数。加 2 规则则要求首轮、确认轮同时超过 2 µs。

    {tab("组|放行|首轮输入|报警 PR|误拦|报警输入|复核 1|复核 2|全复核",charge)}

    {tab("A #13321 索引|首轮比|首轮增时 µs|复测 1|复测 2|结果",demo,"rrrrrl")}

    vLLM #13321 的两个报警会得到不同的复核顺序。这些结果只描述固定输入和计时。已知全部首轮结果所需的代价高于仅补测两项，不能用本表证明某种低成本筛查策略更优。
    ""","ALERTS.md confirmation_summary confirmation_decisions confirmation_inputs",kind="dense")


def number(subset="inventory",gate="admitted",ratio=1.20,minimum="none"):
    return one("criteria_counts",subset=subset,gate=gate,ratio=ratio,minimum=minimum)


def criteria(b):
    if not (TABLES/"criteria_counts.csv").exists():
        return
    levels=("none",2,5,10,20)
    panels=[]
    for frame,name in (("early","A–F"),("review","I–M"),("inventory","合计")):
        for k in (1.1,1.2,1.5,2.0):
            raw=[number(frame,"admitted",k,n) for n in levels]
            panels.append((name,raw[0]["admitted"],fmt(k),*(row["harm"] for row in raw),
                           raw[-1]["repositories"]))
    rowset=[]
    for gate,label in (("admitted","首轮放行"),("repeated","三轮放行")):
        for k in (1.10,1.20,1.50,2.00):
            q=[number(gate=gate,ratio=k,minimum=n) for n in levels]
            rowset.append((label,fmt(k),q[0]["admitted"],q[0]["n"],*(t["cells"] for t in q)))
    changes=[int(z["excess"]) for z in rows("criteria_counts",subset="inventory",gate="admitted")]
    b.add("changes","two-floors","改动必须慢多少，才值得额外复核？",f"""
    固定各组开发门槛，在 4 种相对幅度上分别叠加 5 种绝对增时要求。必须由同一个留出输入在两轮确认中同时满足两个下界。严格大于才计入。第一表统计至少有一个确认回归的 PR，末列限定到增加超过 20 µs 后仍有回归的仓库数。

    {tab("来源|放行|比值|不限|加 2|加 5|加 10|加 20|仓库",panels)}

    第二表汇总全部去重改动，改为数满足同样条件的留出输入。放行标准包括只看首轮或三轮都通过。两表中“不限”仍要求通过相对门槛。绝对差单位均为 µs。

    {tab("开发|比值|放行|留出|不限|加 2|加 5|加 10|加 20",rowset)}

    如果分别取一个 PR 的最大相对变化与最大绝对差，允许两项来自不同输入，以上首轮放行的 20 种组合中最多会多算 {max(changes)} 个 PR。这些阈值只检验结论对口径的敏感性，无法判定某个应用能接受的延迟。
    ""","CRITERIA.md criteria_counts criteria_prs confirmation_inputs native_measurements",kind="dense")

def precision(b):
    if not (TABLES/"simultaneous_counts.csv").exists():
        return
    def counts(rule,subset="inventory"):
        return one("simultaneous_counts",subset=subset,rule=rule)
    def line(name,source):
        g=[source(k) for k in ("early","review","inventory")]
        p,q,w=g
        return (name,p["harm"],q["harm"],w["harm"],w["cells"])
    suite=[line("原判据",lambda k:counts("primary",k))]
    for d in (2,5,10,20):
        suite.append(line("同一输入还需增时 > "+str(d)+" µs",lambda k:
            one("criteria_counts",subset=k,gate="admitted",ratio=1.2,minimum=d)))
    for rule,title in [("screened","首轮区间下界也须超过 1.20"),("both","分先后顺序和前后半段均变慢"),
                       ("joint","全部输入作多重比较校正"),("joint2","校正后还需增时 > 2 µs")]:
        suite.append(line(title,lambda k:counts(rule,k)))
    misses=[v for v in rows("simultaneous_inputs",selected=1,primary=1) if not yes(v,"joint")]
    t,=misses
    assert t["pr"]=="4529" and t["rank"]=="4"
    c=counts("control")
    assert c["n"]=="624" and c["cells"]=="0"
    base=counts("primary")
    assert int(t["planned"])*4==int(t["count"])==8680
    b.add("changes","strict-review","回归结论对计时波动和判据有多敏感？",f"""
    固定同一批 {base["admitted"]} 个放行 PR 和 {int(base["n"]):,} 个留出输入。每一行都从原判据出发，要求在同一输入上成立。前三列分别是早期、后续和合计的回归 PR 数，最后一列计回归输入数。

    {tab("附加要求|A–F|I–M|合计|输入",suite)}

    **顺序与对照。** 每轮取 31 个随机排列的计时块。先按旧版先测或后测分组，再单独检查最早和最晚各 15 个块。每种分组的中位耗时比都须超过 1.20，两轮复测各自满足。I–M 另有重复旧版对照，{c["n"]} 个输入中未确认回归。

    **多重比较。** 把未放行、重复和撤回项也计入校正，涵盖 2,170 个计划输入、两轮复测和相对与绝对两个量。对每个中位数分配 0.05 / 8,680 的单侧尾概率，按二项分布取第 4 小值作下界，即至少 28 个块过线。计时块独立且中位数稳定的假设可能受序列相关影响。本项只检验稳健性。

    **唯一改变的是 [LMDeploy #4529]({t["url"]})。** 在单 token 输入下，两轮中位比均为 {fmt(t["ratio1"],3)}。分别有 {t["above1"]} 和 {t["above2"]} 个块超过 1.20，第二轮校正下界为 {fmt(t["joint_lo2"],3)}。因此保留这项主结果，同时标出证据对判据敏感。
    ""","SIMULTANEOUS.md simultaneous_counts simultaneous_inputs CRITERIA.md FRAME_COUNTS.md criteria_counts",kind="dense")
