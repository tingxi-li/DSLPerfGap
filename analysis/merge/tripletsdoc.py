"""Three tests per change on a matched nine-input set."""
from book import TABLES,one,rows,tab,fmt,figure
from figures import Canvas,INK,TEAL,BLUE,GREY,LINE,PALE,GBG

PANELS={"later":"后续组","framework":"Paddle","light":"LightLLM","light_admit":"其中放行"}
NAMES={"power":"2 的幂","symmetric":"对称对照","lower":"较小中心","upper":"较大中心",
       "minimum":"最小优先","maximum":"最大优先","extremes":"两端交替","path":"路径优先","uniform":"均匀随机"}
CENTERS=("lower","power","upper")
MAIN=tuple(PANELS)[:3]


def summary(p,rule="power",domain="fresh",budget=3,endpoint="loss"):
    return one("triplets_panels",panel=p,policy=rule,domain=domain,endpoint=endpoint,budget=budget)


def ready():
    return (TABLES/"triplets_panels.csv").is_file()


def plot():
    c=Canvas("neighbors-triplets","一个 2 的幂及两个参照中心，各取本身与上下相邻的整数。",130)
    for i,(name,n,shade) in enumerate((("较小中心",48,BLUE),("2 的幂",64,TEAL),("较大中心",80,BLUE))):
        u=10+258*i
        c.mid(u+118,21,name,17,shade,700)
        c.line(u+8,38,u+228,38,LINE,1)
        for j in range(3):
            x=u+j*80
            c.rect(x,45,76,44,shade if j==1 else GBG if i==1 else PALE)
            c.mid(x+38,75,n+j-1,22,"white" if j==1 else INK,700)
            c.mid(x+38,116,("第 3 次","第 1 次","第 2 次")[j],15,GREY)
    return c.finish()


def matched(b):
    if not ready(): return
    def stats(p):
        def vals(d):
            q=summary(p,domain=d)
            return (q["prs"],q["sets"],q["ever"],fmt(q["eligible"]))
        return (PANELS[p],*vals("fresh"),*vals("overlap"))
    def paired(p):
        v=summary(p,"symmetric")
        return (PANELS[p],fmt(summary(p)["located"]),fmt(v["located"]),fmt(v["power_only"]),
                fmt(v["other_only"]),fmt(v["difference"],2,signed=True),v["power_better"],v["other_better"])
    b.add("testing","three-match","2 的幂比附近的整数更值得测吗？",f"""
    固定一条公开输入的其他参数，只改一个整数。选一个 2 的幂作为中心 B，另取 3B/4 和 5B/4 为对照。每个中心都测本身、加一、减一。九项都合法，且不超过原值。下图以 B 为 64 演示。

    {figure(plot(),"左、右两组三个数的均值分别比中间组低和高 25%。对称对照等概率选择左或右。数值间隔按测试次序分组显示。")}

    ### 每项 PR 随机选一组九个输入

    {tab("样本|新组涉及 PR|组数|有慢|抽中|重合组涉及 PR|组数|有慢|抽中",[stats(p) for p in PANELS])}

    “新”指该组九项都不在指定旧清单中，含 1,404 个输入。“重合”指至少一项在清单内，含 1,431 个输入。这些 PR 早已入样，两列有重叠。有慢按任一组出现回归计，抽中为每项 PR 只抽一组时，组内有回归的预计 PR 数。LightLLM #1853 缺少全新组，最后一行只保留通过指定门槛的 LightLLM 改动。

    ### 三次预算，只比较全新组的首报定位

    {tab("样本|2 的幂|对称|仅幂|仅对称|相减|幂胜|对称胜",[paired(p) for p in PANELS])}

    前五列为预计定位的 PR 数。首次报警的输入须在另两轮确认慢逾 20%。仅幂或仅对称固定抽到的同一组比较。最后两列按每项 PR 的定位概率比较，严格较高才计一次胜出，平局不计。
    ""","TRIPLETS.md triplets_frame.csv triplets_changes triplets_panels",kind="dense")


def compare(b):
    if not ready(): return
    def values(rule):
        scores=[summary(p,rule) for p in MAIN]
        return (NAMES[rule],*(fmt(t["located"]) for t in scores),*(fmt(t["seconds"],1) for t in scores))
    def sensitivity(rule):
        parts=[]
        for p in MAIN:
            parts.extend((fmt(summary(p,rule,endpoint="plus2")["located"]),
                          fmt(summary(p,rule,endpoint="joint_loss")["located"]),
                          fmt(summary(p,rule,domain="overlap")["located"])))
        return (NAMES[rule],*parts)
    short=("power","symmetric","uniform","extremes","path")
    b.add("testing","three-rules","同样的九个输入，最多再测三个",f"""
    每项 PR 在全新组中等概率选一组，组内用同一种规则补测。表中前三列为预计定位的 PR 数，后三列为各组所有 PR 的预计筛查秒数。均匀随机按九项中不放回抽取的 504 种有序组合精确计算。

    {tab("顺序|后续组|Paddle|LightLLM|后续秒|Paddle 秒|LightLLM 秒",[values(rule) for rule in NAMES])}

    两端交替按逻辑大小从小端开始。路径优先先尝试公开样例没有的静态分组，再按两端交替补齐。计费到首次报警或用尽三次为止，包括首轮校验、准备和该测试的全部计时模式。各仓库的测量程序不同。这里重放顺序，实际运行按进程随机打乱。

    ### 收紧判据或换一批输入

    {tab("顺序|后续加时|校正|重合|Paddle 加时|校正|重合|Light 加时|校正|重合",[sensitivity(r) for r in short])}

    每个样本的三列依次为新组同时要求绝对增时逾 2 µs、新组用同时校正、重合组用常规判据。后者中有 329 项在旧清单里出现过，均重新测量。两清单对应的改动数和形状分布可能不同。

    使用两次确认的四组配对界限，分别以父版与重复父版为分母。每组 31 个计时块，常规界限取第 11 和 21 顺位，同时校正取第 3 和 29 顺位，假设计时块独立。不同规则共享实测值，不能把每次回放当作独立复验。
    ""","TRIPLETS.md triplets_grid.csv triplets_decisions triplets_changes triplets_panels",kind="dense")


def ledger(b):
    if not ready(): return
    table=rows("triplets_changes",domain="fresh",endpoint="loss",budget=3)
    grid=rows("triplets_cells",domain="fresh")
    lookup={(v["pr"],v["policy"]):v for v in table}
    def item(p,pr,first):
        t=lookup[pr,"power"]
        few=[q for q in grid if q["pr"]==pr]
        return (PANELS[p] if first else "",pr,t["sets"],sum(int(v["loss"]) for v in few),
                fmt(t["eligible"]),*(fmt(lookup[pr,z]["located"]) for z in ("power","symmetric","uniform","extremes","path")))
    entries=[]
    for p in MAIN:
        ids=sorted({t["pr"] for t in table if t["panel"]==p},key=int)
        entries.extend(item(p,k,i==0) for i,k in enumerate(ids))
    assert len(entries)==21
    b.add("testing","three-ledger","哪些改动改变了边界测试的成绩？",f"""
    表内只看 156 个全新组。慢为这项改动中确认回归的输入数，每组 9 个。机会为随机选一组时组内有回归的概率，最后五列为在该组内最多再试三次就能定位的无条件概率。每条改动的所有组等权。

    {tab("样本|PR|组数|慢|机会|2 的幂|对称|随机|两端|路径",entries)}

    每个样本里一项改动只占一票。若该项没有任何确认回归，所有定位概率均为零。若出现回归但错误输入先触发报警，仍不算定位成功。保留没有收益的分组有助于核对总数。

    每项最多 8 组。候选按原例和参数顺序去重，按随机次序轮流选择坐标，同组比较的其他参数保持不变。门槛、输入及顺序在本轮计时前已固定。前两个样本的历史结果已知，LightLLM 只有预检记录。
    ""","triplets_candidates.csv triplets_cells triplets_changes",kind="dense")


def transitions(b):
    if not ready(): return
    def fresh(p,k):
        v=one("triplets_centers",panel=p,center=k,domain="fresh")
        return (PANELS[p] if k=="lower" else "",NAMES[k],v["sets"],v["stable"],v["gains"],v["losses"],
                v["forward"],v["reverse"],v["new_names_changed"]+"/"+v["new_names_changed_observed"])
    def check(p,k):
        v=one("triplets_centers",panel=p,center=k,domain="overlap")
        return (PANELS[p] if k=="lower" else "",NAMES[k],v["sets"],v["valid"],v["losses"],
                v["forward"],v["reverse"],v["joint_forward"],v["joint_reverse"])
    b.add("testing","three-turns","中心与相邻值的方向何时相反？",f"""
    每组有三个中心，各有三个输入。组数按中心计，稳要求三个输入都有效且重复父版对照都稳定。快、慢按输入计。快转慢要求中心确认快，任一邻点确认慢。慢转快反向判断。两边都符合时仍只算一次。

    {tab("样本|中心|组数|稳|快|慢|快转慢|慢转快|名字变",[fresh(p,k) for p in MAIN for k in CENTERS])}

    名字变统计三个输入中合并版启动的函数名集合或重复次数不同的组数。分母只含三轮都有一致记录的组。不改名也能改变线程块、网格或函数内分支，改名本身不能解释耗时变化。

    ### 含有旧输入的对照组

    {tab("样本|中心|组数|有效|慢|快转慢|慢转快|校正前向|校正反向",[check(p,k) for p in MAIN for k in CENTERS])}

    最后两列为用同时界限重判的快转慢与慢转快。判断限于这些候选输入，改变一个整数可能同时改变计算量、数组内容或返回个数。三个中心共享同一来源与坐标。
    ""","TRIPLETS.md triplets_runs triplets_triples triplets_centers",kind="dense")
