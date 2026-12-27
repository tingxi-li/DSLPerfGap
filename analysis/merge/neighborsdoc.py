"""One-argument perturbations of the developers' recorded inputs."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
import json
from math import log
from pathlib import Path
from statistics import median
import lightdoc
import unitdoc
import tripletsdoc

from book import Book, ROOT, EXP, TABLES, load, rows, one, fmt, yes, figure, tab
from figures import Canvas, INK, TEAL, RUST, GREY, BLUE, LINE, PALE, RBG, GBG, pos
from typeset import render

MD=ROOT/"analysis/merge_neighbors_zh.md"
PDF=ROOT/"work/neighbors-study.pdf"
PANELS={"later":"后续组","framework":"Paddle"}
NAMES={"10441":"ArgMax","4233":"Transpose","10891":"Transpose","11053":"Tile",
       "46170":"GroupNorm","122970":"Softmax","103314":"Cumsum","115013":"Triu",
       "125362":"深度卷积","32396":"LogSoftmax","38602":"Softmax","40941":"TopK",
       "45312":"TopK","51131":"PReLU","72225":"Gather","77098":"RMSNorm","78409":"TopK"}
METHODS={"uniform":"均匀随机","minimum":"最小优先","maximum":"最大优先","extremes":"两端交替",
         "unit":"加减一","boundary":"边界优先","path":"新路径优先","small":"参数最小值"}
N={"later":9,"framework":8}


def ready(author=False):
    name="author_summary" if author else "neighbors_bounds"
    return (TABLES/(name+".csv")).exists()


def summary(sample,edits="all",gate="fixed",mode="primary"):
    return one("neighbors_summary",sample=sample,edits=edits,gate=gate,mode=mode)


def budget(s,rule,k=2,kind="count"):
    return one("neighbors_budgets",sample=s,policy=rule,kind=kind,limit=k)


def actual(s,rule,k=2,kind="count",method="actual"):
    return one("author_summary",sample=s,policy=rule,method=method,kind=kind,limit=k)


def plans(s):
    return rows("neighbors_panels",sample=s,primary=1)


def total(seq,k):
    return sum(int(r[k]) for r in seq)


def ntest(q,k):
    return f"{int(q[k])}/{q['changes']}"


def both(string):
    return "、".join(f"{PANELS[s]} {string(s)}" for s in PANELS)


@lru_cache(maxsize=None)
def sources():
    return {r["pr"]:r["url"] for r in load(EXP/"neighbors_origins.csv")}


def pr(p):
    return f"[#{p}]({sources()[p]})"


def proximity():
    """Every line retains the same panels, one count per PR."""
    c=Canvas("neighbors-counts","每个样本中，收紧反转条件后留下的改动数",239)
    axes=[("至少一个补测输入回归","all","loss_prs"),
          ("能追溯到一条有收益的原例","all","reversal_prs"),
          ("与该原例相差一格","unit","reversal_prs"),
          ("同一对输入通过同时校正","unit","joint_reversal_prs"),
          ("校正后还多花逾 2 µs","unit","joint_reversal2_prs")]
    c.text(5,20,"条件逐行收紧",16,INK,700)
    for col,s in enumerate(PANELS):
        left=267+col*262
        c.text(left,20,f"{PANELS[s]}  ·  {N[s]} 项 PR",16,INK,700)
        last=N[s]
        for i,(label,menu,field) in enumerate(axes):
            y=37+39*i
            if col==0:
                c.text(5,y+15,label,16,INK)
            u=int(summary(s,menu)[field])
            assert 0<=u<=last
            last=u
            for j in range(N[s]):
                c.rect(left+j*22,y,18,18,(RUST if i==2 else BLUE) if j<u else PALE)
            c.end(left+235,y+15,u,17,RUST if i==2 else INK,700)
    return c.finish()


def focus(b,first=False):
    if not ready():
        return
    head="把公开输入的一个参数加减一，会发生什么？"
    u=[summary(s,"unit") for s in PANELS]
    assert sum(int(r["destinations"]) for r in u)==967
    assert sum(int(r["links"]) for r in u)==975
    assert len(sources())==17
    def block(s):
        t=summary(s,"unit")
        return (PANELS[s],N[s],summary(s)["origins"],t["links"],t["destinations"],t["reversal_origins"],
                t["reversal_destinations"],t["reversal_prs"])
    b.add("start" if first else "changes","nearby",head, f"""
    先在论文的后续组中取 9 项改动，另取 8 项 Paddle 改动。按作者给出的数字和 A100 上的历史实现复测，两次都达到研究门槛。**从他们的 171 个输入出发，每次只改一个整数参数。** 去重后补测 2,284 个输入。这里新增的是输入，PR 数保持不变。

    {figure(proximity(),"每个色块计一项改动，按数量排列。各行都保留同一组 PR 作为分母。原例指有作者数字的输入。")}

    **逐对判反转。** 一条原例的公开加速至少 1.10 倍，新一轮实测也确认加速。仅把其中一个参数增减一，合并版便比父版慢逾 20%。满足这三条的改动有 {both(lambda s:ntest(summary(s,"unit"),"reversal_prs"))}。

    {tab("样本|PR|原例|加减一配对|新输入|反转原例|反转输入|涉及 PR",[block(s) for s in PANELS])}

    同一输入有时能由多条原例产生。表中“新输入”按每项 PR 内去重计数。在全部 975 对加减一的比较中，仅有 967 个不同的补测输入。改一个维度不一定只多一个元素，改变 TopK 的 k 还会影响输出个数。
    ""","NEIGHBORS.md neighbors_origins.csv neighbors_summary neighbors_links",kind="dense")


def detail(b):
    def data(s):
        for t in plans(s):
            p=t["pr"]
            prev=one("augment_panels",pr=p)
            assert t["public"]==prev["panel"] and t["sample"]==s
            yield (pr(p)+" "+NAMES[p],t["public"],t["fast"],prev["losses"],t["additional"],
                   t["loss"],t["all_reversal"],t["unit_reversal"])
    def transition(s):
        values=plans(s)
        old={r["pr"] for r in rows("augment_panels",sample=s) if yes(r,"harm")}
        now={t["pr"] for t in values if int(t["loss"])}
        return f"{PANELS[s]}原有 {len(old)} 项，新清单检出其中 {len(now&old)} 项，另检出 {len(now-old)} 项"
    header="PR 与算子|原例|确认快|旧清单慢|补测数|慢|反转|加减一"
    b.add("changes","nearby-panel","与原来每项 16 个留出输入相比",f"""
    旧清单和补测清单都按不同输入计数。原例中的“确认快”还要求该行公开加速达到 1.10 倍。反转一栏要求能追溯到同一条确认快的原例。最后一栏再要求参数只增减一。

    ### llama.cpp、ONNX Runtime 和 PyTorch

    {tab(header,data("later"))}

    ### Paddle

    {tab(header,data("framework"))}

    按 PR 计，{transition("later")}。{transition("framework")}。两份清单的输入数与覆盖区域不同，不能把增减解释为同等预算下的优劣。
    ""","augment_panels neighbors_panels neighbors_grid.csv",kind="dense")


def bound(b):
    menus={"unit":"加减一","increment":"只加一","decrement":"只减一","unit_shape":"形状加减一",
           "unit_arity":"数量加减一","unit_outside":"原网格外加减一","half":"减半","small":"参数最小值",
           "boundary":"2 的幂附近","all":"全部补测"}
    def view(k):
        t=one("neighbors_bounds",sample=k[0],edits=k[1],pr="panel")
        return (t["destinations"],t["reverse_usual_prs"],
                t["reverse_established_prs"]+" 至 "+t["reverse_outer_prs"])
    def entry(k):
        return (menus[k],*view(("later",k)),*view(("framework",k)))
    b.add("changes","nearby-bounds","未见反转时，能排除多大的风险？",f"""
    每行统计一类修改后的不同输入数，再按 PR 数列出常规反转，以及用同一组同时界限仍能成立和未被排除的数量。两组分母分别为 9 和 8。各类输入可以重叠。

    {tab("改动参数|后续输入|反转|范围|Paddle 输入|反转|范围",[entry(k) for k in menus])}

    ### 怎样读范围

    下端要求原例与补测输入都通过同时校正。上端保留不能排除的改动。只有公开收益不足、原例确定达不到收益要求，或补测输入可排除增时逾 20%，才排除这一对。**一个 PR 的所有候选对都被排除，才把它移出上端。** 校验不通过或对照不稳定的输入不提供排除证据。

    形状包括行数、列数、通道数与空间维。数量包括返回个数、索引个数与复制倍数。原网格外指未见于该组最初的测试输入。减半向下取整并保留允许的最小值。边界取不超过原值的最大 2 的幂及其相邻值。

    范围只约束这批输入及配置下的确认中位数，依赖计时块独立等假设。不能据此推断其他修改或用户请求上的反转率。
    ""","NEIGHBORS_LIMITS.md neighbors_bounds neighbors_limits.py",kind="dense")


def checks(b):
    def line(s,mode,gate):
        u=summary(s,"unit",gate,mode)
        v=summary(s,"all",gate,mode)
        return (PANELS[s],{"primary":"主口径","direct":"普通调用","graph":"图回放"}[mode],
                {"fixed":"固定","replay":"再放行","repeat":"全通过"}[gate],u["changes"],v["loss_prs"],
                v["reversal_prs"],u["reversal_prs"],u["reversal2_prs"])
    def guard(s):
        v=summary(s)
        seq=plans(s)
        valid=total(seq,"stable_public")
        return (PANELS[s],v["origins"],valid,v["destinations"],v["valid"],v["stable"],v["eligible"])
    b.add("changes","nearby-gate","换计时方式或重新筛选，结论如何变化？",f"""
    固定组保留上次两道门槛都通过的 PR。再放行组要求本次首轮也达标，且所有原例都稳定。全通过组更严格，三个进程的结果分别对两份父版都达标。**不能以新一轮的结果改写原录取名单。**

    {tab("组|计时|筛选|PR|有回归|配对反转|加减一|再加 2 µs",
        [line(s,m,g) for s in PANELS for m,g in [("primary","fixed"),("primary","replay"),("primary","repeat"),("direct","fixed"),("graph","fixed")]])}

    主口径在 llama.cpp 用普通调用，其他 PR 用 CUDA 图。每一行都用同一计时方式判断原例和补测。最后一列要求加减一的同一对输入，补测项还要多花逾 2 µs。

    ### 主口径下的有效性

    {tab("组|原例|稳定|补测|有效|稳定|原例确认快",[guard(s) for s in PANELS])}

    通过全部数值检查才算有效。两轮确认中，父版和父版重复调用的中位耗时比都在 1/1.05 到 1.05 内，或绝对差小于 2 µs，才视作稳定。最后一列同时要求公开与本机达到逐例加速门槛。
    ""","neighbors_summary neighbors_panels neighbors_inputs",kind="dense")


CHOICES={"held":"只抽原清单","half":"两份各抽一半","edited":"只抽新增清单"}


def allocation(s,key,cap=16,rule="loss"):
    return one("balanced_summary",sample=s,budget=cap,rule=rule,design=key)


def allocation_plot():
    from math import ceil
    c=Canvas("neighbors-mix","随机抽取同样多的输入，首次报警能准确定位回归的平均改动数",276)
    colors=(INK,TEAL,RUST)
    marks=("square","circle","diamond")
    budgets=(2,4,8,16)
    for j,desc in enumerate(CHOICES.values()):
        x=307+160*j
        c.point(x,15,colors[j],5,marks[j])
        c.text(x+12,20,desc,15,colors[j],650)
    c.text(0,20,"首次报警能定位的 PR 数",16,INK,650)
    high=ceil(max(float(t["located"]) for t in rows("balanced_summary",rule="loss")))
    high=max(1,high)
    bottom,top=219,67
    for col,s in enumerate(PANELS):
        left=col*400+34
        c.text(left,51,f"{PANELS[s]}  ·  {N[s]} 项改动",16,INK,650)
        for n in range(high+1):
            y=bottom-(bottom-top)*n/high
            c.line(left,y,left+325,y,LINE)
            c.end(left-9,y+5,n,14,GREY)
        for i,k in enumerate(budgets):
            x=left+16+97*i
            c.mid(x,bottom+21,k,14,GREY)
        c.mid(left+162,bottom+48,"每项 PR 的补测上限",14,GREY)
        for j,key in enumerate(CHOICES):
            prev=None
            for i,k in enumerate(budgets):
                x=left+16+97*i+8*(j-1)
                n=float(allocation(s,key,k)["located"])
                y=bottom-(bottom-top)*n/high
                if prev:
                    c.line(*prev,x,y,colors[j],2.5)
                c.point(x,y,colors[j],5.5,marks[j])
                prev=x,y
    return c.finish()


def balanced(b):
    if not (TABLES/"balanced_summary.csv").is_file():
        return
    old=rows("balanced_held")
    assert len(old)==272 and total(old,"loss")==total(old,"original_loss")==25
    assert all(t["loss"]==t["original_loss"] for t in old)
    def body(s):
        for j,(k,name) in enumerate(CHOICES.items()):
            t=allocation(s,k)
            yield (PANELS[s] if not j else "",name,fmt(t["coverage"]),fmt(t["alarm"]),fmt(t["located"]),
                   fmt(t["unconfirmed"]),fmt(float(t["tests"])/N[s],1))
    def overlap(s):
        t=allocation(s,"held")
        return f'{PANELS[s]}有 {t["held_only"]} 项只在原清单回归，{t["edited_only"]} 项只在新增清单回归，{t["both"]} 项两边都有'
    b.add("testing","nearby-mix","测试次数相同，原清单和单参数增测怎样分配？",f"""
    对同一批改动，原清单每项有 16 个留出输入。单参数增测中有 9 个输入与原清单重合，另有 4 个以前测过。剔除后，新增清单剩 2,271 个输入。用相同的双对照规则复核，原清单中 25 个回归输入的判定不变。**{overlap('later')}。{overlap('framework')}。**

    {figure(allocation_plot(),"从两份清单内分别无放回抽样，选中的输入合并后打乱。每个点是固定现有计时后对随机顺序求得的精确期望。")}

    ### 每项上限 16 个输入，如何从覆盖走到定位？

    {tab("样本|补测分配|覆盖|报警|定位|报警未确认|平均测几次",[t for s in PANELS for t in body(s)],"llrrrrr")}

    覆盖是抽中的全部输入至少含一项回归。按首个报警就停，若该输入确认回归才算定位。前三项分别计 PR，最后一列按每项 PR 计实际测试次数的期望。次数上限相同，各输入的成本、分布和采集时间可不同。
    ""","BALANCED.md balanced_held balanced_overlap balanced_summary balanced_mass",kind="dense")


def allocation_details(b):
    if not (TABLES/"balanced_changes.csv").is_file():
        return
    def panel(s):
        items=[]
        for t in plans(s):
            p=t["pr"]
            u={v["design"]:v for v in rows("balanced_changes",pr=p,budget=16,rule="loss")}
            r=u["held"]
            items.append((pr(p),r["held_loss"],r["edited_inputs"],r["edited_loss"],
                          *(fmt(100*float(u[k]["located"]),1) for k in CHOICES)))
        return tab("改动|原 16 项慢|新增数|新增慢|只原|各半|只新增",items)
    def strict(s,rule):
        return "、".join(fmt(allocation(s,k,rule=rule)["located"]) for k in CHOICES)
    b.add("testing","nearby-split","改动逐项看，哪份清单有机会检出？",f"""
    只数独立输入。后三列是每个 PR 定位到回归的概率，单位为 %。总预算 16 个，其中原清单分别分到 16、8、0 个输入。无确认回归的改动也参与统计。

    ### llama.cpp、ONNX Runtime 和 PyTorch

    {panel("later")}

    ### Paddle

    {panel("framework")}

    维持报警规则，收紧确认条件。要求额外耗时超过 2 µs，三种分配能定位的 PR 数依次为后续组 {strict("later","plus2")}，Paddle {strict("framework","plus2")}。换用同时界限，分别为 {strict("later","joint_loss")} 和 {strict("framework","joint_loss")}。
    ""","BALANCED.md balanced_changes balanced_summary",kind="dense")


def screening(b):
    if not ready():
        return
    def entry(policy,s):
        r=budget(s,policy)
        return fmt(r["located"]),fmt(r["unsupported"]),fmt(r["seconds"],1)
    def random(s):
        r=budget(s,"uniform")
        return f"{r['located_lo']} 至 {r['located_hi']} 项"
    menus=load(EXP/"neighbors_order.csv")
    def added(s):
        prs={v["pr"] for v in plans(s)}
        return len({v["pr"] for v in menus if int(v["additional"])>0 and v["pr"] in prs})
    assert [added(s) for s in PANELS]==[2,7]
    b.add("testing","nearby-cost","从原例出发，只再测两项能定位几个 PR？",f"""
    依次补测，第一次发现合并版增时逾 20% 就停止。**定位要求报警的这个输入也通过两次独立确认。** 在全部补测中有确认回归的 PR 为 {both(lambda s:ntest(summary(s),"loss_prs"))}。误拦按整份补测清单上没有确认回归却报警的 PR 计。秒数合计全组筛查时间。

    {tab("补测顺序|后续定位|误拦|秒|Paddle 定位|误拦|秒",
         [(name,*entry(k,"later"),*entry(k,"framework")) for k,name in METHODS.items()])}

    随机为无放回抽取的精确期望。固定现有清单，为每个 PR 独立随机排序一次，定位数量的中间 95% 范围为 {both(random)}。它只反映选输入的随机性。

    ### 测试顺序什么时候真的不同？

    已公开的原例覆盖了许多执行类别。后续组只有 **2/9**、Paddle 有 **7/8** 能靠这些参数变化补到新类别。其余改动的路径优先和两端交替是相同顺序。类别由输入参数推测，未用硬件计数器。

    加减一先按固定顺序把每个参数加一，再尝试减一。边界优先测试不超过原值的 2 的幂及其相邻值。参数最小值每次只缩小一个参数。三种顺序各自用完优先项后都按大小两端交替补齐。
    ""","NEIGHBORS_BUDGET.md neighbors_order.csv neighbors_budgets",kind="dense")


def budgets(b):
    def grid(s,unit,xs):
        def item(rule):
            rec=[budget(s,rule,n,unit) for n in xs]
            return (METHODS[rule],*[fmt(t["located"]) for t in rec],
                    fmt(rec[2]["over" if unit=="seconds" else "unconfirmed"]))
        last="1 秒超时" if unit=="seconds" else "5 次未确认"
        bounds="|".join(f"{n:g}" for n in xs)
        return tab(f"顺序|{bounds}|{last}",[item(k) for k in METHODS])
    for unit,xs in (("count",[1,2,5,10,20]),("seconds",[.1,.25,1.,5.,30.])):
        elapsed=unit=="seconds"
        title="给每项 PR 相同秒数" if elapsed else "给每项 PR 相同测试次数"
        intro=("每次有剩余时间才开始下一项。超时仍计入完整费用，超时后才报警不算检出。最后一列列出 1 秒限制下最后一项超时的 PR 数。"
               if elapsed else "补测上限为每个 PR 的不同输入数。最后一列给出最多测 5 个输入时，确有回归却在另一条未确认输入上先报警的 PR 数。")
        note=("随机列采用每个 PR 各 8,192 次独立无放回排列，各时限共享排列。两组定位数量的最大蒙特卡洛标准误为 "+
              fmt(max(float(t["mc_se"]) for t in rows("neighbors_budgets",kind=unit)),4)+" 项。"
              if elapsed else "随机列按均匀无放回精确计算。测试成本包括两种调用方式、输入准备、图捕获及校验，不含进程启动、预检或确认。")
        b.add("testing","nearby-"+unit,title,f"""
        表内为定位到的 PR 数。{intro}

        ### 后续组　有回归的改动共 {summary("later")["loss_prs"]} 项

        {grid("later",unit,xs)}

        ### Paddle　有回归的改动共 {summary("framework")["loss_prs"]} 项

        {grid("framework",unit,xs)}

        {note} 这些表回放首轮的实测报警与费用，没有假定每个输入的成本相等。
        ""","neighbors_budgets neighbors_budget_prs neighbors_budget.py",kind="dense")


def procedure(b):
    b.add("audit","nearby-design","怎样复核每个改动和每条反转？",f"""
    [后续组](../experiments/merge/REVIEW_EVIDENCE.md)按开发者给出的操作级数据匹配历史实现。[Paddle](../experiments/merge/FW_EVIDENCE.md)使用文字表格和截图中相同算子的前后数字。两组均要求公开样例的加速比几何平均至少 1.10 倍，且单项耗时比不超过 1.20。A100 上按相同门槛通过后纳入。归一化的输入参数不一定等于整个应用接口。这里模拟一种审查决定。

    ### 从输入清单到计时

    1. 每条原例只变动一个整数，记录 3,668 次尝试。排除不变、超出定义域和指向其他原例的情况后，保留 3,017 次提议。合并同一对原例与目标，得到 2,422 对。再合并相同目标，补测 2,284 个输入。2,271 个在原研究网格中未出现。其余 13 个均重新测量。
    2. 每个 PR 单独预检。三轮新进程分别打乱输入次序，每个输入、每种模式测 31 块。块内随机排列合并版、父版及父版的重复调用等。每次计时前写 256 MiB，按块计算比值和绝对差。在同一轮用相同种子，不保证改变形状后张量内容相同。
    3. 第 0 轮只报警。第 1、2 轮分别对两份父版确认。常规下界和上界取 31 个配对值的第 11 和 21 个。确认回归要求四个下界都大于 1.20。确认加速要求四个上界都小于 1/1.10。用第 3 和 29 个作同时界限，覆盖 2,455 个输入、两种模式、两个父版、两轮、比值和差值、两个方向，共 78,560 个端点。

    ### 查原始数据

    先在配对表看 PR、原例 source、补测 target。source 指向原始研究，origin 和 target 使用本轮编号。每个原始日志按 PR 和轮次命名。用标准库复核脚本可从 51 个计时进程和 17 个预检重新计算。检查记录支持同一测量环境与数值门槛下的判断。

    A100-SXM4-40GB，固定 SM 1,215 MHz，PyTorch 2.8.0+cu126，NVCC 12.8.93。只测前向。GH200 和 RTX 6000 Ada 尚无数据。
    ""","NEIGHBORS.md neighbors_edits.csv neighbors_runs CHECK_NEIGHBORS.md check_neighbors.py",kind="dense")


def real(b):
    if not ready(True):
        return
    def entry(s,k):
        replay=actual(s,k,method="replay")
        observed=actual(s,k)
        same=actual(s,k,1.,"fraction")
        return (fmt(replay["located"]),fmt(observed["located"]),fmt(same["located"]))
    def cost(s):
        r=rows("author_jobs",sample=s)
        return (f"{fmt(median(float(t['seconds']) for t in r))} 秒")
    b.add("testing","nearby-observed","真的在原表后追加两个测试，回放结果能复现吗？",f"""
    对每个 PR、每种顺序分别启动进程，跑完作者的全部原例，紧接着跑两个补测。三轮共 **408 个进程**，每轮内固定原例输入和顺序。同一轮里，同一输入的父版和合并版计时次序在策略间一致。只用另一次实验的两轮复测作确认。

    {tab("策略|后续回放|实测|限时实测|Paddle 回放|实测|限时实测",
          [(name,*entry("later",k),*entry("framework",k)) for k,name in METHODS.items()])}

    表中是定位到回归的 PR 数。按三轮平均，每个 PR 权重相同。回放和实测采用相同的两个补测输入，首次报警就停。随机行也只用这三次实际抽到的输入，不宜据此给随机策略排名。

    **限时实测**再要求报警时补测总耗时不超过本进程原例计时与校验的总和。原例本身的中位成本为 {both(cost)}。成本含两种计时和数值检查。超时的完整输入仍计费。

    本轮输入另取随机种子。因此回放与实测差别可来自输入值、运行次序、设备状态等，不能直接归因于次序。
    ""","AUTHOR_ORDERS.md author_order_plan.csv author_summary author_jobs",kind="dense")


def actual_detail(b):
    def item(s,k):
        r=actual(s,k)
        at=actual(s,k,1.,"fraction")
        t=actual(s,k,.25,"fraction")
        u,v=[actual(s,k,s0,"seconds") for s0 in (.25,1.)]
        return (METHODS[k],fmt(r["admitted"]),fmt(r["admitted_located"]),fmt(u["located"]),fmt(v["located"]),
                fmt(t["located"]),fmt(at["over"]),fmt(100*float(r["median_ratio"]),1)+"%")
    def panel(s):
        return tab("顺序|过门槛|且定位|.25 秒|1 秒|25%|超时|中位占比",[item(s,k) for k in METHODS])
    b.add("testing","nearby-elapsed","固定秒数和按原例耗时追加预算",f"""
    前两列是实测时重新通过整组门槛的 PR 数，以及其中两次内定位到回归的数量。之后三列回到原先固定的名单，分别按 0.25 秒、1 秒和原例成本的 25% 限时，均最多测两次。各列分别按三轮取平均。

    ### 后续组

    {panel("later")}

    ### Paddle

    {panel("framework")}

    超时指追加与原例耗时相等的预算，仍会超时的平均 PR 数。中位占比为不限时间时每次补测开销相对原例总开销的中位数，首次报警即停。追加输入少，未必能限制额外时间。
    ""","author_summary author_decisions author_report.py",kind="dense")


def guard_page(b):
    if not (TABLES/"topk_guard.csv").is_file():
        return
    data=rows("topk_guard")
    assert len(data)==213
    def example(i):
        original,=[x for x in data if x["slot"]==str(i) and x["arm"]=="original"]
        name="整表" if i<3 else "预检" if i==3 else "补测"
        return (name,str(i),original["previous"],original["lane"],original["predicted"],original["old_indices"],
                original["old_values"],original["new_indices"])
    def verification(mode):
        x=[v for v in data if v["arm"]==mode and int(v["slot"])>=7]
        assert len(x)==64
        name={"original":"原值","minus1":"只改 −1","minus2":"只改 −2"}[mode]
        def count(s):
            return sum(int(t[s])>0 for t in x)
        return (name,len(x),count("predicted"),count("old_indices"),count("new_indices"),
                count("old_match"),count("aa_match"),count("new_match"))
    rejected=[t for t in rows("author_inputs") if t["valid"]=="0"]
    assert {(t["pr"],t["index"]) for t in rejected}=={("40941","6")}
    matches=sum(yes(t,a+"_match") for a in ("old","aa","new") for t in data)
    b.add("mechanism","nearby-topk-guard","有一次通过的补测，换一组数还可比吗？",f"""
    Paddle [#40941](https://github.com/PaddlePaddle/Paddle/pull/40941) 将 6,667 个不同的单精度数从大到小取前 5,000。整表通过，接在公开测试后有 {len(rejected)} 次结果检查未通过。相同参数和种子被多种策略重复选中。下表按输入排列去重，列出与完整排序不符的元素数。

    {tab("来源|种子号|原调用组|线程|预计索引差|旧索引差|旧值差|新索引差",[example(i) for i in range(7)])}

    旧版 256 个线程各维护 5 项。末位恰好是合法输入 −1 时，[父版本源码](https://github.com/PaddlePaddle/Paddle/blob/d951f3afb250a7937415c774f1e5ce7739783d96/paddle/fluid/operators/top_k_function_cuda.h)会把列表标为空。按原始顺序模拟每轮填表，预测该线程漏掉后续较小的值。

    ### 额外 64 种排列，每次只改一个数

    {tab("输入|排列|预计错|旧版错|新版错|旧版符|复本符|新版符",[verification(k) for k in ("original","minus1","minus2")])}

    把 −1 改成 −1.25，或仅将 −2 改成 −2.25 作对照。排序及正确索引都不变。错指至少一个索引不符。符指完整输出符合预测，旧版按模拟结果，新版按正确排序。全部 639 次调用有 {matches} 次符合预测。

    此项是在结果不一致后设计的前向核验，未计时。保留之前各次补测的成本和原判定。未通过数值检查的输入没有性能结论。
    ""","TOPK_GUARD.md topk_guard check_topk_guard.py author_inputs",kind="dense")


def compile_book():
    b=Book()
    focus(b,True)
    detail(b)
    bound(b)
    checks(b)
    balanced(b)
    allocation_details(b)
    screening(b)
    budgets(b)
    if ready(True):
        real(b)
        actual_detail(b)
    procedure(b)
    lightdoc.panel(b)
    lightdoc.clocks(b)
    lightdoc.budget(b)
    tripletsdoc.matched(b)
    tripletsdoc.compare(b)
    tripletsdoc.ledger(b)
    tripletsdoc.transitions(b)
    lightdoc.matched(b)
    lightdoc.submission(b)
    lightdoc.preceding(b)
    unitdoc.control(b)
    unitdoc.generalize(b)
    unitdoc.contrast(b)
    guard_page(b)
    unitdoc.consumer(b)
    unitdoc.layout(b)
    lightdoc.real_scores(b)
    lightdoc.forecast(b)
    return b


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--preview",type=Path)
    p.add_argument("--markdown",action="store_true")
    a=p.parse_args()
    paper=compile_book()
    paper.save(a.preview/MD.name if a.preview else MD)
    if not a.markdown:
        render(paper,a.preview/PDF.name if a.preview else PDF,proof=a.preview)
