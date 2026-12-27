"""When are last time's slow inputs informative for the next change?"""
from book import TABLES,fmt,one,rows,tab,yes

FRAME={"ort":"J","aten":"K","lm":"M"}
POLICY={"history":"历史优先","minimum":"最小","maximum":"最大","extremes":"两端交替","path":"路径",
        "boundary":"边界","uniform":"均匀随机"}


def rec(k="history",budget=1,subset="accepted",phase="graph"):
    return one("recurrence_summary",phase=phase,policy=k,budget=budget,subset=subset)


def main(b):
    if not (TABLES/"recurrence_pairs.csv").exists():
        return
    table=[]
    a=rows("recurrence_pairs",phase="graph",adjacent=1)
    assert len(a)==14
    for p in a:
        flag="是" if yes(p,"admitted") else "否"
        old=f'[{p["prev"]}]({p["prev_url"]})'
        new=f'[{p["pr"]}]({p["url"]})'
        table.append((FRAME[p["cohort"]],p["op"],old,new,p["matched"],flag,
                      *(p.get(k) or "—" for k in ("prev_harm","harm","same","opposite"))))
    c=rec(subset="neighbors")
    d=rec()
    b.add("testing","previous-pr","上次的回归输入，下一次还能复用吗？",f"""
    在 J、K、M 三组中找同一项目、同一算子的多次修改。按采样到的落地日期排序，相邻两项组成一对。中间可能有其他提交。每项各有 16 个留出输入，要求形状、类型、参数、布局与分布标签一一对应。前两组的随机种子随 PR 改变，M 还核对输入摘要。

    {tab("组|算子|较早|较晚|匹配|放行|前慢|后慢|都慢|反向",table,"llrrrcrrrr")}

    放行按较晚 PR 的单点图重放决定。都慢要求相同测试规格在两项改动上均确认回归。反向还要求一项确认回归，另一项确认加速。横线表示不可比较。

    共有 {c["comparisons"]} 对完整可比。较晚改动中通过开发门槛的 {d["comparisons"]} 项里，{d["n_harm"]} 项有回归。前一次共 {d["past"]} 个回归输入，后一次共 {d["inputs"]} 个，交集 {d["shared"]} 个。旧记录很少时，历史命中数会受到可复用测试数量的限制。这里不把没有旧记录的 PR 算作判断成功。
    ""","RECURRENCE.md recurrence_pairs recurrence_cases recurrence_summary lm_overlap",kind="dense")
    ranked(b)
    shared(b)


def ranked(b):
    tests=[]
    for k,name in POLICY.items():
        z=[rec(k,i) for i in (1,2,3,5)]
        tests.append((name,*(fmt(t["located"]) for t in z),fmt(z[1]["hit"]),
                      fmt(z[1]["unconfirmed"]),fmt(z[1]["seconds"])))
    review=[]
    for ph,source in (("graph","图"),("direct","直接")):
        for group,desc in (("neighbors","相邻"),("accepted","后放行"),("both","两次放行"),("all_pairs","全部对")):
            t=rec(budget="prior_count",subset=group,phase=ph)
            y=rec("uniform","prior_count",group,ph)
            review.append((source,desc,t["comparisons"],t["n_harm"],t["past"],t["inputs"],t["shared"],
                           fmt(t["located"],0),fmt(y["located"])))
    b.add("testing","previous-budget","保留历史用例，还是按当前实现选择测试",f"""
    假设开发者保留了同一算子的旧回归记录。先测以前确认回归的输入，再按较早改动两轮区间下界中的较小值降序，其间都以较早的输入编号打破并列。各策略在较晚改动首次报警时停止。只看后一项通过门槛的相邻对。表内为定位到确认输入的 PR 数。

    {tab("选择顺序|测 1|测 2|测 3|测 5|报对 PR|未确认|秒",tests)}

    末三列限定为 2 个名额。报对 PR 可以报在同一项的其他输入上。未确认按报警输入计。只累计较晚改动的筛查开销。随机为不放回的精确期望。策略与回归判定没有用本组结果调参。

    {tab("计时|范围|对数|后慢 PR|前慢|后慢|都慢|原样重放|随机",review,"llrrrrrrr")}

    第二表改用每对历史上已有的慢点数作预算。若此前没有慢点，两种方法都没有名额。前慢、后慢、都慢为输入数。末两列为成功定位的比较对数。全部对还加入非相邻修改，同一改动可能重复计入。回顾性比较不作为独立方法验证。
    ""","RECURRENCE.md recurrence.py recurrence_summary recurrence_ranks recurrence_cases",kind="dense")


def shared(b):
    shape=[]
    for op,label in (("groupnorm","GroupNorm"),("softmax","Softmax")):
        for ph,caption in (("evict","单次"),("repeat","连续")):
            t=one("recurrence_controls",op=op,phase=ph)
            shape.append((label,caption,*(t[k] for k in ("n","prev_harm","harm","same","slow_fast",
                                                         "fast_slow","prev_strict","strict"))))
    from softdoc import retention
    part=[]
    for p,arm,tag in ((122970,"small","还原线程块"),(122970,"small_generic","再限通用核"),
                       (144679,"warp1024","还原行内分支"),(144679,"no_reg","关寄存器分支"),
                       (144679,"both","同时还原两项")):
        part.append((p,tag,*retention(p,"evict",arm)))
    b.add("mechanism","previous-controls","即使输入逐字节相同，回归集合也可能分离",f"""
    对两对代码使用共同输入。GroupNorm 比较两个不同项目，甲为 PyTorch #46170，乙为 Liger #1112。Softmax 比较同一库两次历史修改，甲为 PyTorch #122970，乙为 #144679。两者的旧版本之间隔有其他提交。每项都与自己的旧版配对。

    {tab("算子|计时|输入|甲慢|乙慢|都慢|慢转快|快转慢|严甲|严乙",shape,"llrrrrrrrr")}

    慢转快和快转慢按甲、乙顺序读。两组中，单次执行与连续重复测量都没有共同回归。对照仅覆盖预选网格。两次修改可能在不同位置引入成本，也可能正好覆盖了前一个修改的弱点。

    ### 在每项 Softmax 修改内部做干预

    {tab("修改|干预|原慢|现慢|原快|保留|失去|新增|现快",part,"rlrrrrrrr")}

    单次执行下，只还原线程块后，第一次修改的 47 个回归全部解除，原有 22 个确认加速保留了 11 个。第二次同时还原两项后，19 个回归和 49 个确认加速同时消失。确认加速消失并不等于回归。不能只用修掉了多少慢点判断干预是否值得部署。
    ""","RECURRENCE.md recurrence_controls joint_shared soft_records soft_cells soft_effects",kind="dense")
