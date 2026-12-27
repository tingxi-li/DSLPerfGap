"""How much depends on the invocation context of the timing test?"""
from collections import Counter
from statistics import median
from book import TABLES,one,rows,yes,tab,fmt

PHASE={"original":"原始","cold1":"单次","warm1":"预热单次","cold16":"连续","warm16":"预热连续"}


def main(b):
    if not (TABLES/"chain_combined.csv").exists():
        return
    fixed=[]
    passed=[]
    for k,name in PHASE.items():
        q=lambda group,inputs="all":one("chain_summary",phase=k,group=group,inputs=inputs)
        a=q("original_anchor")
        c=q("original_anchor","same_input")
        fixed.append((name,a["prs"],a["n"],a["alarm"],a["harmed"],a["confirmed"],
                      a["robust"],a["aa_harm"],c["harmed"],c["n"]))
        for g,cn in (("anchor","首轮"),("repeat","三轮")):
            z=q(g)
            passed.append((name,cn,z["prs"],z["harmed_prs"],z["robust_prs"],z["harmed"],z["harm2"],
                           z["sign_harm"],z["small"]))
    b.add("testing","chain-gates","把 16 次调用放进一个计时区间，结论会变吗？",f"""
    使用 23 项修改，始终给同一个 PR 分配相同的 16 个留出输入。第一表固定原始开发门槛放行的 PR，随后在每种计时场景重做筛查和确认。只纳入该场景下所有 17 个配置均通过检查的 PR。

    {tab("计时|PR|输入|报警|确认|两者|严格|重复旧|去原地慢|去原地总",fixed)}

    这里的计数以输入为单位。两者要求既报警又确认。严格另加同时校正、2 µs 下界与重复旧版的稳定性要求。重复旧为两次旧版比较确认回归的输入数。末两列排除连续调用读到修改后输入的情况。

    {tab("计时|放行|PR|慢 PR|严 PR|慢输入|加 2 µs|符号区间|不足 2",passed,"llrrrrrrr")}

    重新在本场景决定是否放行，再统计回归。首轮只看第 0 轮，三轮要求每轮都达到门槛。符号区间使用配对时间比的次序统计量重算 20% 判定。不足 2 表示相对门槛通过、绝对差区间未过 2 µs。热启动与连续复用是对上下文的干预。
    ""","CHAIN.md chain_summary chain_panels chain_cells chain_checks",kind="dense")
    witness(b)


def witness(b):
    data=[t for t in rows("chain_combined",dev=0,valid=1)]
    changes=[]
    flips=[]
    for left,right in (("original","cold1"),("cold1","warm1"),("cold1","cold16"),("warm1","warm16")):
        for use,title in ((data,"全部"),([v for v in data if not yes(v,"ip")],"去原地")):
            n=lambda a,g:sum(yes(t,a) and yes(t,g) for t in use)
            before=sum(yes(t,left+"_harmed") for t in use)
            after=sum(yes(t,right+"_harmed") for t in use)
            common=n(left+"_harmed",right+"_harmed")
            reverse=n(left+"_gain",right+"_harmed")+n(left+"_harmed",right+"_gain")
            alerts=sum(t[left+"_alarm"]!=t[right+"_alarm"] for t in use)
            changes.append((PHASE[left]+" → "+PHASE[right],title,len(use),before,after,common,
                            before+after-2*common,reverse,alerts))
    reg=Counter(sum(yes(v,p+"_harmed") for p in PHASE) for v in data)
    for ph,name in PHASE.items():
        chosen=[v for v in data if yes(v,ph+"_harmed")]
        count=lambda col:sum(yes(v,ph+"_"+col) for v in chosen)
        old=[float(v[ph+"_old_us"]) for v in chosen]
        flips.append((name,len(chosen),count("robust"),count("coarse0"),count("confirmed"),
                      sum(float(t[ph+"_delta"])<2 for t in chosen),fmt(median(old)) if old else "—"))
    b.add("testing","chain-shift","比较同一输入在五种计时下的回归标签",f"""
    检查所有计时均有效的 {len(data)} 个留出输入，不按放行状态筛选。每个输入以原改动的旧版为基线。五次比较中，{reg[5]} 个总能确认回归，{sum(reg[i] for i in range(1,5))} 个只在部分条件下确认，{reg[0]} 个始终没有确认。

    {tab("比较|集合|输入|前慢|后慢|都慢|异判|反向|报警变",changes,"llrrrrrrr")}

    异判指只有一边确认慢。反向要求另一边还确认快。报警变只看第 0 轮的 20% 触发线。单次条件仍有图封装和进程重启等差异，预热单次与预热连续则共享相同访问准备。

    {tab("计时|确认慢|严格|少取值|也报警|点差小|旧 µs 中位",flips)}

    少取值要求首轮 31 对计时中新、旧两端分别不超过 3 种读数。点差小要求三轮配对时间差的中位数小于 2 µs。读数重复会影响区间的解释，不能由重复本身断定有偏差。
    ""","CHAIN.md chain_combined chain_checks chain_runs chain_cells",kind="dense")
