"""Scope and transfer under static, released W8A8 checkpoint weights."""
from statistics import mean
from book import TABLES,fmt,link,one,pct,rows,tab,yes


VERSIONS=(19233,20331)
NAMES={"w8l8":"L8","w8l1":"L1","w8q15":"Q1.5"}
PATHS={"P128":("prefill",1,128,0),"P1000":("prefill",1,1000,0),"P4096":("prefill",1,4096,0),
       "D1":("decode",1,1,1000),"D32":("decode",32,1,128)}


def settings():
    for model,label in NAMES.items():
        for code,(path,batch,tokens,past) in PATHS.items():
            yield label,code,dict(model=model,path=path,batch=batch,tokens=tokens,past=past)


def effect(x):
    if not yes(x,"valid"):
        return "缺"
    mark={"1":"慢","-1":"快","0":"","":"?"}
    return pct(x["ratio"],2,unit=False)+mark[x["material"]]


def cases(b):
    if not (TABLES/"w8_projection.csv").exists():
        return
    table=[]
    for m,path,t in settings():
        earlier=one("w8_summary",**t,pr=19233,phase="full",arm="all")
        scope=[one("w8_summary",**t,pr=20331,phase="full",arm=k) for k in ("first","half","all")]
        x=one("w8_projection",**t,pr=20331,phase="op",prep="evict")
        table.append((m,path,x["physical_calls"],x["width"],x["hidden"],effect(earlier),
                      fmt(float(scope[-1]["old_us"])/1000,2),*[effect(v) for v in scope]))
    b.add("models","w8-weights","换成公开 W8A8 权重，量化改动能否影响整模？",f"""
    选用 Llama 3.1 8B、Llama 3.2 1B、Qwen2.5 1.5B 的 INT8 权重，简称 L8、L1 和 Q1.5。保留 BF16 激活，动态计算 token 缩放。{link("vLLM",19233)} 和 {link("vLLM",20331)} 共享一个版本的量化器。两次改动都配相同的 SM80 矩阵乘和模型代码。

    {tab("模型|任务|次数|宽度|中间|早全 %|父 ms|首 %|半 %|全 %",table,"llrrrrrrrr")}

    P 是批量 1 整段预填充，标注提示长度。D1、D32 各解码一步，批量分别为 1 和 32，已有 1000 和 128 个词元。每层四次量化。早全为早期改动的全量替换。后四列用 #20331 父版作基线，按执行顺序替换一次、一半、全部。

    快、慢要求两轮区间均越过 ±1%，? 为 A/A 不稳。L8 的 1000 词元对齐公开测试的提示长度。这里测单次前向，设备、权重和执行环境都不同，不能据此复算作者的吞吐量。
    ""","W8.md w8_model.py w8_weights.csv w8_summary w8_projection",kind="dense")
    decomposition(b)
    error(b)


def decomposition(b):
    t=[]
    for m,path,s in settings():
        op,repeat,linear=[one("w8_projection",pr=20331,phase=k,prep=q,**s)
                          for k,q in (("op","evict"),("op","repeat"),("module",""))]
        def local(r,k):
            return pct(r[k+"_ratio"],1,unit=False) if yes(r,"valid") else "缺"
        t.append((m,path,*[local(op,k) for k in ("qkv","o","gate_up","down")],
                  local(repeat,"local"),local(linear,"local"),effect(op)))
    check=[]
    for pr in VERSIONS:
        for phase,desc in (("op","量化"),("module","线性"),("full","整模")):
            a=rows("w8_checks",pr=pr,phase=phase)
            check.append(("#"+str(pr),desc,*[sum(int(x[k]) for x in a) for k in ("n","exact","stock_ok","valid")]))
    b.add("models","w8-chain","量化、线性层和整模各有多大变化？",f"""
    对 #20331，选中间块四处，记录实际输入。前三个投影矩阵打包为 QKV，门控和上投影也合在一起。前四列是清缓存后测量化的耗时变化。重复指连续复用输入，线性包含后续矩阵乘。两列各自取四处的中位数。单位为百分比。

    {tab("模型|任务|QKV|输出|门和上|下|重复|线性|整模",t,"llrrrrrrr")}

    ### 三轮校验，按请求和实现计数

    {tab("PR|层级|检查|对齐中间版|过参考|有效",check,"llrrrr")}

    量化值和缩放因子与独立参考逐项比较，矩阵乘最多抽 8 × 64 项与高精度整数点积比较，整模与同一历史的中间版即时输出比较。两次改动共享中间版，检查有重叠。
    ""","w8.py w8_checks w8_anchors w8_projection",kind="dense")


def error(b):
    t=[]
    scores=[]
    for m,path,s in settings():
        cells=[]
        for pr in VERSIONS:
            a=[one("w8_projection",pr=pr,phase=k,prep=q,**s)
               for k,q in (("op","evict"),("op","repeat"),("module",""))]
            vals=[x["predicted_pp"] for x in a]+[a[0]["delta_pp"]]
            cells.extend([fmt(v,2,signed=True) for v in vals] if all(yes(x,"valid") for x in a) else ["缺"]*4)
        t.append((m,path,*cells))
    for pr in VERSIONS:
        for k,q,desc in (("op","evict","单次"),("op","repeat","重复"),("module","","线性")):
            z=[x for x in rows("w8_projection",pr=pr,phase=k,prep=q) if yes(x,"valid") and x["material"]]
            errors=[abs(float(v["residual_pp"])) for v in z]
            us=[abs(float(v["predicted_us"])-float(v["delta_us"])) for v in z]
            scores.append(("#"+str(pr),desc,len(z),fmt(mean(us),1) if us else "—",
                           fmt(mean(errors),2) if errors else "—",
                           fmt(mean(abs(float(v["delta_pp"])) for v in z),2) if z else "—"))
    b.add("testing","w8-predict","多测一个完整线性层，推算整模更准吗？",f"""
    用首轮四处的耗时差之和乘层数，分别用单次量化、重复量化和完整线性层做估计。与复测的整模配对时间差比较，分母都是该改动复测的父版整模时间。单位为百分点。这里用时间差归一化，与直接取比值中位数略有差异。

    {tab("模型|任务|早单|早复|早线|早实测|晚单|晚复|晚线|晚实测",t,"llrrrrrrrr")}

    ### 数值有效且父版复测稳定的设置

    {tab("PR|层级|项数|平均绝对误差 µs|误差百分点|估零误差",scores,"llrrrr")}

    估零误差把整模预测为不变。三个模型共享文档，各项只做描述性比较。没有用复测结果挑选中间层或拟合层数系数。
    ""","W8.md w8_projection w8_runs",kind="dense")
