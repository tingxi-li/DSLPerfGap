"""K2f. Out-of-architecture accuracy of forecasts using the deployed model's old time only."""
from math import ceil,floor

from book import TABLES,fmt,one,rows,tab,yes,figure
from familydoc import LABELS
from figures import Canvas,pos,GREY,INK,TEAL,BLUE,RUST,LINE

METHODS={"zero":"预测无变化","first":"首处外推","largest":"最大位置","calls":"变路次数",
         "rows":"变路行数","elements":"变路元素数","any":"任一变路"}


def metric(m="elements",group="positive",batch=0,novel=0,phase="single"):
    return one("address_summary",exposure=group,batch=batch,phase=phase,method=m,novel=novel)


def prediction(k,n):
    return one("address_effects",model=k,batch=n,method="elements",phase="single")


def dotplot():
    c=Canvas("address-projections","相同的按元素估计在不同架构和批量的表现",391)
    points=rows("address_effects",method="elements",phase="single",positive=1)
    assert len(points)==22
    bounds=[float(v[k]) for v in points for k in ("predicted","low","high","actual") if yes(v,"comparable")]
    step=max(1,ceil((max(bounds)-min(bounds))/6))
    lo,hi=min(0,floor(min(bounds)/step))*step,ceil(max(bounds)/step)*step
    ticks=list(range(lo,hi+step,step))
    c.text(4,17,"整模耗时变化  /  %",15,INK,700)
    for x,col,label,style in [(231,BLUE,"按变路元素数估计","diamond"),(421,RUST,"实测与区间","circle"),
                              (571,GREY,"对照漂移或数值排除","cross")]:
        c.point(x,12,col,5,style)
        c.text(x+13,17,label,15,col,700)
    for j,n in enumerate((1,16)):
        left=143+j*318
        x=pos(lo,hi,left,left+278)
        c.text(left,43,"批量 "+str(n),15,INK,700)
        c.xaxis(x,ticks,56,353)
        c.line(x(1),56,x(1),353,TEAL,1.2,"3 4")
        for i,name in enumerate(LABELS,1):
            y=70+(i-1)*27
            if not j:
                c.text(3,y+5,name,14,INK)
            u=prediction(f"g{i:02d}p",n)
            p=x(u["predicted"])
            c.point(p,y-3,BLUE,5,"diamond")
            if yes(u,"comparable"):
                z=x(u["actual"])
                c.line(p,y+1,z,y+1,LINE,2)
                c.line(x(u["low"]),y+4,x(u["high"]),y+4,RUST,2)
                c.point(z,y+4,RUST,3.8)
            else:
                c.point(p,y+6,GREY,4.6,"cross")
    return c.finish()


def errors(m):
    q=metric(m)
    vals=[metric(m,batch=n) for n in (1,16)]
    d=metric(m,novel=1)
    return (METHODS[m],*(fmt(z["mae"]) for z in [q,*vals,d]),fmt(q["med"]),fmt(q["bias"],signed=True),
            fmt(q["maximum"]),fmt(q["paired_mae_us"],1))


def main(b):
    if not (TABLES/"address_summary.csv").exists():
        return
    q=metric()
    s=one("address_rates",phase="single")
    n=metric(novel=1)
    assert (q["total"],n["total"],s["calls"],s["slots"])==("22","16","208","70")
    estimates=[errors(m) for m in METHODS if m!="any"]
    b.add("models","address-cost","知道旧模型的时间，能否在替换前估算损失",f"""
    继续检验同一个 LayerNorm 地址条件。仅用最初六个模型第 0 轮的 FP32 单次算子时间，按实际调用次数加权。在打平布局上有 {s["slots"]} 种变路调用，计入频次为 {s["calls"]} 次。合计增加 {fmt(float(s["us"])/1000,3)} ms，除以总元素数得到每百万元素 {fmt(1e6*float(s["elements_rate"]))} µs。

    {figure(dotplot(),"对另外 11 个有变路的模型，用预计增加的微秒除以该设置的旧模型时间。绿色虚线为 1%。实测点与区间取自后两轮，均为打平权重。")}

    {tab("估计依据|合并|批 1|批 16|新类|中位|偏差|最差|配对 µs",estimates)}

    主指标是 {q["comparable"]} 个可比设置上预测误差绝对值的平均，单位百分点。新类排除与来源相同的实现类，剩 {n["comparable"]}/{n["total"]} 个可比设置。中位与最差按绝对值，偏差保留预测减实测的符号。末列用同块的新旧差再减原位的新旧差，给出微秒绝对误差均值。
    ""","ADDRESS_TRANSFER.md address_predictions_frozen.csv address_rates address_effects address_summary",kind="dense")
    comparisons(b)
    local_gradient(b)


def comparisons(b):
    details=[]
    pairs=[]
    q=metric()
    for method,name in METHODS.items():
        s=metric(method)
        t=metric(method,"control")
        pair=lambda z,n:z["hit"+n]+" / "+z["unsupported"+n]
        details.append((name,pair(s,"1"),pair(s,"2"),pair(s,"5"),pair(t,"1")))
        if method=="any":
            continue
        v=metric(method,phase="steady")
        pairs.append((name,s["lower"],s["tie"],s["higher"],fmt(s["mae"]),fmt(v["mae"])))
    nested=metric("any","control")
    total=one("address_rates",phase="single")
    flag=lambda z,n:str(int(z["hit"+n])+int(z["miss"+n]))+" / "+z["resolved"+n]
    details.append(("回归 / 有结论",*(flag(q,n) for n in "125"),flag(nested,"1")))
    b.add("models","address-testing","用调用数量或处理元素数筛查整模回归",f"""
    变路次数、行数和元素数三种估计采用同一批来源调用，各用合计新增时间除以相应总量。首处与最大位置只看该处参数地址，若有变路则用其元素数乘以总调用次数，最大值并列取最早。目标模型只用旧版耗时和调用轨迹。任一变路只作二分类。

    {tab("估计依据|命中组 1%|命中组 2%|命中组 5%|对照组 1%",details)}

    除末行外，各格为**命中回归 / 多报**，单位是模型与批量的组合。排除数值失败、旧版漂移和区间未决。分别在 11 个预测有变路的架构和 10 个未变路对照中计数。未将所有未决项当成安全的阴性样本。

    {tab("与按元素估计比较|误差更低|相同|更高|单次误差|连续误差",pairs)}

    对命中组先在同一实现类内平均绝对误差，再数胜负。末两列按可比设置重新平均，单位百分点。来源中只测变路类型耗时合计 {fmt(total["source_s"])} 秒，包含激活核对与两种计时，排除追踪、加载和目标旧版计时。

    **范围。** 设定估计规则时目标的前两轮记录已经可用。预测文件在第三轮开始前保留，未用目标新版的耗时作特征。由于选样依据就是地址条件，且所有网络复用同一批图片，这些结果仅衡量这项修改在不同实现类上的转移误差。
    ""","ADDRESS_TRANSFER.md address_transfer.py address_targets address_predictions address_effects address_summary",kind="dense")


def local_gradient(b):
    """Descriptive check at a common row count. No parameter fitting."""
    mvals=(200,1000,6000,6272)
    nvals=(256,512,1024,2048,3072)
    def cell(m,n,k):
        t=one("aten_cells",pr=107287,m=m,n=n,layout=k,phase="graph",dtype="fp32",stage="panel_offset")
        assert yes(t,"valid") and t["timed"]=="3"
        assert t["old"]=="vector" and t["new"]==("vector" if k=="scale4" else "two")
        return float(t["delta"])
    table=[]
    for m in mvals:
        x=[cell(m,n,"scale1") for n in nvals]
        y=[cell(m,n,"bias1") for n in nvals]
        z=[cell(m,n,"scale4") for n in nvals]
        table.append((f"{m:,}",*(fmt(u,1) for u in x),fmt(x[-1]/x[0]),
                      fmt(max(abs(u-v) for u,v in zip(x,y,strict=True)),1),
                      fmt(max(map(abs,z)),1)))
    source=rows("flat_local",dtype="fp32",phase="single",path="two",layout="packed")
    assert len(source)==70
    import json
    def group(n,s):
        g=[v for v in source if json.loads(v["shape"])[-1]==n and int(v["batch"])==s]
        assert g
        amount=sum(int(v["frequency"])*int(v["size"])//n for v in g)
        delta=sum(int(v["frequency"])*float(v["delta0"]) for v in g)
        return (len(g),f"{amount:,}",fmt(1000*delta/amount),fmt(1e6*delta/(amount*n),1))
    widths=sorted({json.loads(v["shape"])[-1] for v in source})
    compare=[(n,*group(n,1),*group(n,16)[1:]) for n in widths]
    b.add("models","address-scaling","同样多的行，宽度增加十二倍会怎样",f"""
    检查按元素数等比例外推背后的假设。从早先的 PyTorch #107287 公开形状中选取重复出现的 4 种行数和共有的 5 种宽度。将缩放参数的起点移一个元素，保持行数不变。表中是同一输入新减旧的时间，FP32 图重放，单位 µs。

    {tab("行数|256 列|512|1,024|2,048|3,072|末 / 首|换偏置|移四个",table)}

    末 / 首是最宽和最窄输入的额外时间之比。换偏置给出只挪偏置时与只挪缩放量时的最大绝对差。移四个恢复向量路径，列出新旧差的绝对值上限。这组子表按已有覆盖选取，仅作事后解释。

    {tab("宽度|每批类型|行 · 批 1|每千行|每百万元素|行 · 批 16|每千行|每百万元素",compare)}

    第二表回到估计用的六个模型，按变路位置的宽度分组。计入调用频次，时间单位仍为 µs。批量 16 时，六种宽度每千行的最高值约为最低值的 2 倍，每百万元素却相差约 12 倍。少量行还可能放大每行平摊的固定开销。表中没有扣除启动成本，不能据此推断精确的带宽或每行常数。
    ""","aten_cells aten_offsets flat_local flat_local_runs address_source ADDRESS_TRANSFER.md",kind="dense")
