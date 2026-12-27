"""Two-factor experiment on where nonempty rows sit within a fixed tensor."""
from book import TABLES,rows,one,fmt,tab,yes,figure
from figures import Canvas,INK,TEAL,RUST,GREY,BLUE,PALE,GBG,RBG

PATTERNS={"packed":"集中、固定","interleaved":"间隔、固定",
          "rot_packed":"集中、轮换","rot_interleaved":"间隔、轮换"}
FACTORS=[("packing","fixed","间隔 / 集中 · 固定"),("packing","rotated","间隔 / 集中 · 轮换"),
         ("rotation","packed","轮换 / 固定 · 集中"),("rotation","interleaved","轮换 / 固定 · 间隔"),
         ("interaction","all","两项交互")]


def plot():
    c=Canvas("packing-grid","每段的总写入量相同，排列如何影响新旧耗时比",526)
    c.text(5,17,"行均写入量 m　×　非空行占比",15,INK,700)
    c.text(350,17,"↑  回归",15,RUST,700)
    c.text(476,17,"↓  加速",15,TEAL,700)
    c.text(604,17,"无标记  未过门槛",15,GREY)
    for i,(key,name) in enumerate(PATTERNS.items()):
        x=6+392*(i%2)
        y=48+245*(i//2)
        c.text(x,y,name,17,INK,700)
        c.text(x+6,y+26,"m",15,GREY,700)
        for j,d in enumerate((2,4,8,16,32)):
            left=x+37+66*j
            c.mid(left+32,y+26,"1/"+str(d),14,GREY,700)
            for k,m in enumerate((1,2,4,8,16)):
                top=y+35+32*k
                t=one("packing_cells",m=m,d=d,pattern=key,arm="new")
                a,b=yes(t,"harm"),yes(t,"gain")
                if j==0:
                    c.mid(x+13,top+21,m,15,GREY,700)
                c.rect(left,top,64,30,RBG if a else GBG if b else PALE)
                c.mid(left+32,top+21,fmt(t["ratio"],2)+("↑" if a else "↓" if b else ""),
                      15,RUST if a else TEAL if b else INK,700 if a or b else 400)
    return c.finish()


def main(b):
    if not (TABLES/"packing_summary.csv").exists():
        return
    table=rows("packing_summary")
    control,=[t for t in table if t["d"]=="1"]
    g=[t for t in table if t["d"]!="1"]
    assert len(g)==25
    data=[]
    for prefix,tag in (("","双轮区间"),("abs_","再限 2 µs"),("adj_","同时校正")):
        count=lambda field:sum(yes(t,prefix+field) for t in g)
        vals=[count("opposite")]+[count(k+"_"+x) for k,x,_ in FACTORS[:-1]]
        data.append((tag,*vals))
    cont="、".join(fmt(control[k],3) for k in PATTERNS)
    b.add("mechanism","packing-map","同一组长度能否因排列而同时出现加速与回归",f"""
    1,048,576 行，旧版和新版的网格都不变。横轴为每 512 行中的非空比例，纵轴为平均写入量。每个非空行的长度为两者相除。固定一组行均值和比例，在四张小图的相同位置读取四种排列。

    {figure(plot(),"数值为新旧耗时比。↑ 要求两轮下界均大于 1.20，↓ 要求两轮上界均小于 1/1.10。判定在四舍五入前进行。")}

    {tab("判定|至少一对反向|固定换排列|轮换改排列|集中改轮换|间隔改轮换",data)}

    在 25 组中统计同时出现快与慢的组数。四次单项干预的计数可能重叠。后两行分别单独加绝对门槛或做同时校正。另设四种输入完全相同的均值 4 对照，依次测得 {cont}。这四项应彼此接近，新旧实现仍然不同。
    ""","PACKING.md packing_summary packing_cells packing_inputs packing_runs",kind="dense")
    example(b,g)


def example(b,g):
    obs=[]
    for k,name in PATTERNS.items():
        t=one("packing_cells",arm="new",m=4,d=16,pattern=k)
        aa=one("packing_cells",arm="aa",m=4,d=16,pattern=k)
        obs.append((name,fmt(t["old_us"],1),fmt(t["new_us"],1),fmt(t["delta"],1,signed=True),fmt(t["ratio"],3),
                    fmt(t["lower"],3),fmt(t["upper"],3),fmt(aa["ratio"],3)))
    effects=[]
    scan=[]
    for k,x,name in FACTORS:
        get=lambda series:one("packing_effects",m=4,d=16,factor=k,level=x,series=series)
        rt=get("relative")
        effects.append((name,fmt(get("old")["ratio"],3),fmt(get("new")["ratio"],3),
                        *(fmt(rt[j],3) for j in ("ratio","lower","upper"))))
        slope=[]
        for series in ("old","new","relative"):
            t=[v for v in rows("packing_effects",factor=k,level=x,series=series) if int(v["d"])>1]
            assert len(t)==25
            slope.append(" / ".join(str(sum(yes(s,term) for s in t)) for term in ("up","down")))
        scan.append((name,*slope))
    n=sum(int(s["aa_harm"])+int(s["aa_gain"]) for s in g)
    b.add("mechanism","packing-terms","把相对效果拆开，哪一侧的时间变了",f"""
    以平均每行写 4 个索引且每 16 行只有一行非空的情况为例。每个非空行写出 64 个索引。保持每段总量、线程数、网格、地址与机器码不变，改变非空行的位置。前三个数以 µs 计，重复列为旧版复本比值。

    {tab("排列|旧|新|新减旧|新 / 旧|下界|上界|重复",obs)}

    {tab("比较|旧版|新版|比值的比|下界|上界",effects)}

    在同一随机块内先计算两种排列的时间比，再比较版本。交互量为轮换时的间隔对集中之比，除以固定时的相同比值。以下汇总 25 组中该量或各对比显著高于与低于 1 的组数，给出未作多重校正的方向判断。

    {tab("比较|旧版高 / 低|新版高 / 低|相对高 / 低",scan)}

    25 组的 100 项重复旧版对照中，有 {n} 项越过主判定的回归或加速门槛。非空位置还会改变写入地址。静态循环数和活跃线程束数不能单独指认硬件原因。
    ""","PACKING.md packing_effects packing_changes packing_cells packing_summary",kind="dense")
