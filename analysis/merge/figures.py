"""Small, vector scientific plots. All datum positions use unrounded measurements."""
import json
from html import escape
from math import log2, log10
from statistics import median

from book import FIGURES, rows, one, fmt, pct

INK = "#122b3b"
TEAL = "#00746c"
RUST = "#b44218"
BLUE = "#325a91"
GREY = "#516b7b"
PALE = "#e8eff3"
LINE = "#b8c9d0"
RBG = "#fff2ed"
GBG = "#edf7f4"
PAPER = "#ffffff"
W = 776


def pos(lo, hi, left, right, fn=lambda v:v):
    def project(v):
        return left+(right-left)*(fn(float(v))-fn(lo))/(fn(hi)-fn(lo))
    return project


class Canvas:
    def __init__(self, key, title, height):
        self.key, self.h = key, height
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" '
                      'font-family="Lato, Noto Sans CJK SC, sans-serif" role="img">'
                      f'<title>{escape(title)}</title>']
        self.rect(0,0,W,height,PAPER)

    def rect(self, x, y, w, h, fill, alpha=1):
        assert 0 <= w and 0 <= h
        self.parts.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}" fill="{fill}" opacity="{alpha}"/>')

    def line(self, x0, y0, x1, y1, color=LINE, width=1, dash=""):
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<line x1="{x0:.3f}" y1="{y0:.3f}" x2="{x1:.3f}" y2="{y1:.3f}" '
                          f'stroke="{color}" stroke-width="{width}"{extra}/>')

    def text(self, x, y, label, size=16, color=INK, weight=400, align="start"):
        self.parts.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
                          f'font-weight="{weight}" text-anchor="{align}">{escape(str(label))}</text>')

    def end(self, x, y, label, size=16, color=INK, weight=400):
        self.text(x,y,label,size,color,weight,"end")

    def mid(self, x, y, label, size=16, color=INK, weight=400):
        self.text(x,y,label,size,color,weight,"middle")

    def point(self, x, y, color, radius=5, shape="circle"):
        r = radius
        if shape == "circle":
            self.parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{radius}" fill="{color}"/>')
        elif shape == "square":
            self.rect(x-r,y-r,2*r,2*r,color)
        elif shape == "diamond":
            self.parts.append(f'<path fill="{color}" d="M{x:.2f} {y-r:.2f}l{r} {r}l-{r} {r}l-{r} -{r}z"/>')
        elif shape == "cross":
            for sign in [-1,1]:
                self.line(x-r, y+r*sign,x+r,y-r*sign,color,2)
        else:
            raise ValueError(shape)

    def xaxis(self, x, ticks, top, bot, baseline=0, labels=None, size=14):
        for i,t in enumerate(ticks):
            self.line(x(t),top,x(t),bot, GREY if t == baseline else LINE, 1.4 if t == baseline else .8)
            label = labels[i] if labels else f"{t:g}".replace("-", "−")
            self.mid(x(t),bot+20,label,size,INK if t == baseline else GREY,700 if t == baseline else 400)

    def finish(self):
        FIGURES.mkdir(exist_ok=True,parents=True)
        path = FIGURES/(self.key+".svg")
        path.write_text("\n".join(self.parts)+"\n</svg>\n",encoding="utf8")
        return self.key


NAMES = {"6818":"TRT-LLM", "1112":"Liger", "2752":"FlashInfer", "13321":"vLLM",
         "16828":"vLLM", "20331":"vLLM", "952":"FlagGems", "12859":"FlagGems"}
AFFECTED = ("1112", "16828", "6818", "2752", "13321", "20331", "952", "12859")


def affected():
    selected = {r["pr"]:r for r in rows("prs", primary=1, harm=1)}
    assert set(AFFECTED) == set(selected)
    return [selected[k] for k in AFFECTED]


def cover():
    """One development and one independently confirmed held-out input per change."""
    c = Canvas("reversals","两个样本中确认回归的八个改动",322)
    x = pos(.25,16,190,605,log2)
    c.text(5,19,"样本与改动",15,INK,700)
    c.point(200,13,TEAL,5)
    c.text(213,19,"开发输入",15,TEAL,700)
    c.point(325,13,RUST,6,"diamond")
    c.text(339,19,"回归输入",15,RUST,700)
    c.end(606,19,"耗时比 · 对数轴",15,GREY)
    c.end(690,19,"开发",15,TEAL,700)
    c.end(771,19,"回归",15,RUST,700)
    c.rect(x(1.2),32,x(16)-x(1.2),254,RBG)
    c.rect(x(.25),32,x(1)-x(.25),254,GBG)
    c.xaxis(x,[.25,.5,1,2,4,8,16],32,286,1,["0.25","0.5","1","2","4","8","16"],15)
    c.line(x(1.2),32,x(1.2),286,RUST,1.25,"4 4")
    for idx in (2,6):
        y = 32+idx*31.8
        c.line(4,y,772,y,LINE,.9)
    for i, v in enumerate(affected()):
        y=48+i*31.8
        origin = ("A" if i < 6 else "B")
        c.text(5, y+5,origin,14,GREY,700)
        c.text(26,y+5,NAMES[v["pr"]]+" #"+v["pr"],16,INK,700)
        left = 1/float(v["dev_gain"])
        right = min(float(v["ratio1"]), float(v["ratio2"]))
        assert .25<left<1<1.2<right<16
        c.line(x(left),y,x(right),y,"#728993",1.7)
        c.point(x(left),y,TEAL,5.5)
        c.point(x(right),y,RUST,7,"diamond")
        c.end(690,y+5,fmt(left,2),16,TEAL,700)
        c.end(770,y+5,fmt(right,2),16,RUST,700)
    return c.finish()


def exposure():
    c = Canvas("exposure","同一改动在两种输入混合下的盈亏平衡点",339)
    x = pos(0,1,164,574)
    c.text(4,20,"项目和 PR",15,INK,700)
    c.point(176,14,BLUE,5)
    c.text(189,20,"调用次数占比",15,BLUE,700)
    c.point(339,14,RUST,6,"diamond")
    c.text(353,20,"旧实现耗时占比",15,RUST,700)
    c.end(675,20,"调用占比",15,BLUE,700)
    c.end(770,20,"时间占比",15,RUST,700)
    c.xaxis(x,[0,.25,.5,.75,1],34,306,.5,labels=["0%","25%","50%","75%","100%"])
    for i, r in enumerate(affected()):
        y = 50+i*34
        d = one("exposure", pr=r["pr"],index=r["maximum_index"])
        a = median(float(d["p"+str(k)]) for k in (1,2))
        b = median(float(d["time_share"+str(k)]) for k in (1,2))
        c.text(4, y+5, NAMES[r["pr"]]+" #"+r["pr"],16,INK,700)
        c.line(x(a),y,x(b),y,GREY,1.5)
        c.point(x(a),y,BLUE,5.5)
        c.point(x(b),y,RUST,6.5,"diamond")
        c.end(675,y+5,f"{a:.1%}",16,BLUE,700)
        c.end(770,y+5,f"{b:.1%}",16,RUST,700)
    return c.finish()


PROJECT = {"flashinfer":"FlashInfer","Liger-Kernel":"Liger", "TensorRT-LLM":"TRT-LLM",
           "TransformerEngine":"TE","vllm":"vLLM","sglang":"SGLang","cuml":"cuML"}
FAMILY = {"attention":"注意力", "indexing":"索引","reduction":"归约","quantization":"量化",
          "norm":"归一化","fused/other":"融合等"}
PASS = "#117f72"
FAIL = "#b13b13"
PASSIVE = "#c9d5de"


def strips(new):
    """All 642 workload outcomes, grouped by change. No gradients over missing data."""
    from collections import defaultdict
    groups=defaultdict(list)
    for r in rows("pairs",study="cohort",dev=0):
        groups[r["id"]].append(r)
    entries=[r for r in rows("prs",study="cohort") if (r["series"]=="new")==new]
    assert len(entries)==35 if new else len(entries)==25
    spacing=21 if new else 23
    entries.sort(key=lambda r:(r["series"],int(r["id"])))
    c=Canvas("inputs-new" if new else "inputs-early","逐项工作负载迁移结果",spacing*len(entries)+99)
    start=312
    step=9.35
    c.text(3,17,"项目与改动",15,INK,700)
    c.text(160,17,"家族",15,INK,700)
    c.end(298,17,"开发加速",15,INK,700)
    c.text(start,17,"额外输入 · 按公开任务的原次序",15,INK,700)
    c.end(775,17,"增益／总数",15,INK,700)
    c.line(0,27,775,27,INK,1.2)
    starty=28
    for j, r in enumerate(entries):
        k=r["id"]
        members=sorted(groups[k], key=lambda s:int(s["index"]))
        assert len(members)==int(r["n_held"])
        y=starty+(j+.5)*spacing
        if j%2==0:
            c.rect(0,y-spacing/2,W,spacing,"#f6f8fa")
        if not new and j==17:
            c.line(0,y-spacing/2,W,y-spacing/2,INK,1.1)
        admitted=r["primary"]=="1"
        strong=700 if admitted else 400
        fg=INK if admitted else GREY
        c.text(3,y+5,PROJECT[r["project"]]+" #"+r["pr"],15.6,fg,strong)
        c.text(160,y+5,FAMILY[r["family"]],14.2,GREY)
        speed=float(r["dev_gain"])
        c.end(298,y+5,(fmt(speed,2) if speed<1000 else f"{speed:,.0f}")+"×",15.5,fg,strong)
        count=0
        for i,p in enumerate(members):
            x=start+(i+.5)*step
            if p["harmed"]=="1":
                c.point(x,y,FAIL,5.1,"diamond")
            else:
                gain=p["certified_gain"]=="1"
                count+=gain
                c.rect(x-3.8,y-5.6,7.6,11.2,PASS if gain else PASSIVE)
        assert count==int(r["n_gain_all"])-int(r["dev_strict"])
        c.end(768,y+5,f'{count} / {len(members)}',15.5,fg,strong)
    last=starty+spacing*len(entries)
    c.line(0,last,775,last,INK,1.2)
    y=last+25
    for x,t,f in [(5,"两轮确认加速 ≥ 1.10×",PASS),(225,"两轮确认耗时比 > 1.20",FAIL),(462,"未达上述标准",PASSIVE)]:
        if f==FAIL:
            c.point(x+5,y,f,5.6,"diamond")
        else:
            c.rect(x+1,y-6,8,12,f)
        c.text(x+22,y+5,t,15,INK)
    c.text(5,y+32,"粗体为开发门槛放行。右栏只计额外输入，灰色包含小幅变化及区间未能排除门槛的情况。",14.5,GREY)
    return c.finish()


def threshold():
    """Compare coverage and exclusion in the fixed 35 PR extension."""
    ticks=(1.,1.1,1.2,1.25,1.5,2.,3.)
    c=Canvas("threshold","提高单点门槛对 35 个新增改动的影响",295)
    x=pos(0,35,105,546)
    c.text(4,18,"门槛",15,INK,700)
    c.rect(105,6,17,12,TEAL)
    c.text(132,18,"放行且未确认回归",15,TEAL,700)
    c.rect(326,6,17,12,RUST)
    c.text(353,18,"放行且有回归",15,RUST,700)
    c.end(657,18,"回归／放行",15,INK,700)
    c.end(773,18,"挡掉其他项",15,INK,700)
    c.xaxis(x,[0,5,10,15,20,25,30,35],34,262)
    for i,t in enumerate(ticks):
        r=one("sensitivity",subset="new",gain=t,slowdown="1.2")
        y=51+i*32
        weight=700 if t==1.1 else 400
        c.text(4,y+5,f"{t:.2f}×",16,INK,weight)
        a,b=int(r["other"]),int(r["accepted"])
        c.rect(x(0),y-9,x(a)-x(0),18,TEAL)
        c.rect(x(a),y-9,x(b)-x(a),18,RUST)
        c.end(656,y+5,f'{b-a} / {b}',16,RUST if b-a else INK,weight)
        c.end(760,y+5,r["blocked_other"],16,INK,weight)
    return c.finish()


def scopes_gn():
    c=Canvas("scope-gn","按替换范围比较两种 ResNet-50 设置的整模相对时间",329)
    tests=[("first","只换首处"),("last","只换末处"),("quarter","前 14 处"),
           ("half","前 27 处"),("all","全部 53 处"),("guard","按组大小选")]
    for i,label in enumerate(tests):
        y=69+37*i
        if i in (0,4):
            c.rect(0,y-16,W,32,PALE)
        c.text(7,y+5,label[1],16,INK,700 if i in (0,4) else 400)
    for i,(n,b) in enumerate(((288,1),(224,16))):
        left=121+329*i
        x=pos(-23,23,left,left+230)
        c.text(left,25,f"{n} × {n}　批量 {b}",17,INK,700)
        c.end(left+311,25,"相对耗时",15,GREY)
        c.xaxis(x,(-20,-10,0,10,20),44,281,labels=("−20","−10","0","+10","+20"))
        for j,(a,_) in enumerate(tests):
            r=one("model_baselines",study="sites",op="gn",model="resnet",size=n,batch=b,arm=a)
            value=100*(float(r["ratio"])-1)
            lo,hi=[100*(float(r[k])-1) for k in ("every_lo","every_hi")]
            assert -23<=lo<=value<=hi<=23
            y=69+37*j
            ink=TEAL if value<0 else RUST
            c.line(x(0),y,x(value),y,ink,3)
            c.line(x(lo),y,x(hi),y,INK,2)
            for f in (lo,hi):
                c.line(x(f),y-5,x(f),y+5,INK,1.2)
            c.point(x(value),y,ink,4.3)
            c.end(left+311,y+6,pct(r["ratio"]),17,ink,700)
    c.mid(398,325,"相对同一设置全部使用旧版的时间变化（%）",15,GREY)
    return c.finish()


def trace_gn():
    import json
    c=Canvas("trace-gn","用 12 个形状的独立计时预测 53 次替换累积的整模代价",311)
    xx=pos(0,53,62,742)
    yy=pos(-23,20,265,39)
    c.line(69,13,104,13,BLUE,2.7)
    c.text(112,19,"288 × 288  批量 1",16,BLUE,700)
    c.line(269,13,304,13,RUST,2.7)
    c.text(312,19,"224 × 224  批量 16",16,RUST,700)
    c.point(503,13,INK,5)
    c.text(517,19,"整模实测",16,INK)
    c.end(752,19,"实线为单测差值累加",15,GREY)
    for v in (-20,-10,0,10,20):
        c.line(xx(0),yy(v),xx(53),yy(v),GREY if v==0 else LINE,1.2 if v==0 else .8)
        c.end(52,yy(v)+5,fmt(v,0,signed=True)+"%",15,GREY)
    arms=(("first",1),("quarter",14),("half",27),("all",53))
    for _,count in arms:
        c.line(xx(count),34,xx(count),268,LINE,1,"3 4")
        c.mid(xx(count),288,count,15,GREY)
    for n,b,color in ((288,1,BLUE),(224,16,RUST)):
        meta=dict(op="gn",model="resnet",size=n,batch=b,prep="evict")
        vec=[None]*53
        for r in rows("site_signatures",**meta):
            for k in json.loads(r["positions"]):
                assert vec[k] is None
                vec[k]=float(r["contribution_pp"])/int(r["count"])
        now=0
        acc=[0.]
        for i,v in enumerate(vec):
            c.line(xx(i),yy(now),xx(i+1),yy(now+v),color,2.6)
            now+=v
            acc.append(now)
        assert max(acc)<20 and min(acc)>-23
        for a,count in arms:
            r=one("site_composition",**meta,arm=a)
            assert abs(float(r["predicted_pp"])-acc[count])<1e-6
            y=yy(r["actual_pp"])
            c.point(xx(count),y,PAPER,6.8)
            c.point(xx(count),y,color,5.2)
    c.mid(391,308,"按前向顺序，从首处起切换的 GroupNorm 数量",15,GREY)
    return c.finish()


def attention_prefix():
    c=Canvas("attention-prefix","同一模型、同一总长度、三种后缀的整模耗时变化",303)
    x=pos(0,36,65,610)
    y=pos(-90,55,257,18)
    for t in (-80,-60,-40,-20,0,20,40):
        c.end(53,y(t)+5,fmt(t,0,signed=True)+"%",15,GREY)
        c.line(x(0),y(t),x(36),y(t),GREY if t==0 else LINE,1.5 if t==0 else .8)
    for k in (0,4,8,18,27,36):
        c.line(x(k),13,x(k),257,LINE,1,"4 4")
        c.mid(x(k),274,k,15,GREY)
    c.mid(348,293,"从首层开始切换的层数",15,GREY)
    for q,mark,ink,ofs in ((1,"circle",RUST,0),(2,"square",TEAL,5),(128,"diamond",BLUE,-6)):
        s=(0,0.)
        for k in (1,2,4,8,18,27,36):
            r=one("git_attention_dose",model="q25_3",length=2048,chunk=q,arm="new" if k==36 else "first"+str(k))
            assert int(r["switched"])==k and int(r["valid"])
            v=100*(float(r["ratio"])-1)
            c.line(x(s[0]),y(s[1]),x(k),y(v),ink,2.7)
            c.point(x(k),y(v),ink,4.7,mark)
            s=(k,v)
        c.text(626,y(v)+ofs+5,str(q)+" 个",16,ink,700)
        c.end(770,y(v)+ofs+5,pct(r["ratio"]),18,ink,700)
    return c.finish()


def group_grid():
    """Triples change H, not the number of elements added to an entire group."""
    c=Canvas("group-grid","固定每组通道数，在四处边界左右各增减一个通道内元素",254)
    c.mid(40,19,"每组",15,GREY)
    c.mid(40,40,"通道数",15,GREY)
    for j,width in enumerate([4096,8192,16384,32768]):
        l=84+j*174
        c.mid(l+83,19,f"{width:,} 元素 / 组",16,INK,700)
        for k,delta in enumerate([-1,0,1]):
            x=l+k*55
            c.mid(x+27,41,["H−1","H","H+1"][k],14,GREY,700 if k==1 else 400)
            for i,n in enumerate([1,2,4,8,16]):
                y=51+33*i
                if j==0 and k==0:
                    c.mid(40,y+21,n,17,INK,700)
                r=one("group_factorial",boundary=width,per_group=n,shift=delta,baseline="old",arm="new",prep="evict")
                assert r["valid"]=="1"
                hi=r["harmed"]=="1"
                lo=r["gain"]=="1"
                c.rect(x,y,54,32,RBG if hi else GBG if lo else "#f0f3f5")
                c.mid(x+27,y+21,fmt(r["ratio"]),15,RUST if hi else TEAL if lo else GREY,700 if lo or hi else 400)
    x=85
    for tint,txt,col in [(GBG,"加速 18 项",TEAL),(RBG,"回归 27 项",RUST),("#f0f3f5","其余 15 项",GREY)]:
        c.rect(x,228,18,16,tint)
        c.text(x+24,241,txt,15,col,700)
        x+=133
    c.end(766,241,"耗时比  ·  新 / 旧  ·  越小越好",15,GREY)
    return c.finish()


def forecast(groups):
    """Paired errors for a constant test and two partial site extrapolations."""
    g=Canvas("site-error","用首处、前半和全部位置预测全换时的绝对误差中位数，单位为百分点",416)
    axis=pos(.04,100,190,578,log10)
    g.xaxis(axis,[.05,.1,.2,.5,1,2,5,10,20,50,100],46,381,1, size=14)
    g.text(4,27,"改动与样本数",15,GREY)
    schemes=[("first",RUST,"diamond","首处"),("half",TEAL,"circle","前半"),("all",BLUE,"cross","全换")]
    for (key,color,shape,lab),x in zip(schemes,[200,315,431]):
        g.point(x,21,color,6,shape)
        g.text(x+13,27,lab+"推算" if key!="all" else "全换复测",15,color,600)
    for x,lab in ((634,"首处"),(704,"前半"),(772,"全换")):
        g.end(x,27,lab,15,GREY)
    for j,(label,source) in enumerate(groups):
        y=62+j*28
        assert len(set(source[k]["eligible"] for k,_,_,_ in schemes))==1
        g.text(4,y+5,label,15,INK)
        g.end(161,y+5,source["first"]["eligible"],15,GREY)
        pts=[axis(source[key]["median"]) for key,_,_,_ in schemes]
        assert min(pts)>=190 and max(pts)<=578
        g.line(pts[0],y,pts[1],y,GREY,1.6)
        for px,right,(key,color,shape,_) in zip(pts,(634,704,772),schemes):
            g.point(px,y,color,6 if key=="first" else 5,shape)
            g.end(right,y+5,fmt(source[key]["median"]),15,color,700 if key=="half" else 400)
    return g.finish()


def interactions():
    g=Canvas("interactions","单个设置的作用取决于另一个设置。图中 r 为新旧耗时比。",293)
    y=pos(.25,4.3,232,58,log2)
    panels=[(dict(pr=952,cell00=0,x="axis",y="extent_1"),"#952　argmax",("列 256","列 4096"),("首轴","末轴"),True),
            (dict(pr=13321,x="m",y="n",opposite=1),"#13321　INT4",("M = 1","M = 32"),("N = 128","N = 2048"),False),
            (dict(pr=1112,x="hidden_size",y="num_groups"),"#1112　GroupNorm",("长 4096","长 8192"),("1 组","12 组"),False)]
    for i,(q,title,xlab,labels,swap) in enumerate(panels):
        m=one("cross_squares",**q)
        mid=141+254*i
        g.mid(mid,18,title,16,INK,700)
        for tick in (.25,.5,1,2,4):
            g.line(mid-101,y(tick),mid+101,y(tick),GREY if tick==1 else LINE,1.5 if tick==1 else .7,"3 3")
            if not i:
                g.end(32,y(tick)+5,str(tick),15,GREY)
        a,b=mid-53,mid+53
        for j,(color,shape) in enumerate(((TEAL,"circle"),(RUST,"diamond"))):
            g.point(mid-96+102*j,40,color,5,shape)
            g.text(mid-86+102*j,45,labels[j],15,color,600)
            x1,x2=[float(m[f"ratio{j}{k}" if swap else f"ratio{k}{j}"]) for k in (0,1)]
            g.line(a,y(x1),b,y(x2),color,2)
            for px,r in ((a,x1),(b,x2)):
                g.point(px,y(r),color,5.7,shape)
            offset=0
            if i==1:
                offset=-6 if j else 7
            g.end(a-9,y(x1)+5+offset,fmt(x1),14,color,700)
            g.text(b+8,y(x2)+5,fmt(x2),14,color,700)
        g.mid(a,255,xlab[0],15)
        g.mid(b,255,xlab[1],15)
        g.mid(mid,282,"交互倍数　"+fmt(m["interaction_estimate"],2),15,INK,600)
    return g.finish()


def tile_repair():
    """Paired synthetic expansion replays. The long spans are measured, not extrapolated."""
    items=rows("rollback_cases",src="scale",phase="graph")
    pairs={k: {x["member"]:x for x in items if int(x["pair"])==k} for k in range(11)}
    c=Canvas("tile_same_output","两种获得相同 Tile 输出的方式",356)
    c.text(2,20,"原测试输入",15,GREY)
    c.text(145,20,"分支",15,GREY)
    c.point(258,15,TEAL,5,"square")
    c.text(269,20,"提前扩充输入",15,TEAL,700)
    c.point(420,15,RUST,5)
    c.text(431,20,"增大复制次数",15,RUST,700)
    c.end(774,20,"合并版 / 父提交",15,GREY)
    x=pos(.65,125,240,763,log2)
    c.xaxis(x,[1,2,4,8,16,32,64],35,322,baseline=1)
    c.line(x(1.2),35,x(1.2),322,RUST,1.1,"3 4")
    labels={"copy":"整体复制","batch":"分批复制","general":"通用"}
    for j,pr in enumerate(pairs.values()):
        a,b=pr["input"],pr["repeats"]
        assert a["out"]==b["out"] and a["stratum"]==b["stratum"]
        name=" × ".join(str(z) for z in json.loads(b["shape"]))
        y=50+j*26
        c.text(2,y+5,name,15,INK,700)
        c.text(145,y+5,labels[a["stratum"]],15,GREY)
        x0,x1=x(a["before"]),x(b["before"])
        c.line(x0,y,x1,y,LINE,2)
        if abs(x0-x1)<12:
            c.point(x0,y-5,TEAL,4,"square")
            c.point(x1,y+5,RUST,4)
            c.text(x1+14,y+5,fmt(a["before"],1),15,GREY,700)
        else:
            c.point(x0,y,TEAL,5,"square")
            c.point(x1,y,RUST,5)
            c.end(x1-12,y-4,fmt(b["before"],1),15,RUST,700)
    return c.finish()


def t5_decoder():
    data=rows("zoo_transport",entry=10,arm="new")
    assert len(data)==20
    c=Canvas("t5-decoder","T5 解码器中同一 Tile 改动的整体影响与局部耗时估计",419)
    c.point(21,15,BLUE,5,"diamond")
    c.text(34,20,"局部差值 ÷ 旧解码器耗时",15,BLUE,700)
    c.point(249,15,RUST,5)
    c.text(261,20,"整体变慢超过 1%",15,RUST,700)
    c.point(419,15,TEAL,5)
    c.text(432,20,"整体在 ±1% 内",15,TEAL,700)
    c.text(765,20,"越靠右，代价越大",14,GREY,400,"end")
    sizes=sorted({int(t["size"]) for t in data})
    c.end(57,54,"长度",15,GREY,700)
    for col,b in enumerate((1,4)):
        left=79+col*352
        x=pos(-.11,1.76,left,left+317)
        c.mid(left+155,54,"批量 "+str(b),16,INK,700)
        c.rect(x(1),70,x(1.76)-x(1),306,RBG)
        c.xaxis(x,[0,.5,1,1.5],70,376,labels=["0","+0.5%","+1%","+1.5%"],size=15)
        for j,n in enumerate(sizes):
            t,=[m for m in data if int(m["batch"])==b and int(m["size"])==n]
            y=83+j*31
            base=100*(float(t["single_ratio"])-1)
            obs=100*(float(t["ratio"])-1)
            color=RUST if t["direction"]=="slower" else TEAL
            l,r=[100*(float(t[v])-1) for v in ("lower","upper")]
            assert -.11<=l<=obs<=r<=1.76 and -.11<=base<=1.76
            if col==0:
                c.end(58,y+6,f"{n:,}",15,INK,700 if n in (512,1024) else 400)
            c.point(x(base),y-5,BLUE,4.3,"diamond")
            c.line(x(l),y+5,x(r),y+5,color,2)
            c.point(x(obs),y+5,color,4.7)
            if n in (512,1024,2048):
                right=obs>1.40
                c.text(x(obs)+(-11 if right else 11),y+10,pct(t["ratio"]),14,color,700,
                       "end" if right else "start")
    return c.finish()

def t5_spread():
    c=Canvas("t5-spread","批量 4、长度 1024 时 Tile 循环切分和向量宽度的影响",274)
    x=pos(0,9,80,563)
    y=pos(40,2800,218,30,log2)
    c.text(14,17,"Tile 耗时，µs",15,INK,700)
    c.text(203,17,"保持向量宽度 4，增加分组数",15,TEAL,700)
    for t in [64,128,256,512,1024,2048]:
        c.line(71,y(t),574,y(t),PALE,1.3)
        c.end(60,y(t)+5,f"{t:,}",14,GREY)
    c.mid(326,264,"分组数 P",14,GREY,700)
    z=rows("spread_summary",phase="site",batch=4,size=1024)
    series={t["arm"]:float(t["new_us"]) for t in z}
    last=None
    for j in range(10):
        v=series[f"split{1<<j}"]
        assert 40<v<2800
        a,b=x(j),y(v)
        if last:
            c.line(*last,a,b,TEAL,2.5)
        c.point(a,b,TEAL,5)
        if j in (0,3,7):
            c.text(a+10,b-7,f"{v:,.1f}",15,TEAL,700)
        c.mid(a,241,str(1<<j),14,INK)
        last=(a,b)
    c.line(595,20,595,225,LINE)
    c.text(615,17,"保持单组",15,INK,700)
    for key,p,name in (("aa",4,"合并版自比"),("cap2",2,"限宽为 2"),("scalar",1,"限宽为 1")):
        v=series[key]
        yy=y(v)
        c.line(569,yy,608,yy,LINE,1.2,"3 3")
        c.point(617,yy,BLUE,5,"diamond")
        txt=yy+(13 if key=="scalar" else -3 if key=="cap2" else 2)
        c.text(632,txt,name,14,GREY)
        c.text(632,txt+18,f"{v:,.1f} µs",15,BLUE,700)
    return c.finish()


def flash_edge(data):
    """Fixed-grid change in key/value iterations. Slight horizontal offsets disambiguate coincident points."""
    names=[("source","8 / 2 / 128"),("q3","16 / 8 / 128"),("qwen","14 / 2 / 64")]
    series=[("old",RUST,"circle","旧版"),("new",TEAL,"diamond","合并版"),
            ("narrow",BLUE,"square","合并版仅还原分块")]
    c=Canvas("flash-edge","在 64 和 65 个词元之间改变键值分块宽度",262)
    c.text(3,18,"单次耗时 · μs",15,GREY,700)
    for j,(arm,col,sym,word) in enumerate(series):
        dx=(319,420,534)[j]
        c.point(dx,13,col,5,sym)
        c.text(dx+12,19,word,15,col,700)
    c.end(773,19,"FP16",14,GREY)
    y=pos(10,40,222,59)
    for j,(geom,title) in enumerate(names):
        dx=47+247*j
        x=pos(63,66,dx+15,dx+196)
        c.mid(dx+104,46,title,16,INK,700)
        c.rect(x(64),59,x(65)-x(64),163,GBG)
        for t in (10,20,30,40):
            c.line(dx,y(t),dx+211,y(t),LINE,.9)
            if not j:
                c.end(dx-12,y(t)+5,t,14,GREY)
        for q in range(63,67):
            c.mid(x(q),245,q,15,INK if q in (64,65) else GREY,700 if q in (64,65) else 400)
        for index,(arm,color,sym,_) in enumerate(series):
            pts=[]
            for q in range(63,67):
                u=data[geom,q,arm]
                assert 10<u<40
                pts.append((x(q)+3*(index-1),y(u)))
            for a,b in zip(pts,pts[1:]):
                c.line(*a,*b,color,2.1,"4 3" if index==2 else "")
            for a in pts:
                c.point(*a,color,4.4,sym)
    return c.finish()
