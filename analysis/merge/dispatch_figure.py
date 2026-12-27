"""Fixed-input branch interventions for the two unit-step reversals."""
from argparse import ArgumentParser
from math import floor,ceil,log2
from pathlib import Path
from book import FIGURES, ROOT, rows, fmt
from figures import Canvas, INK, GREY, LINE, BLUE, RUST, TEAL, PALE, pos

HEIGHT=477
FIG="neighbors-dispatch"
TITLE="Paddle TopK and RMSNorm on the A100"
ALT=("Historical dispatch versus a host-only intervention on the same input. "
     "The denominator is the historical parent at each workload. "
     "Whiskers show paired timing intervals, with the two confirmation medians averaged for each dot.")
TOP,RMS="45312","77098"
AXES=(
    (TOP,"A   TopK     #45312     /     10 rows × 300,000 columns",
     ((0,"native","k = 10","Default, capacity 2"),
      (0,"cap1","k = 10","Force capacity 1"),
      (-1,"native","k = 9","Default, capacity 1"),
      (-1,"cap2","k = 9","Force capacity 2"))),
    (RMS,"B   RMSNorm     #77098     /     1,024 rows, BF16",
     ((0,"native","n = 102,400","Default, vector 8"),
      (0,"narrow","n = 102,400","Disable vector 8"),
      (0,"fallback","n = 102,400","Disable both"),
      (0,"unaligned","n = 102,400","Scale offset +2 B"),
      (1,"native","n = 102,401","Default, two calls"))),
)


def examples():
    for p,title,spec in AXES:
        n,m=("300000","10") if p==TOP else ("102400","1024")
        effects=rows("unit_dispatch_effects",pr=p,base=n,m=m,phase="cold")
        index={(int(x["step"]),x["comparison"]):x for x in effects}
        series=[]
        for step,name,argument,dispatch in spec:
            t=index[step,name]
            assert t["reference"]=="old" and t["valid"]=="1" and t["topic"]=="seen"
            assert float(t["lo"])<=float(t["ratio"])<=float(t["hi"])
            series.append((argument,dispatch,t))
        yield title,series


def chart():
    evidence=list(examples())
    # Each row has its own matched old-code time. The log scale is shared.
    low=min(float(t["lo"]) for _,panel in evidence for _,_,t in panel)
    high=max(float(t["hi"]) for _,panel in evidence for _,_,t in panel)
    a,b=min(-1,floor(log2(low/.98))),max(1,ceil(log2(high/.98)))
    ticks=[2**z for z in range(a,b+1)]
    left,right=298,538
    x=pos(2**a,2**b,left,right,log2)
    canvas=Canvas(FIG,ALT,HEIGHT)
    for j,(title,panel) in enumerate(evidence):
        top=18+207*j
        canvas.text(3,top,title,16,INK,700)
        y=top+25
        canvas.text(3,y,"Input",14,GREY)
        canvas.text(111,y,"Selected path",14,GREY)
        canvas.mid((left+right)/2,y,"Time ratio  ·  log scale",14,GREY)
        canvas.end(623,y,"Old (µs)",14,GREY)
        canvas.end(697,y,"Test (µs)",14,GREY)
        canvas.end(771,y,"Ratio",14,GREY)
        y+=10
        end=y+28*len(panel)
        canvas.rect(x(10/11),y,x(1.10)-x(10/11),end-y,PALE)
        canvas.line(3,y,771,y,INK,1)
        canvas.line(3,end,771,end,LINE,.9)
        canvas.xaxis(x,ticks,y,end,baseline=1)
        canvas.line(x(1.2),y,x(1.2),end,RUST,.9,"3,4")
        for i,(val,name,t) in enumerate(panel):
            v=y+28*i+14
            if i:
                canvas.line(3,v-14,275,v-14,LINE,.65)
                canvas.line(559,v-14,771,v-14,LINE,.65)
            canvas.text(3,v+5,val,14,INK)
            canvas.text(111,v+5,name,14,INK,700 if t["comparison"]=="native" else 400)
            shade={"loss":RUST,"gain":TEAL}.get(t["label"],GREY)
            xs,xe=x(t["lo"]),x(t["hi"])
            canvas.line(xs,v,xe,v,shade,2.2)
            for q in (xs,xe):
                canvas.line(q,v-5,q,v+5,shade,1.5)
            canvas.point(x(t["ratio"]),v,shade,4.1,"circle" if t["comparison"]=="native" else "square")
            for z,key in ((623,"before"),(697,"after")):
                canvas.end(z,v+5,fmt(t[key],1),15,INK)
            canvas.end(771,v+5,fmt(t["ratio"],3),15,shade,700)
    for at,shape,what in ((8,"circle","Default dispatch"),(174,"square","Intervention")):
        canvas.point(at,444,BLUE,4,shape)
        canvas.text(at+12,449,what,14,INK)
    for at,col,what in ((316,TEAL,"Gain"),(393,RUST,"Loss"),(470,GREY,"Other")):
        canvas.rect(at,438,12,12,col)
        canvas.text(at+18,449,what,14,INK)
    canvas.text(563,449,"Dashed rule at 1.20",14,RUST)
    canvas.text(3,470,"Whiskers span paired bounds across two confirmation runs and two old captures. Lower ratios are faster.",14,GREY)
    return FIGURES/(canvas.finish()+".svg")


def write(dest):
    from paper_figure import render
    # Nine rows and three ticks per axis give 70 paths. A zero-width interval may omit its connector.
    render(dest/"dispatch-controls.pdf",chart,HEIGHT,TITLE,ALT,
           ["TopK","Time ratio","RMSNorm","Gain","Loss","Scale offset","Force capacity"],min_paths=60)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/"work")
    write(p.parse_args().out)
