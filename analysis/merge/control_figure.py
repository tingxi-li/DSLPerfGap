"""Mechanism and collateral effects for the held inputs of GatherElements."""
from argparse import ArgumentParser
import json
from pathlib import Path

from book import FIGURES, ROOT, rows
from figures import Canvas, BLUE, RUST, TEAL, INK, GREY, GBG, RBG, LINE, pos
from paper_figure import render

OUT = ROOT/"work/gather-controls.pdf"
H = 340
ALT = ("ONNX Runtime #4989 on an A100. Time divided by the parent time on 16 held workloads. "
       "One element per thread clears the regression on input 2, but gives up all 13 confirmed gains. "
       "Four elements preserve those gains. The adjusted range for input 2 straddles 1.20.")
ARMS = (
    ("w1", "new", BLUE, "square", "16 (merged)"),
    ("w4", "control", TEAL, "diamond", "4"),
    ("w1", "control", RUST, "circle", "1"),
)


def values():
    data = rows("intervention_effects", pr=4989, panel="held", unique=1, method="joint")
    g = {(int(t["original"]), t["arm"]):t for t in data}
    assert len(data)==len(g)==32
    for i in range(1, 17):
        a,b = (g[i, k] for k in ("w1", "w4"))
        assert a["parameters"]==b["parameters"] and a["new_ratio"]==b["new_ratio"]
        if i==2:
            assert json.loads(a["parameters"])["shape"]==[32,48] and a["source"]=="loss"
            assert a["saved2"]=="1" and b["alternative"]=="open"
        if i>=4:
            assert a["source"]=="gain" and a["forfeited"]==b["retained"]=="1"
        if i in (1,3):
            assert a["source"]=="other"
        for j,(arm,key,color,shape,_) in enumerate(ARMS):
            q = g[i,arm]
            lo,r,hi = (float(q[key+"_"+k]) for k in ("lo","ratio","hi"))
            assert .2 < lo <= r <= hi < 1.93
            yield i,j,color,shape,lo,r,hi


def chart():
    c=Canvas("gather-controls", ALT, H)
    c.text(4,18,"Time / parent time",16,INK,700)
    c.text(223,18,"Elements per thread",14,GREY)
    for (_,_,color,shape,label), x in zip(ARMS,(376,501,552),strict=True):
        c.point(x,13,color,5,shape)
        c.text(x+11,18,label,15,color,700)
    c.end(771,18,"Lower is faster",14,GREY)
    x=pos(.5,16.5,49,770)
    y=pos(.20,1.96,270,35)
    c.rect(49,35,721,y(1.2)-35,RBG)
    c.rect(49,y(1/1.1),721,270-y(1/1.1),GBG)
    c.rect(x(1.53),35,x(.94)-x(0),235,"#f6d09c",.31)
    for v in (.25,.5,.75,1,1.2,1.5,1.75):
        color=RUST if v==1.2 else INK if v==1 else GREY
        c.line(49,y(v),770,y(v),color if v in (1.2,1) else LINE,1.2 if v in (1.2,1) else .7,
               "5 3" if v==1.2 else "")
        c.end(42,y(v)+4.5,f"{v:.2f}",13.5,color,700 if v in (1,1.2) else 400)
    c.line(49,y(1/1.1),770,y(1/1.1),TEAL,1.2,"5 3")
    for i in range(1,17):
        c.mid(x(i),287,i,14,INK,700 if i==2 else 400)
    for i,j,color,shape,lo,r,hi in values():
        cx=x(i)+11*(j-1)
        c.line(cx,y(lo),cx,y(hi),color,1.25)
        for v in (lo,hi):
            c.line(cx-3,y(v),cx+3,y(v),color,1.25)
        c.point(cx,y(r),color,4.1 if j!=1 else 5.1,shape)
    c.text(205,56,"Input 2   ·   32 × 48",16,INK,700)
    c.text(205,83,"1.67×  →  1.33×  →  1.00×",16,INK)
    c.text(482,56,"Inputs 4–16",16,INK,700)
    c.text(482,83,"All 13 gains remain at 4, none at 1.",15,INK)
    c.line(134,51,193,51,"#916134",1.1)
    c.mid(410,307,"Held workload ID",14,INK,700)
    c.line(4,314,771,314,LINE)
    c.text(4,333,"Whiskers span simultaneous bounds.",14,GREY)
    c.end(771,333,"Dashed lines mark 1.10× speedup and 20% slowdown.",14,GREY)
    return FIGURES / (c.finish()+".svg")


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    render(p.parse_args().out,chart,H,"A workload trade-off in ONNX Runtime GatherElements",
           ALT,("Input 2","Elements per thread","Held workload","Whiskers"),100)
