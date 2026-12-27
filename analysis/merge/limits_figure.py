"""Historical PyTorch TopK, the runtime launch intervention and constant-volume rows."""
from argparse import ArgumentParser
from pathlib import Path
from math import log2

from book import FIGURES,ROOT,one,rows
from figures import Canvas,W,GREY,INK,TEAL,BLUE,RUST,LINE,GBG,RBG,pos
from paper_figure import render

OUT=ROOT/"work/topk-limits.pdf"
H=366
ALT=("PyTorch TopK on an A100, time at the 512 limit divided by time at the 1024 limit. "
     "The initial benchmark and the later complaint can both be reproduced. "
     "At the three confirmed field losses the launch-only change slows down the kernel. "
     "The new declaration in isolation slightly reduces time on these same examples.")


def label(c,x,y,color,mark,text):
    c.point(x,y-4,color,4,mark)
    c.text(x+9,y,text,13,INK)


def examples(c):
    c.text(4,19,"A. Published inputs and A100 replay",16,INK,700)
    c.text(4,42,"Input shape",14,GREY)
    c.text(115,42,"512 / 1024 time ratio",14,GREY)
    c.text(309,19,"B. Matched controls",16,INK,700)
    c.text(309,42,"Ratio at each step",14,GREY)
    c.rect(1,60,508,155,GBG)
    c.rect(1,226,508,80,RBG)
    scales=[pos(.55,1.72,a,b) for a,b in ((117,291),(318,503))]
    for x in scales:
        for n in (.6,1,1.2,1.6):
            c.line(x(n),60,x(n),306, GREY if n==1 else RUST if n==1.2 else LINE,1,
                   "3 3" if n==1.2 else "")
            c.mid(x(n),321,f"{n:.1f}",13,GREY)
    for pr,n,offset in ((60314,8,71),(63431,4,237)):
        for j in range(1,n+1):
            t=one("bounds_reported",edge=60314,main=1,source=pr,external=j,phase="cold")
            y=offset+(j-1)*19
            if j==1:
                y+=2
            c.end(102,y+4,t["shape"].replace("x","×"),12.8,INK)
            for axis,left,right,marker,clr in ((scales[0],"reported_ratio","ratio","square",BLUE),
                                               (scales[1],"launch_ratio","declaration_ratio","diamond",RUST)):
                split=abs(axis(t[left])-axis(t[right]))<8
                c.line(axis(t[left]),y-(3 if split else 0),axis(t[right]),y+(3 if split else 0),GREY,1.35)
                if left=="reported_ratio":
                    center=y+(3 if split else 0)
                    c.line(axis(t["lo"]),center,axis(t["hi"]),center,TEAL,1.9)
                c.point(axis(t[left]),y-(3 if split else 0),clr,4.0,marker)
                c.point(axis(t[right]),y+(3 if split else 0),TEAL,3.6)
    label(c,22,349,BLUE,"square","Reported")
    label(c,137,349,TEAL,"circle","A100")
    label(c,315,349,RUST,"diamond","Cap only")
    label(c,406,349,TEAL,"circle","Declaration")


def volume(c):
    c.text(528,19,"C. Same input and output size",16,INK,700)
    c.text(528,42,"512 / 1024  ·  k = row width / 8",14,GREY)
    x=pos(8,20,564,762)
    y=pos(.55,1.72,306,60)
    c.rect(x(8),60,x(20)-x(8),y(1.20)-60,RBG)
    c.rect(x(8),y(1/1.1),x(20)-x(8),306-y(1/1.1),GBG)
    for r in (.6,.8,1.,1.2,1.4,1.6):
        c.end(556,y(r)+4,f"{r:.1f}",13,GREY)
        c.line(x(8),y(r),x(20),y(r),RUST if r==1.2 else GREY if r==1 else LINE,
               1,"3 3" if r==1.2 else "")
    for tick in (8,10,12,14,16,18,20):
        c.mid(x(tick),321,str(tick),13,GREY)
    c.mid(662,349,"Row width  ·  log₂ elements",13,INK)
    for dt,color,shape in ((32,BLUE,"square"),(16,TEAL,"circle")):
        values=[t for t in rows("bounds_cases",edge=60314,phase="cold",part="volume",dtype=dt)
                if 8*int(t["k"])==int(t["n"])]
        assert len(values)==13 and {int(t["count"]) for t in values}=={4194304}
        assert all(int(t["k"])*int(t["m"])==524288 for t in values)
        series=sorted((log2(int(t["n"])),float(t["ratio"])) for t in values)
        assert all(.55<r<1.72 for _,r in series)
        for (p,a),(q,b) in zip(series,series[1:]):
            c.line(x(p),y(a),x(q),y(b),color,1.6)
        for p,r in series:
            c.point(x(p),y(r),color,4.4 if dt==32 else 3.0,shape)
    label(c,579,80,BLUE,"square","FP32")
    label(c,648,80,TEAL,"circle","FP16")
    c.text(x(10)+7,y(.70)+9,"0.70",13,BLUE,700)
    c.mid(x(16),y(1.47)-11,"1.47",13,BLUE,700)


def chart():
    c=Canvas("topk-limits",ALT,H)
    examples(c)
    c.line(516,7,516,358,LINE)
    volume(c)
    return FIGURES/(c.finish()+".svg")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    render(parser.parse_args().out,chart,H,"Reproducing the PyTorch TopK launch-limit regression",ALT,
           ("1.2","A100","0.70","1.47","FP16","FP32"))
