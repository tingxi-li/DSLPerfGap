"""Publication vector graphic for the public-panel augmentation experiment."""
from argparse import ArgumentParser
from pathlib import Path
from book import FIGURES,ROOT,rows,one
from figures import Canvas,INK,BLUE,RUST,TEAL,PALE,GREY,LINE,GBG,RBG,pos
from paper_figure import render

OUT=ROOT/"work/merge-augmentation.pdf"
H=381
ALT=("Each original panel passes. Even the worst single added workload leaves geometric mean speedup "
     "above 1.10 for all eight PRs with a regression. Four Paddle changes pass both aggregate checks "
     "under every choice from their respective 16 additional tests.")


def curves(c):
    c.text(4,20,"A. Lowest geometric mean speedup",16,INK,700)
    c.text(4,43,"Original panel plus k of 16 held workloads",14,GREY)
    x=pos(0,16,43,328)
    y=pos(.90,1.65,294,65)
    c.rect(43,65,285,y(1.10)-65,GBG)
    c.rect(43,y(1.10),285,294-y(1.10),RBG)
    for v in (.9,1.,1.1,1.2,1.4,1.6):
        color=RUST if v==1.1 else GREY
        c.line(x(0),y(v),x(16),y(v),color if v==1.1 else LINE,1,"4 3" if v==1.1 else "")
        c.end(36,y(v)+4,f"{v:.2f}" if v==1.1 else f"{v:.1f}",13,color,700 if v==1.1 else 400)
    for k in range(0,17,2):
        c.mid(x(k),313,str(k),13,INK)
        c.line(x(k),294,x(k),299,GREY,.8)
    c.mid(185,340,"Extra workloads  ·  k",14,GREY)
    for p,col,shape in ((45312,TEAL,"circle"),(11053,BLUE,"square")):
        pts=sorted((int(t["k"]),float(t["speed"])) for t in rows("augment_curves",pr=p,field="first"))
        assert len(pts)==17 and all(.9<v<1.65 for k,v in pts)
        for (j,v),(k,w) in zip(pts,pts[1:]):
            c.line(x(j),y(v),x(k),y(w),col,1.8)
        for k,v in pts:
            c.point(x(k),y(v),col,3.4,shape)
        if p==45312:
            c.text(x(5),y(1.51),"Paddle #45312",14,col,700)
            k,v=min(pts,key=lambda z:z[1])
            c.mid(x(k),y(v)-15,f"{v:.3f}×",13,col,700)
        else:
            c.text(x(7),y(1.024),"ORT #11053",14,col,700)
            c.line(x(1)+4,y(pts[1][1])+1,x(2.4),y(1.159),col)
            c.text(x(2.5),y(1.159)+4,"1.179×",13,col,700)


def matrix(c):
    c.text(355,20,"B. Can the aggregate fall below 1.10×?",16,INK,700)
    c.text(355,43,"Worst single slowdown and minimum aggregate speedups",14,GREY)
    c.text(355,73,"Project / PR",13,GREY,700)
    xi=(510,583,658,734)
    for j,label in enumerate(("Slowdown","G  ·  1","G  ·  any","T  ·  any")):
        c.mid(xi[j],73,label,13,GREY,700)
    c.line(355,81,771,81,LINE)
    q=rows("augment_panels",harm=1)
    assert len(q)==8 and all(x["one_pass"]=="1" for x in q)
    for j,t in enumerate(q):
        m=one("augment_sum_panels",pr=t["pr"])
        y=98+25*j+(7 if j>2 else 0)
        label={"J":"ORT","K":"PyTorch","FW":"Paddle"}[t["frame"]]
        c.text(355,y+5,label+" #"+t["pr"],13,INK)
        assert float(t["maximum"])>1.20 and int(m["screen_k"])>0
        c.mid(xi[0],y+5,f'{float(t["maximum"]):.2f}×',13,INK,700)
        for x,r in zip(xi[1:],(t["one"],t["minimum"],m["screen_min"])):
            value=float(r)
            yes=value>=1.1
            c.rect(x-36,y-11,72,23,GBG if yes else RBG)
            c.mid(x,y+5,f"{value:.3f}×",13,TEAL if yes else RUST,700)
        if j==2:
            c.line(355,y+16,771,y+16,LINE)
    c.line(355,297,771,297,LINE)
    c.text(355,318,"G = geometric mean",13.5,INK,700)
    c.text(508,318,"T = parent / merged total time",13.5,INK,700)
    c.text(355,340,"1 = worst single addition",13.5,GREY)
    c.text(534,340,"any = worst of 65,535 subsets",13.5,GREY)


def chart():
    c=Canvas("merge-augmentation",ALT,H)
    curves(c)
    c.line(342,5,342,345,LINE)
    c.line(4,353,771,353,LINE)
    c.text(4,373,"A100   ·   All original panels pass G. PyTorch #46170 starts at T = 1.072×, below 1.10× before any addition.",14,GREY)
    matrix(c)
    return FIGURES/(c.finish()+".svg")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=OUT)
    render(cli.parse_args().out,chart,H,"Adding slowdown cases to a published benchmark",ALT,
           ("1.179","67.09","65,535","PyTorch","Paddle","1.204"))
