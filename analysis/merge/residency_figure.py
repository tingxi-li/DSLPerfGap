"""Identical binary, adjacent dynamic reservations and two negative controls."""
from argparse import ArgumentParser
from pathlib import Path

from book import FIGURES,ROOT,one,rows
from figures import Canvas,GREY,INK,TEAL,BLUE,RUST,LINE,GBG,RBG,pos
from paper_figure import render

OUT=ROOT/"work/topk-resource.pdf"
H=353
ALT=("PyTorch TopK, FP32 sorted k = 32, width 32,768 on the A100. "
     "With 512 threads per block, reserving one additional byte decreases the parent "
     "binary's driver limit from four blocks per SM to three. At 432 rows, this "
     "reproduces a slowdown. The same byte has little effect on the new binary. "
     "Points are means of two confirmation medians. Lines show the envelope of paired intervals.")


def chart():
    c=Canvas("topk-resource",ALT,H)
    q=rows("residency_cases",phase="cold",group="p32n32768",ordered=1)
    values={(int(t["m"]),t["contrast"]):t for t in q}
    assert len(q)==len(values)==36*8
    check=one("residency_checks",primary=1,run=1)
    assert (check["cutoff"],check["device_sm"],check["static"])==("40832","108","128")
    a=pos(.87,1.41,164,365)
    x=pos(.87,1.41,525,726)
    def interval(t,y,fn,color,mark):
        lo,hi,mid=[float(t[k]) for k in ("lo","hi","ratio")]
        assert .87<lo<=mid<=hi<1.41
        c.line(fn(lo),y,fn(hi),y,color,1.9)
        for z in (lo,hi):
            c.line(fn(z),y-3,fn(z),y+3,color,1.2)
        c.point(fn(mid),y,color,4.2,mark)

    c.text(5,20,"A. One extra byte at 432 rows",17,INK,700)
    c.text(5,43,"Time ratio  ·  sorted FP32 TopK, k = 32",14,GREY)
    c.text(396,20,"B. The same change at neighboring row counts",16.5,INK,700)
    c.text(396,43,"Time ratio  ·  32,768 columns, 512 threads per block",14,GREY)
    c.line(380,5,380,342,LINE)
    c.rect(1,101,368,40,RBG)
    c.rect(1,141,368,40,GBG)
    c.rect(1,181,368,40,GBG)
    c.rect(392,131,377,134,RBG)
    for fn in (a,x):
        c.rect(fn(.95),64,fn(1.05)-fn(.95),236,"#dae7eb",.65)
        c.xaxis(fn,(.9,1,1.1,1.2,1.3,1.4),64,300,1,size=13)
        c.line(fn(1.2),64,fn(1.2),300,RUST,1.1,"4 4")
    main=(("declaration","New / old at 0 B",BLUE,"square"),
          ("restrict","Old, D+1 / D",RUST,"diamond"),
          ("below","Old, D−1 / D",TEAL,"circle"),
          ("placebo","New, D+1 / D",TEAL,"circle"),
          ("before","New / old at D",BLUE,"square"),
          ("after","New / old at D+1",BLUE,"square"))
    for i,(col,title,fill,shape) in enumerate(main):
        t=values[432,col]
        y=81+40*i
        c.text(6,y+5,title,14,INK,700 if col=="restrict" else 400)
        c.end(153,y+5,f"{float(t['ratio']):.2f}",14,fill,700)
        interval(t,y,a,fill,shape)

    for i,m in enumerate((323,324,325,378,431,432,433)):
        y=81+33.7*i
        t=values[m,"restrict"]
        assert (t["space0"],t["space1"],t["active0"],t["active1"])==("40832","40833","4","3")
        c.end(431,y+5,str(m),15,INK,700 if m==432 else 400)
        c.text(447,y+5,"rows",13,GREY)
        interval(t,y-5,x,RUST,"diamond")
        interval(values[m,"declaration"],y+5,x,BLUE,"square")
        c.end(766,y+5,f"{float(t['ratio']):.2f}",14,RUST,700)
    c.text(5,344,"D = 40,832 B of unused dynamic shared memory",13,GREY)
    c.point(403,339,RUST,4,"diamond")
    c.text(413,344,"Old, D+1 / D",14,RUST,700)
    c.point(525,339,BLUE,4,"square")
    c.text(536,344,"New / old at 0 B",14,BLUE,700)
    return FIGURES/(c.finish()+".svg")


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--out",type=Path,default=OUT)
    render(cli.parse_args().out,chart,H,"Changing only a TopK resource reservation",ALT,
           ("432","40,832","Old, D+1","32,768","FP32"))
