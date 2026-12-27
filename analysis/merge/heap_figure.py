"""When the old arm crosses a host allocation boundary at the same GPU grid."""
from argparse import ArgumentParser
from pathlib import Path

from book import FIGURES,ROOT,rows
from figures import Canvas,W,INK,LINE,RUST,TEAL,BLUE,GREY,pos
from heapdoc import SIZES,STATIC
from paper_figure import render

OUTPUT=ROOT/"work/nms-boundary.pdf"
H=317
ALT=("Torchvision #8766 and disjoint FP32 boxes on one A100 host. Three interventions move the "
     "CPU allocation threshold. A one-box speedup transition moves with it. Near 32 MiB, "
     "the original NMS and a fresh destination copy both become slower when crossing the "
     "threshold. GPU NMS and a copy into reused memory are much less sensitive.")


def matrix(c,g):
    c.text(5,20,"A. Where the PR starts to help",16,INK,700)
    c.text(5,41,"New / old NMS time, by allocator setting",13.5,GREY)
    centers=(114,196,278)
    c.mid(41,67,"Boxes",14,INK,700)
    for x,(mode,k) in zip(centers,STATIC.items()):
        c.mid(x,67,f"{k:,}",14,INK,700)
    for j,n in enumerate(SIZES):
        y=86+j*27
        c.mid(41,y+5,f"{n:,}",13.8,INK,700 if n in (16383,16384) else 400)
        for x,(mode,k) in zip(centers,STATIC.items()):
            row=g[mode,n,8766]
            expected="loss" if n<k else "gain"
            assert row["decision"]==row["strict"]==expected,(mode,n,row["decision"],row["strict"])
            bad=expected=="loss"
            fg=RUST if bad else TEAL
            c.rect(x-40,y-12,80,25,"#fce5dd" if bad else "#d9efe9")
            c.mid(x,y+5,f"{float(row['ratio']):.2f}×",14,fg,700)
            if n==k:
                c.line(x-40,y-13,x+40,y-13,INK,2.2)
    c.rect(7,275,13,13,"#fce5dd")
    c.text(25,286,"Slower",13.2,RUST,700)
    c.rect(91,275,13,13,"#d9efe9")
    c.text(109,286,"Faster",13.2,TEAL,700)
    c.line(170,282,193,282,INK,2.2)
    c.text(199,286,"Allocation change",13.2,INK,600)


def timings(c,g,pr,left):
    nms=pr==8766
    title,old,new=(("B. Complete NMS","Old","New") if nms else
                   ("C. Copy to CPU","Fresh","Reused"))
    c.text(left+9,20,title,16,INK,700)
    c.text(left+9,41,"Wall time (ms)",13.5,GREY)
    c.point(left+15,62,RUST,4.0,"diamond")
    c.text(left+24,67,old,13.5,RUST,700)
    c.point(left+106,62,BLUE,3.5,"circle")
    c.text(left+115,67,new,13.5,BLUE,700)
    margin=left+35
    y=pos(0,32,248,77)
    for val in (0,10,20,30):
        c.end(margin-7,y(val)+4,val,13,GREY)
        c.line(margin,y(val),left+211,y(val),LINE,.85)
    x0,x1=left+72,left+176
    for j,n in enumerate((16383,16384)):
        c.mid((x0,x1)[j],267,f"{n:,}",13,INK)
    for side,color,shape in (("old",RUST,"diamond"),("new",BLUE,"circle")):
        panel=[g["middle",n,pr] for n in (16383,16384)]
        values=[float(t[side+"_us"])/1000 for t in panel]
        c.line(x0 if nms else x0+(-8 if side=="old" else 8),y(values[0]),x1,y(values[1]),color,2)
        for j,(x,t) in enumerate(zip((x0,x1),values)):
            assert 0<t<32
            # The two transfer timings are close at N=16,383.
            dx=(-8 if side=="old" else 8) if not nms and j==0 else 0
            c.point(x+dx,y(t),"#ffffff",6,shape)
            c.point(x+dx,y(t),color,4.9 if shape=="diamond" else 4.1,shape)
            if not nms and j==0:
                c.mid(x+dx*3.0,y(t)-9,f"{t:.2f}",13,color,700)
            elif nms and j==1 and side=="old":
                c.text(x+7,y(t)+6,f"{t:.2f}",13,color,700)
            else:
                c.mid(x-5 if nms and not j and side=="old" else x,y(t)-10,f"{t:.2f}",13,color,700)
            c.parts[-1]=c.parts[-1].replace("<text ", '<text style="paint-order:stroke;stroke:white;stroke-width:2.4px" ')
    c.mid(left+123,286,"Boxes",13.2,GREY)


def chart():
    q=rows("nms_heap_effects",geometry="disjoint")
    g={(t["mode"],int(t["n"]),int(t["pr"])):t for t in q}
    assert len(g)==len(q)==84
    c=Canvas("nms-boundary",ALT,H)
    matrix(c,g)
    for x,pr in ((329,8766),(553,0)):
        c.line(x,3,x,289,LINE,1)
        timings(c,g,pr,x)
    c.line(5,295,W-5,295,LINE,1)
    c.text(6,311,"Columns in A mark the first mask size above each threshold.",13,GREY)
    c.end(W-5,311,"B and C use the center setting. Mask grid in B is 256 × 256.",13,GREY)
    return FIGURES/(c.finish()+".svg")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=OUTPUT)
    render(cli.parse_args().out,chart,H,"A CPU allocation boundary reverses the effect of Torchvision #8766",
           ALT,("16,320","16,384","16,448","Complete NMS","Copy to CPU"),55)
