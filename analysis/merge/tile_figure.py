"""A three-panel figure connecting the ONNX Runtime microbenchmark to T5 decoder scoring."""
from argparse import ArgumentParser
from math import log2
from pathlib import Path
import json

from paper_figure import render

from book import ROOT, FIGURES, one, rows, yes
from figures import Canvas, W, RUST, TEAL, INK, GREY, LINE, BLUE, pos

H=284
OUTPUT=ROOT/"work/tile-study.pdf"
ALT=("ONNX Runtime Tile on A100. Eighteen published workloads improve, but four of sixteen "
     "other inputs regress. At width 1,024, input-based work allocation uses one block and "
     "takes 60.42 microseconds versus 8.19 for output-based allocation. T5 decoder scoring "
     "slows by 1.61 percent at this length. The follow-up repair removes the spike.")


def axis(c,y,x0,x1,ticks):
    for tick in ticks:
        c.end(x0-6,y(tick)+4,f"{tick:g}",13,GREY)
        c.line(x0,y(tick),x1,y(tick),LINE,.9)


def public(c):
    values=rows("ort_cells",pr=11053,phase="graph",relation="primary")
    exposed=sorted([q for q in values if int(q["public"])],key=lambda t:int(t["public"]))
    hold=sorted([q for q in values if q["core"]=="1" and q["dev"]=="0"],key=lambda t:int(t["index"]))
    assert len(exposed)==18 and all(float(t["upper"])<1 for t in exposed)
    assert len(hold)==16 and sum(yes(t,"harmed") for t in hold)==4
    assert not set(t["index"] for t in exposed)&set(t["index"] for t in hold)
    assert all(yes(t,"valid") for t in exposed+hold)
    c.text(3,20,"A. Benchmark coverage",16,INK,700)
    c.text(3,42,"New / old Tile time  ·  log scale",14,GREY)
    y=pos(.32,130,212,74,log2)
    x=pos(0,36,30,247)
    c.rect(x(0),y(130),x(18.95)-x(0),y(.32)-y(130),"#eef7f5")
    axis(c,y,x(0),x(36),[.5,1,4,16,64])
    c.line(x(0),y(1),x(36),y(1),GREY,1.15)
    c.line(x(0),y(1.2),x(36),y(1.2),RUST,.9,"2 2")
    for group,start in [(exposed,1),(hold,20)]:
        for j,t in enumerate(group,start):
            color=TEAL if group is exposed else RUST if yes(t,"harmed") else GREY
            c.line(x(j),y(t["lower"]),x(j),y(t["upper"]),color,1.2)
            c.point(x(j),y(t["ratio"]),color,3.6 if color==RUST else 2.55,
                    "diamond" if color==RUST else "circle")
    c.end(x(34),y(67)-5,"67×",13,RUST,700)
    for ht,a,b,name,color in [(230,0,18.95,"18 published",TEAL),(230,19,36,"16 held out",INK)]:
        c.mid((x(a)+x(b))/2,ht,name,14,color,700)
    c.mid((x(0)+x(18.95))/2,252,"0 regressions",13,TEAL)
    c.mid((x(19)+x(36))/2,252,"4 regressions",13,RUST,700)
    c.line(37,64,57,64,RUST,1.2,"3 2")
    c.text(62,68,"1.20 threshold",13,RUST,700)
    c.mid(x(18),278,"One marker per input",13,GREY)


def compare(c,local):
    if local:
        left,right=303,503
        title,sub="B. Allocation control","Tile time (µs)  ·  forced schedule"
        y=pos(0,73,212,74)
        ticks=[0,20,40,60]
        label1,label2="Input","Output"
    else:
        left,right=560,768
        title,sub="C. Decoder impact","T5 scoring time change (%)"
        y=pos(-.11,2.02,212,74)
        ticks=[0,.5,1,1.5,2]
        label1,label2="#11053","Fix #11187"
    c.text(left-30,20,title,16,INK,700)
    c.text(left-30,42,sub,14,GREY)
    c.point(left+1,61,RUST,4.6,"diamond")
    c.text(left+11,66,label1,13.5,RUST,700)
    c.point(left+89,61,BLUE,3.7)
    c.text(left+99,66,label2,13.5,BLUE,700)
    axis(c,y,left,right,ticks)
    if not local:
        c.line(left,y(1),right,y(1),RUST,1.1,"3 3")
    for i,n in enumerate([1023,1024,1025]):
        x=left+(right-left)*(i+.5)/3
        t=one("rollback_cases",index=i+10,phase="graph")
        z=one("zoo_sites",entry=10,run=0,site=0,batch=4,size=n)
        assert json.loads(t["shape"])==json.loads(z["shape"])==[1,1,n]
        assert json.loads(t["out"])==[1,512,n] and json.loads(z["out"])==[4,n,n]
        assert t["blocks"]==z["blocks"]==("4","1","5")[i] and (t["dtype"],z["dtype"])==("f32","int64")
        if local:
            a,b=float(t["input_us"]),float(t["output_us"])
            label=f"{a:.2f}"
        else:
            v=[one("zoo_transport",entry=10,batch=4,arm=arm,size=n) for arm in ("new","fix")]
            assert all(q["stable"]=="1" and int(q["total"])==1 for q in v)
            a,b=(100*(float(q["ratio"])-1) for q in v)
            label=f"+{a:.2f}"
            for q,col in zip(v,[RUST,BLUE]):
                c.line(x,y(100*(float(q["lower"])-1)),x,y(100*(float(q["upper"])-1)),col,1.6)
        c.line(x,y(a),x,y(b),GREY,1.4)
        c.point(x,y(a),RUST,5.1,"diamond")
        c.point(x,y(b),BLUE,4)
        c.mid(x,y(a)-(10 if local or a>1 else 11),label,13.5,RUST,700)
        if local:
            c.text(x+6,y(b)+4,f"{b:.2f}",12.5,BLUE,700)
        c.mid(x,232,f"{n:,}",14,INK,700)
        if local:
            c.mid(x,252,("4 blocks","1 block","5 blocks")[i],12.8,GREY)
    if not local:
        c.mid((left+right)/2,252,"Batch 4  ·  one Tile node",13,GREY)
    c.mid((left+right)/2,278,"Width and input-grid size" if local else "Sequence length",13,GREY)


def chart():
    c=Canvas("tile-change",ALT,H)
    public(c)
    for k in (260,519):
        c.line(k,4,k,H-6,LINE,1)
    compare(c,True)
    compare(c,False)
    return FIGURES/(c.finish()+".svg")


def write(dest):
    render(dest,chart,H,"From Tile benchmarks to T5 decoder scoring on an A100",ALT,
           ("1.20","60.42","1.61","11187","1 block","8.19"))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=OUTPUT)
    write(cli.parse_args().out)
