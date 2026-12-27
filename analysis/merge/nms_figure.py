"""Publication figure of same-image local savings and full NMS effects."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median,mean
from math import isclose

from book import FIGURES, ROOT, rows, one
from figures import Canvas, GREY, LINE, TEAL, RUST, BLUE, INK, W, pos
from paper_figure import render

H=318
OUTPUT=ROOT/"work/nms-study.pdf"
ALT=("Torchvision #1704 in two COCO detectors on an A100. Raising the per-level candidate cap "
     "from 1,000 to 4,000 at fixed confidence decreases median relative local savings and "
     "increases absolute and full-model savings. Lines match the same image at both settings.")
PALETTE=(("retina","RetinaNet",TEAL,"#a6d2c7","circle"),("fcos","FCOS",BLUE,"#b3c5e5","diamond"))
DATA=(("A. NMS savings (%)","head","ratio",30,(0,10,20,30)),
      ("B. NMS savings (ms)","head","delta",2.2,(0,.5,1,1.5,2)),
      ("C. Forward savings (%)","full","ratio",3,(0,1,2,3)))


def source(model,phase,metric):
    def change(t):
        return 100*(1-float(t[metric])) if metric=="ratio" else -float(t[metric])/1000
    pairs={}
    values=[]
    for cfg in ("low","limit"):
        sel=dict(model=model,pr=1704,config=cfg,phase=phase,scope="site" if phase=="head" else "all")
        t=one("nms_model_effects",**sel)
        assert int(t["valid"])==36 and t["decision"] not in ("invalid","unstable","inactive")
        g=rows("nms_model_requests",**sel)
        assert len(g)==36 and all(int(i["valid"]) for i in g)
        values.append(change(t))
        runs=[]
        for r in ("1","2"):
            group=[z for z in g if z["run"]==r]
            assert len(group)==12
            for z in group:
                pairs.setdefault((r,int(z["image_id"])),[]).append(change(z))
            runs.append(median(change(z) for z in group))
        assert isclose(mean(runs),values[-1],abs_tol=1e-9)
    assert len(pairs)==24 and all(len(p)==2 for p in pairs.values())
    if metric=="ratio" and phase=="head":
        assert sum(v[0]>v[1] for v in pairs.values())==(22 if model=="retina" else 24)
    else:
        assert all(v[0]<v[1] for v in pairs.values())
    return pairs,values


def panel(c,k):
    title,phase,metric,top,ticks=DATA[k]
    start=259*k
    left,right=start+30,start+249
    y=pos(0,top,218,60)
    c.text(start+5,22,title,17,INK,700)
    c.text(start+5,43,("Relative time saved locally","Absolute time saved locally","Relative time saved in the model")[k],13.4,GREY)
    for t in ticks:
        c.end(left-6,y(t)+4,f"{t:g}",13,GREY)
        highlight=k==2 and t==1
        c.line(left,y(t),right,y(t),RUST if highlight else LINE,1.3 if highlight else .9,"3 3" if highlight else "")
    c.line((left+right)/2,55,(left+right)/2,278,"#dfe6e9",1)
    for j,(model,display,color,faint,shape) in enumerate(PALETTE):
        x0=left+19+110*j
        x1=x0+71
        pairs,values=source(model,phase,metric)
        for pair in pairs.values():
            assert all(0<q<top for q in pair)
            c.line(x0,y(pair[0]),x1,y(pair[1]),faint,.9)
            for x,q in zip((x0,x1),pair):
                c.point(x,y(q),faint,1.85,shape)
        c.line(x0,y(values[0]),x1,y(values[1]),color,2.25)
        for x,q,label in zip((x0,x1),values,("1k","4k")):
            c.point(x,y(q),"#ffffff",6.8,shape)
            c.point(x,y(q),color,4.9 if j==0 else 5.8,shape)
            c.mid(x,237,label,13,GREY)
            c.mid(x,256,f"{q:.3f}" if k==1 else f"{q:.2f}",14,color,700)
        c.mid((x0+x1)/2,276,display,14,INK,700)
    if k<2:
        c.line(start+258,5,start+258,279,LINE,1)


def chart():
    c=Canvas("nms-change",ALT,H)
    for k in range(3):
        panel(c,k)
    c.line(7,286,W-7,286,LINE,1)
    c.line(9,303,31,303,"#98b7c5",1.4)
    c.text(37,307,"Same image at both caps",13.3,GREY)
    c.line(211,303,233,303,INK,2.3)
    c.point(222,303,INK,4.2)
    c.text(240,307,"Mean of two run medians",13.3,GREY)
    c.line(419,303,444,303,RUST,1.4,"3 3")
    c.text(451,307,"1% forward margin",13.3,GREY)
    c.end(W-5,307,"1k, 4k = cap per level",13.3,GREY)
    return FIGURES/(c.finish()+".svg")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=OUTPUT)
    args=cli.parse_args()
    render(args.out,chart,H,"When smaller NMS speedups save more detector time",ALT,
           ("RetinaNet","FCOS","13.64","12.35","1.87","1.99"),200)
