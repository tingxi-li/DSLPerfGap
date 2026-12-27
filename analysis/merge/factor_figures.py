"""Two figures on sensitivity at a fixed launch size and at a fixed number of sites."""
from argparse import ArgumentParser
from math import log2
from pathlib import Path
from book import FIGURES, ROOT, fmt, one, rows, yes
from figures import Canvas, INK, GREY, LINE, BLUE, RUST, TEAL, PALE, pos
from paper_figure import render

H=294
V=306
OP="factor_controls_operators"
DEP="factor_controls_deployments"
OP_ALT=("With 4 channels per group, the Liger GroupNorm merge alternates between a slow and a fast "
        "mode within a fixed tile. Withholding three divisibility facts slows the four-warp version "
        "more than the eight-warp version. In the FlagGems RMSNorm parent the effect of doubling "
        "tile size on the same penalty switches direction between 16,384 and 32,768 columns.")
MOV_ALT=("Liger GroupNorm extraction at equal replacement counts. Switching early to late sites "
         "within signature differs by less than one percentage point. Switching from the narrowest "
         "to the widest sites differs by more than one point at all eight settings. Sixteen images "
         "at 224 pixels is the only case where the widest sites have a higher net time.")


def ci(c,x,y,row,field,color,shape="circle"):
    lo,hi=x(row["lower"]),x(row["upper"])
    assert lo<=hi
    c.line(lo,y,hi,y,color,1.9)
    for v in (lo,hi):
        c.line(v,y-3.4,v,y+3.4,color,1.1)
    c.point(x(row[field]),y,color,4.2,shape)


def sweep(c):
    c.text(3,18,"A.  GroupNorm at a fixed tile",16,INK,700)
    c.text(3,40,"Time (µs)   /   4 warps",14,GREY)
    x=pos(4088,4104,40,258)
    y=pos(0,485,226,78)
    for tick in (0,100,200,300,400):
        c.end(32,y(tick)+4,tick,13,GREY)
        c.line(40,y(tick),258,y(tick),LINE,.85)
    c.point(10,61,TEAL,4.5)
    c.text(21,66,"Default",14,TEAL,700)
    c.point(94,61,RUST,5,"diamond")
    c.text(105,66,"Facts withheld",14,RUST,700)
    c.line(x(4096.5),77,x(4096.5),226,GREY,1,"3 3")
    seq=sorted(rows("divisibility",cpg=4,baseline="fixed",arm="omit",prep="evict"),
               key=lambda t:int(t["length"]))
    assert [int(t["length"]) for t in seq]==list(range(4088,4105))
    for i,r in enumerate(seq):
        h=int(r["length"])
        assert yes(r,"valid") and int(r["block"])==16384
        if h%4==0:
            c.mid(x(h),247,h,13,INK)
        for field,color,offset,shape in (("old_us",TEAL,-2,"circle"),("new_us",RUST,2,"diamond")):
            if i:
                c.line(x(h-1)+offset,y(seq[i-1][field]),x(h)+offset,y(r[field]),color,1.35)
            c.point(x(h)+offset,y(r[field]),color,3.35,shape)
    c.mid(139,278,"Length H   ·   4 channels per group",13,GREY)


def warps(c):
    c.text(291,18,"B.  Vary warp count",16,INK,700)
    c.text(291,40,"Withheld / default time",14,GREY)
    x=pos(.65,6.42,323,488)
    c.point(303,61,RUST,5,"diamond")
    c.text(315,66,"4 warps",14,RUST,700)
    c.point(393,61,BLUE,4.5)
    c.text(405,66,"8 warps",14,BLUE,700)
    c.xaxis(x,(1,2,3,4,5,6),79,226,1,size=13)
    for i,k in enumerate((2,4,8,16)):
        y=98+36*i
        c.end(312,y+5,k,14,INK,700)
        for key,color,shape,off in (("first",RUST,"diamond",-7),("second",BLUE,"circle",7)):
            t=one(OP,study="divisibility",prep="evict",cpg_or_rows=k,effect=key,offset=0)
            ci(c,x,y+off,t,"ratio",color,shape)
            c.rect(x(3.5)-19,y+off-6,38,13,"white")
            c.mid(x(3.5),y+off+4,fmt(t["ratio"])+"×",12,color,700)
    c.mid(390,278,"Channels per group   ·   C × H = 16,384",13,GREY)


def rms(c):
    c.text(522,18,"C.  RMSNorm interaction",16,INK,700)
    c.text(522,40,"Penalty at 2N / penalty at N",14,GREY)
    x=pos(.32,14,575,763,log2)
    c.point(534,61,BLUE,4.5)
    c.text(545,66,"16 rows",14,BLUE,700)
    c.point(627,61,RUST,5,"diamond")
    c.text(638,66,"128 rows",14,RUST,700)
    c.xaxis(x,(.5,1,2,4,8),79,226,1,size=13)
    for i,width in enumerate((4096,8192,16384,32768)):
        y=98+36*i
        c.end(570,y+5,f"{width:,}",13,INK,700)
        for m,color,shape,off in ((16,BLUE,"circle",-7),(128,RUST,"diamond",7)):
            r=one(OP,study="tile",width=width,offset=0,prep="evict",cpg_or_rows=m,effect="interaction")
            ci(c,x,y+off,r,"ratio",color,shape)
            if width>=16384:
                c.rect(x(2.9)-22,y+off-6,44,13,"white")
                c.mid(x(2.9),y+off+4,fmt(r["ratio"])+"×",12,color,700)
    c.mid(645,278,"Columns N   ·   ratio on log scale",13,GREY)


def mechanisms():
    c=Canvas("divisibility-effect",OP_ALT,H)
    for x in (280,511):
        c.line(x,4,x,H-7,LINE,1)
    sweep(c)
    warps(c)
    rms(c)
    return FIGURES/(c.finish()+".svg")


def placement():
    c=Canvas("gn-placement",MOV_ALT,V)
    v=rows("rollout_decisions")
    assert len(v)==8
    c.text(5,18,"Deployment",16,INK,700)
    c.text(5,41,"Model  ·  size",13,GREY)
    c.end(138,41,"Batch",13,GREY)
    c.end(171,41,"Sites",13,GREY)
    schemes=[("position","A.  Same mix","Late minus early",197,356,-1,1,(-1,-.5,0,.5,1)),
             ("width","B.  Group width","Widest minus narrowest",390,562,-15,15,(-15,-10,-5,0,5,10,15)),
             ("screen","C.  Isolated time","Least minus most favorable",597,766,-1,40,(0,10,20,30,40))]
    for j,(effect,label,desc,left,right,a,b,ticks) in enumerate(schemes):
        x=pos(a,b,left,right)
        c.text(left,18,label,16,INK,700)
        c.text(left,41,desc,13,GREY)
        c.rect(x(-1),51,x(1)-x(-1),200,PALE)
        c.xaxis(x,ticks,51,251,0,size=13)
        for i,row in enumerate(v):
            model,sz,batch=row["model"],row["size"],row["batch"]
            y=64+i*25
            if j==0:
                name={"resnet":"ResNet","bit":"BiT","unet":"U-Net"}[model]
                c.text(5,y+4,name+" "+sz,14,INK,700)
                c.end(135,y+4,batch,14,INK)
                c.end(166,y+4,row["fixed_k"],14,INK)
                if i in (4,6):
                    c.line(3,y-12,773,y-12,LINE,.85)
            t=one(DEP,effect=effect,model=model,size=sz,batch=batch)
            assert t["k"]==row["fixed_k"] and a<=float(t["lower"])<=float(t["upper"])<=b
            color,shape={"higher":(RUST,"diamond"),"lower":(TEAL,"circle"),"inside":(BLUE,"square")}[t["status"]]
            ci(c,x,y,t,"old_pp",color,shape)
            lab=fmt(t["old_pp"],2 if j==0 else 1,signed=True)
            right_of=x(t["old_pp"])<x((a+b)/2) and not (j==1 and -4<float(t["old_pp"])<0)
            anchor=x(t["upper"])+8 if right_of else x(t["lower"])-8
            c.rect(anchor-1 if right_of else anchor-34,y-6,35,14,PALE if j==0 else "white")
            (c.text if right_of else c.end)(anchor,y+4,lab,12,color,700)
    c.mid(388,296,"Difference in full forward time (percentage points of the all-parent baseline)    ·    Bands show ±1 point",14,GREY)
    return FIGURES/(c.finish()+".svg")


def write(directory):
    render(directory/"groupnorm-controls.pdf",mechanisms,H,
           "Divisibility, warp count and tile size on A100",OP_ALT,
           ("GroupNorm","Facts withheld","Penalty","10.59","5.82","4104"))
    render(directory/"groupnorm-sites.pdf",placement,V,"The same number of replacements on A100",
           MOV_ALT,("Same mix","Widest minus narrowest","Isolated time","U-Net","ResNet","BiT"))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/"work")
    write(p.parse_args().out)
