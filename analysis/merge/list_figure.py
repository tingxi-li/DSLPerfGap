"""Quantitative contrasts on exactly matched row layouts, drawn without aggregation."""
from argparse import ArgumentParser
from math import ceil,floor,log2
from pathlib import Path

from book import FIGURES, ROOT, rows
from figures import Canvas, INK, BLUE, RUST, GREY, TEAL, LINE, PALE, pos

FIG="segment-layout"
HEIGHT=521
TITLE="Same row lengths, different positions of the empty rows"
ALT=("New-to-parent timing ratios on A100 for an opt-in bounds check and a segmented sum. "
     "The two sparse arrangements have identical histograms, offsets are checked across operators, "
     "and each new implementation is compared with its immediate parent.")
LENGTHS=(1,2,4,8,16,20,32,48,64,72,73)
KEYS=(("constant",INK,"circle"),("q32g1",RUST,"square"),("q32g32",TEAL,"diamond"))


def cells():
    a={(t["index"]):t for t in rows("bags_cells",phase="write",shape="main")}
    b={t["index"]:t for t in rows("segments_cells",phase="write",family="lengths",dtype="i64")}
    links=[t for t in rows("sparse_transfer_inputs",phase="write",shape="main") if t["policy"] in {k[0] for k in KEYS}]
    assert len(links)==33
    out={}
    for t in links:
        p,q=a[t["bounds"]],b[t["reduction"]]
        assert t["bounds_ratio"]==p["ratio"] and t["sum_ratio"]==q["ratio"]
        assert p["bags"]==q["segments"]=="131072" and t["bits"]=="64"
        for h in (p,q):
            assert 0<float(h["lo"])<=float(h["ratio"])<=float(h["hi"])
        out[int(t["length"]),t["policy"]]=p,q
    return out


def label(z):
    v=2**z
    return f"{v:.3g}" if z>=-2 else f"1/{2**-z}"


def chart():
    stats=cells()
    c=Canvas(FIG,TITLE,HEIGHT)
    for j,(k,color,shape) in enumerate(KEYS):
        x=6+259*j
        c.point(x+6,13,color,4.5,shape)
        c.text(x+19,18,("Constant","Dispersed","Grouped")[j],16,INK,700)
        c.text(x,40,("Every row has L values","One long row every 32","32 long rows, then 992 empty")[j],13,GREY)
        # One column per group of 32. Each colored tick denotes a nonempty row.
        c.rect(x,48,224,64,PALE)
        for m in range(32):
            for n in range(32):
                if j==0 or (j==1 and n==0) or (j==2 and m==0):
                    c.rect(x+7*m,48+2*n,6,1.6,color)
        c.text(x,128,("32 nonempty rows per group","1 nonempty row per group","32 in group 1, zero elsewhere")[j],13,GREY)
    c.line(4,142,772,142,INK)
    low=min(float(x["lo"]) for t in stats.values() for x in t)
    high=max(float(x["hi"]) for t in stats.values() for x in t)
    lo,hi=min(-1,floor(log2(low))),max(1,ceil(log2(high)))
    step=max(1,ceil((hi-lo)/9))
    ticks=sorted(set(range(0,lo-1,-step))|set(range(0,hi+1,step)))
    top,bot=207,393
    y=pos(2**(lo-.22),2**(hi+.22),bot,top,log2)
    for j,title in enumerate(("A    V2 bounds check   ·   #6835","B    Segment sum   ·   #6998")):
        off=j*390
        c.text(off+4,166,title,16,INK,700)
        c.text(off+4,188,"New time / parent time   ·   log scale",14,GREY)
        left,right=off+44,off+380
        for z in ticks:
            row=y(2**z)
            c.end(left-6,row+4,label(z),12,INK if z==0 else GREY,700 if z==0 else 400)
            c.line(left,row,right,row,BLUE if z==0 else LINE,1.5 if z==0 else .8)
        for h,n in enumerate(LENGTHS):
            center=left+(right-left)*(h+.5)/len(LENGTHS)
            c.mid(center,417,n,13,INK)
            for delta,(k,color,shape) in zip((-7,0,7),KEYS,strict=True):
                x=center+delta
                t=stats[n,k][j]
                c.line(x,y(t["lo"]),x,y(t["hi"]),color,1.4)
                c.point(x,y(t["ratio"]),color if t["stable"]=="1" else GREY,3.3,
                        shape if t["stable"]=="1" else "cross")
        c.mid((left+right)/2,438,"Mean values per row (L)",14,GREY)
    c.line(4,451,772,451,INK)
    c.text(4,472,"Each input has 131,072 rows. Sparse inputs keep one row in 32, each with 32L values. Index width is 64 bits.",13,GREY)
    c.text(4,492,"The two operators use identical offset arrays. The check is opt-in. A point above 1 indicates a longer time.",13,GREY)
    c.text(4,512,"Whiskers span both controls and both confirmations after a 256 MiB write. Crosses mark unstable controls.",13,GREY)
    return FIGURES/(c.finish()+".svg")


def write(directory):
    from paper_figure import render
    render(directory/"segment-layout.pdf",chart,HEIGHT,TITLE,ALT,["Constant","Dispersed","Grouped","#6835","#6998"])


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--out",type=Path,default=ROOT/"work")
    write(cli.parse_args().out)
