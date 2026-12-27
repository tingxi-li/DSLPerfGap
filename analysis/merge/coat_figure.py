"""Paper figure for CoaT layout, A100 model latency and speedup-based selection."""
from argparse import ArgumentParser
from pathlib import Path
from book import FIGURES,ROOT,fmt,one,rows
from figures import Canvas,INK,BLUE,GREY,LINE,TEAL,RUST,PALE,RBG,GBG,pos

HEIGHT=566
FIG="coat-layout"
TITLE="The packing with the larger speedup can have the higher final latency"
ALT=("Paddle #38602 on CoaT-Lite. In the Tiny model at batch one, all heads together "
     "lose time and split heads gain time. At batch eight the larger relative gain "
     "comes from packing all heads together, yet the split model finishes sooner. "
     "The matrix covers all five checkpoints, batch sizes and precisions.")
NAMES={"lite_tiny":"Tiny","lite_mini":"Mini","lite_small":"Small","lite_medium":"Medium",
       "lite_medium_384":"Medium 384"}
DETAIL=("together","split")


def signed(x):
    return f"{100*(float(x)-1):+.2f}".replace("-","−")


def chart():
    c=Canvas(FIG,ALT,HEIGHT)
    c.text(4,19,"A    CoaT-Lite Tiny  ·  FP16  ·  A100",18,INK,700)
    c.point(480,14,BLUE,5,"square")
    c.text(493,19,"Parent",15,BLUE,700)
    c.point(577,14,INK,5)
    c.text(590,19,"Merged",15,INK,700)
    c.end(771,19,"Paddle #38602",15,GREY)
    c.text(4,50,"Batch",14,GREY,700)
    c.text(61,50,"Packing",14,GREY,700)
    c.mid(273,50,"Full forward (ms)",14,GREY,700)
    c.end(466,50,"Parent",14,BLUE,700)
    c.end(531,50,"Merged",14,INK,700)
    c.end(617,50,"Change",14,GREY,700)
    c.end(771,50,"Paired limits (%)",14,GREY,700)
    c.line(4,59,771,59,INK,1)
    x=pos(0,7000,148,396)
    for t in range(0,7000,2000):
        c.line(x(t),63,x(t),200,LINE,.8)
        c.mid(x(t),216,t//1000,14,GREY)
    for j,(b,layout) in enumerate([(k,l) for k in (1,8) for l in DETAIL]):
        t=one("coat_transfer",model="lite_tiny",batch=b,dtype="f16",layout=layout)
        parent,merged=map(float,(t["new_old_us"],t["new_new_us"]))
        y=79+j*34
        if not j%2:
            c.mid(22,y+5,b,15,INK,700)
        if j==2:
            c.line(4,y-17,771,y-17,LINE,1)
        c.text(61,y+5,layout.title(),15,INK)
        color=RUST if t["new_label"]=="loss" else TEAL
        dy=5.7 if abs(x(parent)-x(merged))<10 else 0
        c.line(x(parent),y-dy,x(merged),y+dy,color,2.5)
        c.point(x(parent),y-dy,BLUE,4.5,"square")
        c.point(x(merged),y+dy,INK,4.8)
        c.end(466,y+5,fmt(parent/1000,3),15,BLUE,700)
        c.end(531,y+5,fmt(merged/1000,3),15,INK,700)
        c.end(617,y+5,signed(t["new_ratio"])+"%",15,color,700)
        c.end(771,y+5,"["+signed(t["new_lo"])+", "+signed(t["new_hi"])+"]",14,GREY)
    c.line(4,229,771,229,INK,1)
    c.text(4,254,"B    Does the larger speedup identify the faster merged model?",18,INK,700)
    cells=rows("coat_layout_settings")
    assert len(cells)==20
    centers=(246,389,552,695)
    for j,batch in enumerate((1,8)):
        group=[t for t in cells if int(t["batch"])==batch]
        choice,={t["pick_speedup"] for t in group}
        mid=(centers[j*2]+centers[j*2+1])/2
        text=f"Batch {batch}   ·   selected {choice}"
        c.mid(mid,283,text,15,BLUE,700)
        c.line(mid-139,291,mid+139,291,BLUE,1)
    c.text(4,312,"CoaT-Lite",15,INK,700)
    for i,cx in enumerate(centers):
        c.mid(cx,312,"FP16" if i%2==0 else "FP32",14,GREY,700)
    for j,(key,name) in enumerate(NAMES.items()):
        y=334+j*30
        c.text(4,y+5,name,15,INK)
        for i,cx in enumerate(centers):
            t=one("coat_layout_settings",model=key,batch=1 if i<2 else 8,dtype="f32" if i%2 else "f16")
            result=t["use_speedup"]
            ok=result in ("slower","faster")
            if ok:
                assert t["merge_better"]=="split"
            fill,pen={"faster":(GBG,TEAL),"slower":(RBG,RUST),"unstable":(PALE,GREY)}[result]
            c.rect(cx-69,y-13,138,26,fill)
            label=signed(t["merge_ratio"])+"%" if ok else "Unstable"
            if t["native"]=="0":
                label+=" *"
            c.mid(cx,y+5,label,15,pen,700)
    for cx,text,fill,pen in ((4,"Picked faster",GBG,TEAL),(180,"Picked slower",RBG,RUST),
                              (359,"Unstable control",PALE,GREY)):
        c.rect(cx,480,17,16,fill)
        c.text(cx+24,494,text,14,pen,700)
    c.end(771,494,"* Native top-1 mismatch",14,GREY)
    c.text(4,520,"Cells show the merged model’s latency change for split versus together. Negative values favor split.",14,INK)
    c.text(4,540,"Color evaluates the packing chosen by relative speedup on the first run. Two later runs test that choice.",14,GREY)
    c.text(4,559,"This exploratory comparison uses the same 20 settings for one PR. Model decisions use a ±1% margin.",14,GREY)
    return FIGURES/(c.finish()+".svg")


def write(where):
    from paper_figure import render
    render(where/"coat-layout.pdf",chart,HEIGHT,TITLE,ALT,["Paddle","CoaT-Lite","Tiny","FP16","Merged"],min_paths=40)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--out",type=Path,default=ROOT/"work")
    write(parser.parse_args().out)
