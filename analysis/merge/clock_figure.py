"""Common-clock arbitrary shapes of the NF4 deployment study."""
from argparse import ArgumentParser
from math import ceil
from pathlib import Path

from book import FIGURES,ROOT,one,pct,rows
from figures import Canvas,INK,TEAL,RUST,GREY,BLUE,LINE,PALE,GBG,RBG,pos

HEIGHT=539
FIG="nf4-execution"
TITLE="Same clock and same model weights, two execution modes"
ALT=("New versus parent synchronized wall time for all sixteen NF4 settings of bitsandbytes #1949. "
     "The paired settings use the same documents, cache positions and projections. "
     "Circles denote eager calls. Diamonds denote CUDA Graph replay.")
MODELS={"tiny":"TinyLlama 1.1B","qwen":"Qwen2.5 0.5B","q3":"Qwen3 0.6B","smol17":"SmolLM2 1.7B"}
BATCHES={1:"Decode 1",4:"Decode 4",16:"Decode 16",128:"Prompt 128"}
COLORS={"loss":RUST,"gain":TEAL,"open":GREY,"within":GREY,"invalid":GREY}


def records():
    for h,desc in BATCHES.items():
        for k,model in MODELS.items():
            pair=[one("clock_effects",pr=1949,model=k,shape=h,metric=m+"_wall") for m in ("eager","graph")]
            yield desc,model,pair


def chart():
    data=list(records())
    assert len(data)==16
    c=Canvas(FIG,ALT,HEIGHT)
    results={(BATCHES[int(t["shape"])],MODELS[t["model"]]):t for t in rows("clock_matched",pr=1949)}
    assert set(results)=={(d,m) for d,m,_ in data}
    maxgap=max(abs(float(t[k])-1) for _,_,pair in data for t in pair for k in ("lo","hi","vs_old"))
    span=max(.4,ceil(10*maxgap)/10)
    x=pos(1-span,1+span,247,611)
    c.text(4,19,"bitsandbytes  #1949   /   NF4",17,INK,700)
    c.mid(428,19,"Change in forward latency",16,INK,700)
    c.end(690,19,"Eager",16,INK,700)
    c.end(770,19,"Graph",16,INK,700)
    c.text(4,44,"Input",14,GREY)
    c.text(103,44,"Model",14,GREY)
    c.point(665,38,INK,4.5)
    c.point(745,38,INK,5,"diamond")
    c.rect(x(.99),54,x(1.01)-x(.99),384,PALE)
    for tick in (-span,-span/2,0,span/2,span):
        q=x(1+tick)
        c.line(q,54,q,438,INK if tick==0 else LINE,1.1 if tick==0 else .7)
        c.mid(q,44,"0" if tick==0 else pct(1+tick,0),14,INK if tick==0 else GREY)
    for i,(desc,model,pair) in enumerate(data):
        y=66+24*i
        if i%4==0:
            c.line(4,y-12,772,y-12,LINE if i else INK,.9)
            c.text(4,y+5,desc,14,BLUE,700)
        cell=results[desc,model]
        if cell["same"]!=cell["predictions"]:
            c.mid(94,y+6,"*",16,GREY,700)
        c.text(103,y+5,model,14,INK)
        for j,t in enumerate(pair):
            cy=y-4.5+j*9
            color=COLORS[t["status"]]
            if t["status"]=="invalid":
                c.end(690+80*j,y+5,"n/a",14,GREY)
                continue
            xx=x(t["vs_old"])
            c.line(x(t["lo"]),cy,x(t["hi"]),cy,color,1.8)
            c.point(xx,cy,color,3.4+j*.5,"diamond" if j else "circle")
            c.end(690+80*j,y+5,pct(t["vs_old"],1),14,color,700 if color!=GREY else 400)
    c.line(4,438,772,438,INK,.9)
    c.text(4,460,"Faster",14,TEAL,700)
    c.text(75,460,"Slower",14,RUST,700)
    c.text(150,460,"Within or unresolved",14,GREY)
    c.text(311,460,"n/a   Ineligible or unstable",14,GREY)
    c.end(771,460,"Decision margin   ±1%",14,BLUE,700)
    c.text(4,485,"Synchronized wall clock, 36 matched documents. Bars span simultaneous bounds and process checks.",14,GREY)
    c.text(4,506,"Decode uses batches of 1, 4 or 16 after 128 cached tokens. Prompt uses 128 tokens at batch 1.",14,GREY)
    n=sum(int(t["predictions"]) for t in results.values())
    mismatch=n-sum(int(t["same"]) for t in results.values())
    c.text(4,528,f"* Top prediction differed on at least one item. The two versions disagreed on {mismatch} of {n:,} predictions.",14,GREY)
    return FIGURES/(c.finish()+".svg")


def write(directory):
    from paper_figure import render
    # One interval and one point for every eligible mode in each row, plus axis and key.
    k=sum(x["status"]!="invalid" for _,_,pair in records() for x in pair)
    render(directory/(FIG+".pdf"),chart,HEIGHT,TITLE,ALT,["Eager","Graph","Decode","Prompt","Slower",
           "Top prediction"],min_paths=2*k+9)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--out",type=Path,default=ROOT/"work")
    write(cli.parse_args().out)
