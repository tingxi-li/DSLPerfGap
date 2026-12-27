"""Seventeen changes, all consumers and an exact equal-count sensitivity."""
from argparse import ArgumentParser
from pathlib import Path

from book import FIGURES, ROOT, rows
from figures import Canvas, INK, GREY, BLUE, TEAL, RUST, LINE, PALE, pos

HEIGHT=573
FIG="consumer-coverage"
TITLE="How often would one or four model settings expose a slowdown?"
ALT=("Each row is one admitted change. The counts on the left cover local operator losses. "
     "Bars show all measured consumer settings, including unresolved or rejected comparisons. "
     "The right column is the probability that an equal-count sample contains a confirmed model slowdown.")
TINT="#f3f7f9"
PALETTE=(RUST,TEAL,"#a5bbca","#d8e4ec","#efdbb7")
PROJECT={"ggml-org":"llama.cpp","microsoft":"ORT","PaddlePaddle":"Paddle","pytorch":"PyTorch"}
OP={"125362":"Depthwise","51131":"PReLU","32396":"LogSoftmax","10441":"Argmax"}


def ordered():
    rows17=rows("consumer_changes")
    assert len(rows17)==17 and sum(int(t["settings"]) for t in rows17)==624
    return sorted(rows17,key=lambda x:(int(x["held_loss"])==0,x["sample"]=="framework",int(x["pr"])))


def chart():
    c=Canvas(FIG,TITLE,HEIGHT)
    c.text(4,17,"Change",15,INK,700)
    c.mid(294,17,"Local losses",15,INK,700)
    c.mid(476,17,"Model settings",15,INK,700)
    c.mid(680,17,"Chance of ≥1 model loss",15,INK,700)
    c.text(4,39,"Repository and PR",13,GREY)
    c.text(151,39,"Operator",13,GREY)
    c.end(281,39,"Held",13,GREY)
    c.end(352,39,"Edits",13,GREY)
    c.text(374,39,"All outcomes",13,GREY)
    c.end(570,39,"Slower / all",13,GREY)
    c.line(4,49,771,49,INK)
    x=pos(0,1,606,758)
    for n in (0,.5,1):
        c.mid(x(n),39,f"{n:.0%}",13,GREY)
    draw={(q["pr"],q["k"]):float(q["any_loss"]) for q in rows("consumer_draws")}
    c.text(4,69,"At least one confirmed local loss among 16 held inputs",14,BLUE,700)
    c.text(4,278,"No confirmed local loss among 16 held inputs",14,BLUE,700)
    for j,t in enumerate(ordered()):
        p=t["pr"]
        y=89+23*j+(25 if j>=8 else 0)
        assert (j<8)==(int(t["held_loss"])>0)
        if j%2==1:
            c.rect(3,y-11,770,22,TINT)
        slug=PROJECT[t["url"].split("/")[3]]
        c.text(4,y+4,slug+" #"+p,13,INK,700)
        c.text(151,y+4,OP.get(p,t["op"]),13,INK)
        c.end(281,y+4,t["held_loss"],13,RUST if int(t["held_loss"]) else GREY,700)
        c.end(352,y+4,t["edited_loss"]+"/"+t["edited_inputs"],13,GREY)
        parts=[int(t[k]) for k in ("loss","gain","bounded","unresolved")]
        parts.append(int(t["invalid"])+int(t["unstable"]))
        assert sum(parts)==int(t["settings"])
        xx=374
        for color,n in zip(PALETTE,parts,strict=True):
            width=119*n/sum(parts)
            if n:
                c.rect(xx,y-6,width,12,color)
            xx+=width
        c.end(570,y+4,t["loss"]+" / "+t["settings"],13,INK,700)
        c.line(x(0),y,x(1),y,LINE,.85)
        a,b=draw[p,"1"],draw[p,"4"]
        assert 0<=a<=b<=1
        c.line(x(a),y,x(b),y,BLUE,2.2)
        c.point(x(b),y,BLUE,5.6,"diamond")
        c.point(x(a),y,INK,3)
    c.line(4,498,771,498,INK)
    for x0,label,color in zip((4,93,183,300,423),("Slower","Faster","Within ±1%","Unresolved","Rejected"),PALETTE,strict=True):
        c.rect(x0,510,14,12,color)
        c.text(x0+21,521,label,13,INK)
    c.point(584,516,INK,3.5)
    c.text(594,521,"One",13,INK)
    c.point(674,516,BLUE,5.6,"diamond")
    c.text(685,521,"Four",13,INK)
    c.text(4,545,"Edits are distinct inputs outside prior grids. Rejected includes numerical failures and unstable controls.",13,GREY)
    c.text(4,564,"Sampling is uniform without replacement within each PR. The counts describe the tested settings on A100.",13,GREY)
    return FIGURES/(c.finish()+".svg")


def write(directory):
    from paper_figure import render
    render(directory/"consumer-coverage.pdf",chart,HEIGHT,TITLE,ALT,["Operator","Edits","Model settings","Rejected","Four"])


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--out",type=Path,default=ROOT/"work")
    write(cli.parse_args().out)
