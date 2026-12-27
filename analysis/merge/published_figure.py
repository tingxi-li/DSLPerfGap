"""Eight published panels with a loss among the original sixteen supplemental tests."""
from argparse import ArgumentParser
from pathlib import Path
from book import FIGURES, ROOT, fmt, rows
from figures import Canvas, INK, GREY, LINE, BLUE, RUST, TEAL, PALE

HEIGHT=419
FIG="published-models"
NAME={"11053":"ORT Tile","46170":"ATen GroupNorm","122970":"ATen Softmax","38602":"Softmax",
      "40941":"TopK","45312":"TopK","72225":"Gather","78409":"TopK"}
TITLE="Speedups on the published inputs and full-model outcomes of eight changes"
ALT=("Each row is one selected PR with at least one confirmed slowdown among 16 extra inputs. "
     "The two speedup columns compare the same public examples. The bar at right shows "
     "the measured model configurations, including inconclusive and excluded results.")
COLORS=(RUST,TEAL,"#b0c3ce","#dae4eb","#f6ecda")


def data():
    chosen=rows("published_models",selected=1)
    assert set(x["pr"] for x in chosen)==set(NAME)
    return sorted(chosen,key=lambda t:(t["sample"]=="framework",int(t["pr"])))


def chart():
    c=Canvas(FIG,ALT,HEIGHT)
    c.text(4,18,"Optimization",16,INK,700)
    c.mid(285,18,"Speedup (×)",16,INK,700)
    c.mid(422,18,"Kernel losses",16,INK,700)
    c.mid(634,18,"Model settings  ·  ±1% margin",16,INK,700)
    c.text(4,41,"PR and operator",14,GREY)
    c.end(277,41,"Reported",14,GREY)
    c.end(337,41,"A100",14,GREY)
    c.mid(420,41,"out of 16",14,GREY)
    c.text(499,41,"All settings",14,GREY)
    c.end(677,41,"Slow",14,RUST,700)
    c.end(722,41,"Fast",14,TEAL,700)
    c.end(771,41,"Total",14,INK,700)
    c.line(4,52,771,52,INK,1)
    c.text(4,70,"ONNX Runtime and PyTorch",14,BLUE,700)
    c.text(4,186,"Paddle",14,BLUE,700)
    for j,t in enumerate(data()):
        y=90+30*j+(26 if j>=3 else 0)
        if j not in (0,3):
            c.line(4,y-15,771,y-15,LINE,.65)
        p=t["pr"]
        c.text(4,y+5,"#"+p,14,INK,700)
        c.text(73,y+5,NAME[p],14,INK)
        c.end(277,y+5,fmt(t["reported"]),15,INK)
        c.end(337,y+5,fmt(t["speed"]),15,INK,700)
        count=int(t["loss_inputs"])
        for i in range(16):
            c.rect(359+5.8*i,y-6,4.5,12,RUST if i<count else PALE)
        c.end(478,y+5,count,15,RUST,700)
        weights=[int(t[k]) for k in ("loss","gain","bounded","unresolved")]
        weights.append(int(t["invalid"])+int(t["unstable"]))
        assert sum(weights)==int(t["settings"])
        x=499
        for n,color in zip(weights,COLORS,strict=True):
            w=133*n/sum(weights)
            if w:
                c.rect(x,y-7,w,14,color)
            x+=w
        c.end(677,y+5,t["loss"],15,RUST,700)
        c.end(722,y+5,t["gain"],15,TEAL,700)
        c.end(771,y+5,t["settings"],15,INK,700)
    c.line(4,344,771,344,INK,1)
    for x,name,color in zip((4,138,264,393,548),
        ("Slower","Faster","Within ±1%","Unresolved","Invalid or unstable"),COLORS,strict=True):
        c.rect(x,357,16,13,color)
        c.text(x+24,369,name,14,INK)
    c.text(4,393,"A kernel loss requires over 20% more time. The model settings differ by change and include all outcomes.",14,GREY)
    c.text(4,412,"Reported speedups use the authors’ hardware. All local measurements use one A100.",14,GREY)
    return FIGURES/(c.finish()+".svg")


def write(directory):
    from paper_figure import render
    render(directory/"published-models.pdf",chart,HEIGHT,TITLE,ALT,["Paddle","Speedup","Reported","A100","Unresolved"])


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--out",type=Path,default=ROOT/"work")
    write(cli.parse_args().out)
