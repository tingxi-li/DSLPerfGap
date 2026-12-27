"""Plots positioned with the original unrounded confirmation estimates."""
from argparse import ArgumentParser
from functools import lru_cache
from math import log2
import csv
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
EXPERIMENT=ROOT/"experiments"/"transfer"
TABLES=EXPERIMENT/"results"/"tables"
PLOTS=HERE/"figures"
sys.path.insert(0,str(HERE.parent/"merge"))
import figures
from figures import Canvas, INK, TEAL, GREY, BLUE, RUST, RBG, GBG, LINE, W, pos

NAMES={"ferrum":"FERRUM","luminal":"Luminal","locus":"Locus","scx":"scx","ggml":"llama.cpp",
       "goai":"GoAI","flash":"FlashInfer","sgl":"SGLang","ort":"ORT","tona":"Tona","foundry":"Foundry"}
SHORT={"ferrum":"Softmax","luminal":"Sum","locus":"Q8_0 matvec","scx":"CSR norm","ggml":"Pooling",
       "goai":"Top-1 gate","flash":"SiLU × input","sgl":"mHC","ort":"ArgMax","tona":"State update","foundry":"Rank stage"}
L=("ferrum","luminal","locus","scx","ggml")
G=("sgl","ort","tona","foundry")
KEYS=L+G


@lru_cache(None)
def table(name):
    with (TABLES/(name+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def main_panel():
    return {row["case"]:row for row in table("primary")}


def paired_rows(plot,limit):
    plot.rect(0,35,W,23,GBG)
    plot.rect(0,247,W,23,GBG)
    plot.text(8,51,"Shorter rows     /     32 to 1 unit per row",14,TEAL,700)
    plot.text(8,263,"Fewer tasks     /     512 to 16 tasks with eight chunks each",14,TEAL,700)
    ys=[79+i*37 for i in range(5)]+[290+i*37 for i in range(4)]
    for k,y in zip(KEYS,ys):
        plot.text(8,y+4,NAMES[k],16,INK,700)
        plot.text(102,y+4,SHORT[k],14,GREY)
        plot.line(0,y+17,limit,y+17,"#e4ebee",.8)
    return list(zip(KEYS,ys))


def band(c,x,y,v,key,col,shape="circle",size=4):
    left=x(v[key+"_lo"])
    right=x(v[key+"_hi"])
    c.line(left,y,right,y,col,2.1)
    for xx in [left,right]:
        c.line(xx,y-3,xx,y+3,col,1.1)
    c.point(x(v[key]),y,col,size,shape)


def finish(c):
    PLOTS.mkdir(exist_ok=True,parents=True)
    (PLOTS/(c.key+".svg")).write_text("\n".join(c.parts)+"\n</svg>\n")
    return c.key,c.h


def native():
    c=Canvas("transfer-native","Native changes on two prespecified workloads",472)
    values=main_panel()
    c.text(8,21,"Upstream change",15,INK,700)
    c.mid(399,21,"New / parent time    ·    log scale",16,INK,700)
    c.end(647,21,"A",15,BLUE,900)
    c.end(705,21,"B",15,RUST,900)
    c.end(768,21,"I",15,INK,900)
    row=paired_rows(c,W)
    x=pos(.012,8,221,592,log2)
    for v in [1/64,1/16,1/4,1,4,8]:
        for top,bot in [(58,242),(270,418)]:
            c.line(x(v),top,x(v),bot,GREY if v==1 else LINE,1.6 if v==1 else .7)
        c.mid(x(v),438,f"{v:g}" if v>=1 else f"1/{int(1/v)}",14,INK if v==1 else GREY,700)
    for k,y in row:
        r=values[k]
        c.line(x(r["native_A"]),y-4,x(r["native_B"]),y+4,"#9cabb3",1.3)
        for key,dy,col,shape,tx in [("native_A",-4,BLUE,"circle",647),("native_B",4,RUST,"diamond",705)]:
            band(c,x,y+dy,r,key,col,shape,4.6)
            c.end(tx,y+4,f"{float(r[key]):.3f}",15,col,700)
        c.end(768,y+4,f"{float(r['native_I']):.2f}",15,INK,700)
    c.point(10,460,BLUE,4)
    c.text(22,465,"A  Longer rows or more tasks",14,BLUE,700)
    c.point(277,460,RUST,5,"diamond")
    c.text(289,465,"B  Shorter rows or fewer tasks",14,RUST,700)
    c.end(768,465,"I = ratio at B / ratio at A",14,GREY)
    return finish(c)


def controlled():
    c=Canvas("transfer-controls","Intervention at B and response relative to A",473)
    values=main_panel()
    c.text(8,21,"Controlled schedules",15,INK,700)
    c.mid(323,21,"Time ratio at B",16,INK,700)
    c.mid(601,21,"Interaction Q",16,INK,700)
    rows=paired_rows(c,W)
    for j,(title,start,end,last) in enumerate([("recover_B",226,430,493),("Q",512,715,769)]):
        x=pos(.15,1.3,start,end,log2)
        for v in [.2,.4,.6,1.0]:
            for top,bot in [(58,242),(270,418)]:
                c.line(x(v),top,x(v),bot,GREY if v==1 else LINE,.8)
            c.mid(x(v),439,f"{v:.1f}",14,GREY,700)
        for top,bot in [(58,242),(270,418)]:
            c.line(x(1/1.1),top,x(1/1.1),bot,RUST,1.3,"3 3")
        for k,y in rows:
            v=values[k]
            ok=v["B_improves" if j==0 else "interaction"]=="support"
            color=TEAL if ok else RUST
            band(c,x,y,v,title,color,"circle" if ok else "diamond",5)
            c.end(last,y+5,f"{float(v[title]):.3f}",15,color,700)
    c.line(9,460,33,460,RUST,1.5,"4 3")
    c.text(41,465,"Required upper bound below 1 / 1.10",14,GREY,700)
    c.end(768,465,"Smaller ratios favor the intervention    ·    log scale",14,GREY)
    return finish(c)


def lanes():
    c=Canvas("transfer-lanes","Lane assignment for a one-unit row",284)
    c.text(8,20,"A single warp at B",16,INK,700)
    c.mid(420,20,"32 lanes",15,GREY,700)
    c.end(767,20,"Active lanes",15,GREY,700)
    for j,(name,s,w) in enumerate([("W32",32,32),("P4",32,4),("W4",4,4),("P1",32,1),("W1",1,1)]):
        y=35+j*42
        c.text(8,y+19,name,16,INK,900)
        c.text(65,y+19,f"{32//s} row"+("s" if s<32 else ""),14,GREY)
        for i in range(32):
            d=i%s
            col=TEAL if d==0 else "#b5cdd8" if d<w else "#f1f3f4"
            c.rect(143+i*16.8,y,15 if d<s-1 else 13,28,col)
            if d==0 and s>1:
                c.line(143+i*16.8,y+30,143+i*16.8+s*16.8-4,y+30,INK,.9)
        c.end(765,y+20,f"{32//s} / 32",16,INK,700)
    for lab,x,col in [("Enters the unit loop",8,TEAL),("Assigned but no unit",247,"#b5cdd8"),
                      ("Reserved and unused",516,"#f1f3f4")]:
        c.rect(x,257,16,16,col)
        c.text(x+24,271,lab,15,GREY,700)
    return finish(c)


def task_scale():
    c=Canvas("transfer-scale","Effect of spreading one task over eight blocks",411)
    primary=[x for x in table("settings") if x["scope"]=="evict" and x["panel"]=="main"]
    for j,k in enumerate(G):
        x0,y0=13+(j%2)*389,22+(j//2)*185
        rows=[r for r in primary if r["case"]==k]
        assert [int(x["m"]) for x in rows]==[4,16,32,64,128,256,512,1024]
        x=pos(0,7,x0+44,x0+344)
        y=pos(.135,3.4,y0+131,y0+12,log2)
        c.text(x0,y0,NAMES[k]+"   /   "+SHORT[k],16,INK,700)
        for tick in [.2,.5,1,2,3]:
            c.end(x0+32,y(tick)+4,f"{tick:g}",13,GREY)
            c.line(x0+40,y(tick),x0+353,y(tick),GREY if tick==1 else LINE,1.2 if tick==1 else .65)
        for key,col in [("idle1/y1",GREY),("y8/y1",TEAL)]:
            last=None
            for i,v in enumerate(rows):
                level=float(v[key])
                assert .135<float(v[key+"_lo"])<=level<=float(v[key+"_hi"])<3.4
                if last is not None:
                    c.line(x(i-1),y(last),x(i),y(level),col,1.15 if col==GREY else 2,"3 2" if col==GREY else "")
                c.line(x(i),y(float(v[key+"_hi"])),x(i),y(float(v[key+"_lo"])),col,1.8)
                if key=="y8/y1":
                    c.point(x(i),y(level),col,4)
                    c.mid(x(i),y0+151,v["m"],13,INK if i in (1,6) else GREY,900 if i in (1,6) else 400)
                else:
                    c.point(x(i),y(level),col,3,"square")
                last=level
    c.line(8,397,28,397,TEAL,2)
    c.point(18,397,TEAL,4)
    c.text(37,402,"Eight working blocks / one",14,TEAL,700)
    c.line(258,397,278,397,GREY,1.5,"2 2")
    c.point(268,397,GREY,3,"square")
    c.text(285,402,"One working + seven idle / one",14,GREY,700)
    c.end(766,402,"Tasks   /   time ratios on log scale",14,GREY)
    return finish(c)


def response_grid():
    c=Canvas("transfer-grid","Historical row responses at fixed m and corresponding width checks",362)
    lengths=[1,2,4,8,9,16,31,32,33,64,128]
    values={(r["case"],int(r["length"])):r for r in table("alignment")
            if r["case"] in L and r["scope"]=="evict" and r["m"]=="131072"}
    assert len(values)==55
    c.text(7,21,"Row length",16,INK,700)
    c.end(766,21,"131,072 rows    /    new time divided by parent time",15,GREY,700)
    for j,length in enumerate(lengths):
        x=112+j*60
        primary=length in (1,32)
        c.mid(x+29,49,str(length),15,INK if primary else GREY,900 if primary else 400)
        if primary:
            c.line(x+3,55,x+54,55,INK,2)
        for i,k in enumerate(L):
            top=61+46*i
            if j==0:
                c.text(7,top+23,NAMES[k],16,INK,700)
            v=values[k,length]
            fill,col={"gain":(GBG,TEAL),"loss":(RBG,RUST)}.get(v["native"],("#f1f4f6",GREY))
            c.rect(x,top,58,43,fill)
            c.mid(x+29,top+21,f"{float(v['ratio']):.2f}",16,col,700)
            if v["both"]=="1":
                c.point(x+29,top+33,INK,3.5)
            if v["uses_warp"]=="0":
                c.line(x+3,top+41,x+55,top+41,BLUE,2)
    for col,fill,x,lab in [(TEAL,GBG,8,"Gain"),(RUST,RBG,130,"Regression"),(GREY,"#f1f4f6",299,"Other")]:
        c.rect(x,303,21,17,fill)
        c.text(x+29,317,lab,15,col,700)
    c.end(764,317,"Primary columns marked above",14,GREY)
    c.point(18,343,INK,4)
    c.text(37,348,"W32 loses to W1 and W4 beats W32",15,INK,700)
    c.line(421,342,449,342,BLUE,2)
    c.text(460,348,"Thread path retained by the landing",15,BLUE,700)
    return finish(c)


def transfer_matrix():
    """Separate the three predeclared tests from the observed historical pattern."""
    c=Canvas("transfer-evidence","Which workload effects transfer across implementations?",544)
    panel=main_panel()
    evidence=("component","native_direction","native_prediction")
    tests=(258,335,413)
    c.text(7,20,"Nine additional upstream changes",16,INK,900)
    c.end(769,20,"A100    /    Primary workloads and simultaneous bounds",14,GREY,700)
    c.line(0,30,W,30,INK,1.2)
    c.text(7,50,"Implementation",14,GREY,700)
    c.text(7,70,"Repository and PR",13,INK,700)
    c.text(133,70,"Operation",13,INK,700)
    c.mid(335,50,"Specified predictions",14,GREY,700)
    c.mid(618,50,"Measured new / parent time",14,GREY,700)
    for x,caption in zip(tests,["Control","Size of I","Path test"]):
        c.mid(x,70,caption,13,INK,700)
    for x,caption in [(494,"A"),(554,"B"),(613,"I"),(713,"Reversal")]:
        c.mid(x,70,caption,13,INK,700)
    labels={"support":("Pass",TEAL,"#e5f4ee"),"refute":("Fail",RUST,"#ffefe6"),
            "unresolved":("Open",GREY,"#edf0f4")}
    flips={"support":("Observed",BLUE),"refute":("Excluded",GREY),"unresolved":("Open",GREY)}
    for top,group,title,rule in [
        (80,L,"Fewer units per row    /    32 to 1 at 131,072 rows","Expected I > 1.20"),
        (270,G,"Fewer tasks    /    512 to 16 at eight chunks each","Expected I < 1/1.20")]:
        c.rect(0,top,W,24,"#e7f0f4")
        c.text(8,top+17,title,14,INK,700)
        c.end(768,top+17,rule,13,INK,700)
        for i,k in enumerate(group):
            y=top+45+i*33
            r=panel[k]
            c.text(7,y,NAMES[k]+" #"+r["pr"],13,INK,700)
            c.text(133,y,{"locus":"Q8 matvec","ggml":"Max pool","tona":"State*","foundry":"Rank*"}.get(k,SHORT[k]),13,GREY)
            for x,t in zip(tests,evidence):
                name,ink,bg=labels[r[t]]
                c.rect(x-35,y-16,70,23,bg)
                c.mid(x,y,name,13,ink,700)
            for x,key in [(494,"native_A"),(554,"native_B"),(613,"native_I")]:
                c.mid(x,y,f"{float(r[key]):.3f}" if x!=613 else f"{float(r[key]):.2f}",14,INK,700 if x==613 else 400)
            text,color=flips[r["reversal"]]
            c.mid(713,y,text,13,color,700)
            c.line(0,y+11,W,y+11,LINE,.7)
    c.line(0,427,W,427,INK)
    c.text(7,450,"Supported or observed",14,INK,900)
    for x,t in zip((*tests,713),(*evidence,"reversal")):
        count=sum(panel[k][t]=="support" for k in KEYS)
        c.mid(x,450,f"{count} / 9",16,TEAL if t!="reversal" else BLUE,900)
    c.line(0,460,W,460,INK)
    c.text(7,480,"Control tests the schedule. The path test includes historical endpoint predictions and applicable guard checks.",13,INK)
    c.text(7,498,"I compares B to A within each block. A reversal requires a gain (>1.10×) and a loss (>20%) on the same change.",13,INK)
    c.text(7,516,"Open denotes an inconclusive interval. The split prediction did not require a reversal.",13,GREY)
    c.text(7,534,"* Stage only. Tona covers the state update and Foundry the optional ranking step. All rows are forward calls.",13,GREY)
    return finish(c)


def make():
    return [native(),controlled(),lanes(),task_scale(),response_grid(),transfer_matrix()]


def export(names):
    from playwright.sync_api import sync_playwright
    import pymupdf
    with sync_playwright() as toolkit:
        browser=toolkit.chromium.launch(args=["--disable-gpu"])
        page=browser.new_page()
        page.route("**/*",lambda req:req.abort())
        for key,h in names:
            src=(PLOTS/(key+".svg")).read_text()
            page.set_content(f'<style>@page{{size:{W}px {h}px;margin:0}}body{{margin:0}}svg{{display:block}}</style>'+src)
            page.evaluate("document.fonts.ready")
            spots=page.evaluate("""() => {
                let canvas=document.querySelector("svg").getBoundingClientRect(), end=[];
                let prev=[];
                for(const t of document.querySelectorAll('text')){
                    let b=t.getBoundingClientRect();
                    if(b.top<canvas.top-1||b.bottom>canvas.bottom+1||b.left<canvas.left-1||b.right>canvas.right+1)
                        end.push(t.textContent);
                    for(let [a,u] of prev)if(Math.min(a.right,b.right)-Math.max(a.left,b.left)>1
                        &&Math.min(a.bottom,b.bottom)-Math.max(a.top,b.top)>2)end.push([u,t.textContent]);
                    prev.push([b,t.textContent])
                }return end;
            }""")
            assert not spots,(key,spots)
            data=page.pdf(print_background=True,prefer_css_page_size=True)
            with pymupdf.open(stream=data,filetype="pdf") as pdf:
                assert len(pdf)==1 and len(pdf[0].get_text())>70
            (ROOT/"work"/(key+".pdf")).write_bytes(data)
            print("Saved vector figure",key)
        browser.close()


if __name__=="__main__":
    arg=ArgumentParser()
    arg.add_argument("--pdf",action="store_true")
    args=arg.parse_args()
    out=make()
    if args.pdf:
        export(out)
