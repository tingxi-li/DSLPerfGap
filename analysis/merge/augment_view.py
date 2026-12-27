"""Inspect a real published panel and choose supplemental workloads, entirely offline."""
from argparse import ArgumentParser
import json
from math import isclose
from pathlib import Path
from statistics import geometric_mean

from book import HERE,ROOT,rows,one,yes
from explorer import caption

OUT=ROOT/"work/merge-panel.html"
PROJECTS={"I":"llama.cpp","J":"ONNX Runtime","K":"PyTorch","L":"PyTorch","FW":"Paddle"}
SOURCE={"I":"ggml","J":"ort","K":"aten","L":"lanes","FW":"framework"}
OPERATORS=dict(argmax="Argmax",transpose="Transpose",tile="Tile",group="GroupNorm",softmax="Softmax",
               logsoftmax="LogSoftmax",cumsum="Cumsum",triangle="Triangular",depthwise="Depthwise convolution",
               topk="TopK",prelu="PReLU",gather="Gather",rms="RMSNorm")


def describe(frame,x):
    name=SOURCE[frame]
    if frame=="FW":
        f=x["op"]
        base=" × ".join([x["m"],x["n"]]+([] if x["inner"]=="1" and f in ("topk","rms") else [x["inner"]]))
        suffix=[]
        if f=="topk":
            suffix=["k="+x["k"],"有序" if x["mode"]=="1" else "无序"]
        elif f=="gather":
            suffix=["取 "+x["k"],x["dist"],"模式 "+x["mode"]]
        elif f=="prelu":
            suffix=["模式 "+x["mode"]]
            if x["mode"]=="2":
                base=" × ".join(x[t] for t in ("m","inner","n"))
        elif "softmax" in f:
            suffix=["轴 1"]
        return base," · ".join([x["t"].upper(),*suffix])
    if frame=="J":
        def dims(key):
            return "×".join(map(str,json.loads(x[key])))
        out=dims("shape")+" → "+dims("out")
        code="副本" if x["op"]=="tile" else "转置"
        opts="".join((" "+v if v not in ("","[]") else "") for v in (x["extra"],x["opt"]))
        return out,f'{x["dtype"].upper()} · {code}{opts} · {x["dist"]} · 偏移 {x["offset"]}'
    if frame=="K":
        dims=" × ".join(x[k] for k in ("m","n","spatial") if x[k] not in ("","0"))
        g=f' · g={x["groups"]}' if x["op"]=="group" else ""
        return dims,f'{x["dtype"]} · {x["layout"]}{g} · {x["values"]} · 偏移 {x["xoff"]}'
    if frame=="L":
        return x["shape"].replace("x","×")," · ".join(t for t in
                (x["params"],x["dtype"],x["layout"],x["values"],"偏移 "+x["xoff"]) if t)
    return caption(name,x).split(" ")[0],caption(name,x).split(" ",1)[1]


def records():
    meta={}
    for f,stem in SOURCE.items():
        for x in rows(stem+("_inputs" if f=="FW" else "_cells"),phase="direct" if f=="I" else "graph"):
            if x.get("relation","primary")=="primary" and x.get("queries","all")=="all":
                key=f,x["pr"],x["index"]
                assert key not in meta
                meta[key]=x
    observed={(x["frame"],x["pr"],x["index"]):x for x in rows("augment_sum_inputs")}
    for t in rows("augment_panels"):
        p=t["pr"]
        f=t["frame"]
        later=f!="FW"
        q=one("augment_sum_panels",pr=p)
        raw=one("review_panels" if later else "fw_published_panels",pr=p)
        assert raw["url"]==t["url"] and raw["url"].startswith("https://github.com/")
        op=raw.get("op",meta[f,p,"0"].get("op","argmax"))
        items=[]
        for r in rows("augment_inputs",pr=p):
            k=f,p,r["index"]
            tm=observed.pop(k)
            label,sub=describe(f,meta[k])
            v=dict(i=int(r["index"]),title=label,note=sub,public=yes(r,"public"),ratio=float(r["first"]),
                   old=float(tm["p0_old_time"]),new=float(tm["p0_new_time"]),loss=yes(r,"loss"),alarm=yes(r,"alarm"),
                   bounds=[[float(r[f"p{j}_old_{a}"]) for a in ("lo","med","hi")] for j in (1,2)])
            if v["public"]:
                if f=="FW":
                    v["reports"]=[["公开值",float(one("fw_published_rows",pr=p,index=r["index"])["public_speed"])]]
                else:
                    v["reports"]=[[a["device"],float(a["published"])] for a in rows("review_matched",pr=p,index=r["index"])]
                assert v["reports"]
            assert (min(pt[0] for pt in v["bounds"])>1.2)==v["loss"]
            items.append(v)
        panel=[x for x in items if x["public"]]
        held=sorted([x for x in items if not x["public"]],key=lambda z:(-z["ratio"],z["i"]))
        assert len(panel)==int(t["panel"]) and len(held)==16
        assert isclose(1/geometric_mean(x["ratio"] for x in panel),float(t["speed0"]))
        assert int(t["losses"])==sum(x["loss"] for x in held)
        assert int(t["worst_id"])==held[0]["i"]
        assert all(x["alarm"]==x["loss"] for x in held)
        def curve(table,name):
            return sorted((dict(k=int(u["k"]),speed=float(u["speed"]),ids=[int(i) for i in u["ids"].split("|") if i])
                           for u in rows(table,pr=p,field=name)),key=lambda a:a["k"])
        traces=[curve("augment_curves","first"),curve("augment_sum_curves","p0_old_med")]
        for series in traces:
            assert [v["k"] for v in series]==list(range(17))
        example=None
        for level in ("simultaneous","repeated","screen"):
            hits=rows("add_one_examples",pr=p,metric="G",rule=level)
            if not hits:
                continue
            assert len(hits)==1
            a=hits[0]
            left=[int(v) for v in a["before_ids"].split("|")]
            new=int(a["added"])
            assert new not in left
            sample=one("add_one_panels",pr=p,metric="G",rule=level)
            example=dict(left=left,added=new,signals=a["signal_ids"].replace("|","、"),
                         limit=level=="simultaneous",repeat=level!="screen",prob=float(sample["prob"]))
            break
        yield dict(example=example,pr=int(p),project=PROJECTS[f],op=OPERATORS[op],url=t["url"],phase=t["phase"],alt=yes(t,"alt"),
                   sample=t["sample"],g0=float(t["speed0"]),t0=float(q["original"]),strict=yes(q,"strict_both"),
                   minimum=float(t["minimum"]),gk=int(t["minimum_k"]),tk=int(q["screen_k"]),
                   low=float(t["lower"]),sumlow=float(q["strict_min"]),panel=panel,held=held,curves=traces)
    assert not observed


def build(out):
    table=list(records())
    assert len(table)==17 and len({t["pr"] for t in table})==17
    text=(HERE/"panel.html").read_text()
    for key,val in [("css",(HERE/"panel.css").read_text()),("script",(HERE/"panel.js").read_text()),
                    ("data",json.dumps(table,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c"))]:
        marker="%%"+key+"%%"
        assert text.count(marker)==1
        text=text.replace(marker,val)
    assert "%%" not in text
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(text)
    print(out,out.stat().st_size)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--out",default=OUT,type=Path)
    build(cli.parse_args().out)
