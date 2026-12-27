"""Offline walk-through from a public test and two real measurements to the same PR's deployments."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import json
from math import fsum,isclose
from pathlib import Path

from book import HERE,ROOT,EXP,TABLES,load,rows
from neighborsdoc import METHODS,NAMES

OUT=ROOT/"work/merge-review.html"
PROJ={"I":"llama.cpp","J":"ONNX Runtime","K":"PyTorch","L":"PyTorch","FW":"Paddle"}
BUDGETS=(("count",1),("count",2),("seconds",.25),("seconds",1),("fraction",.25),("fraction",1))
TOPICS={"later":"后续组","framework":"Paddle"}


def axis_name(axis):
    if axis[0] in "dr" and axis[1:].isdigit():
        stem="尺寸" if axis[0]=="d" else "重复次数"
        return f"第 {int(axis[1:])+1} 维{stem}"
    return {"spatial":"空间大小","inner":"内层长度","k":"选取数 k"}.get(axis,axis)


def schedules(job,menu):
    observed=job["tests"]
    flags=[]
    for method in ("actual","replay"):
        for kind,k in BUDGETS:
            t=menu[method,kind,k]
            gate=job["gate"] if method=="actual" else job["prevGate"]
            public=job["cost"] if method=="actual" else job["prevCost"]
            assert int(t["admitted"])==gate
            assert isclose(float(t["suite_seconds"]),public)
            cap=(k if kind=="seconds" else k*public if kind=="fraction" else float("inf"))
            elapsed=0.
            count=0
            alarm=located=0
            for u in observed[:int(k) if kind=="count" else 2]:
                if elapsed>=cap:
                    break
                a,cost=(u["alarm"],u["cost"]) if method=="actual" else (u["prevAlarm"],u["prevCost"])
                elapsed+=cost
                count+=1
                if a:
                    alarm=int(elapsed<=cap)
                    located=alarm*u["loss"]
                    break
            state=(count,alarm,located,int(elapsed>cap))
            assert state==tuple(int(t[key]) for key in ("tests","alarm","located","over"))
            assert isclose(elapsed,float(t["seconds"]))
            flags.append((count-1)+2*alarm+4*located+8*int(elapsed>cap))
    return flags


def evidence():
    result={}
    for t in rows("review_panels",both=1):
        metric={"cycles":"周期数","latency":"耗时","throughput":"吞吐量"}[t["metric"]]
        detail={"release":"对照为发布版","custom":"对照为另写的实现","reported":"按文中对照计算"}[t["comparator"]]
        landed="本机按关联的落地提交与其父版计时。" if t["api_merged"]=="0" else "本机按合并提交与其父版计时。"
        result[t["pr"]]=f"公开值按{metric}折算，{detail}。"+landed
    for t in rows("fw_published_panels",paired=1):
        source="正文" if t["where"]=="body" else "附图"
        result[t["pr"]]=f"公开值取自 PR {source}中的成对时间。本机按合并提交与其父版计时。"
    assert len(result)==17
    return result


def build_data(complete=None):
    if complete is None:
        complete=(TABLES/"consumer_changes.csv").exists() and (TABLES/"consumer_settings.csv").exists()
    full={v["pr"]:v for v in rows("consumer_changes")} if complete else {}
    if complete:
        assert len(full)==17
    origins=load(EXP/"neighbors_origins.csv")
    plans=load(EXP/"author_order_plan.csv")
    info=rows("public_chain_ledger")
    cases=rows("neighbors_inputs",primary=1)
    table={(t["pr"],t["index"]):t for t in cases}
    assert len(table)==2455 and len(origins)==171 and len(info)==17
    moves=defaultdict(list)
    for e in rows("neighbors_links",primary=1):
        tag=f'{axis_name(e["axis"])} {e["before"]} → {e["after"]}'
        moves[e["pr"],e["target"]].append((int(e["origin"]),tag,int(e["reversal"])))
    assert len(moves)==2284
    param={(t["pr"],t["index"]):json.loads(t["params"]) for t in load(EXP/"neighbors_grid.csv")}
    author=defaultdict(list)
    decisions=defaultdict(dict)
    model=defaultdict(list)
    for t in rows("author_inputs"):
        author[t["pr"],t["run"],t["rule"]].append(t)
    for t in rows("author_decisions"):
        if t["method"] not in ("actual","replay"):
            continue
        decisions[t["pr"],t["round"],t["policy"]][t["method"],t["kind"],float(t["limit"])]=t
    for t in rows("consumer_settings" if complete else "published_deployments"):
        model[t["pr"]].append([t["model"],t["setting"],t["status"],float(t["pct"]) if t["pct"] else None])
    assert sum(map(len,model.values()))==(624 if complete else 552)
    fixed={t["pr"]:t for t in rows("neighbors_panels",primary=1)}
    used={t["pr"]:{t["first"],t["second"]} for t in plans}
    for z in plans:
        used[z["pr"]].update((z["first"],z["second"]))
    prior={(x["pr"],x["round"],x["policy"]):x for x in rows("public_chain_jobs")}
    pages=[]
    notes=evidence()
    for t in info:
        p=t["pr"]
        metadata=[q for q in origins if q["pr"]==p]
        project=PROJ[metadata[0]["frame"]]
        assert len(metadata)==int(t["public"]) and t["url"]==metadata[0]["url"]
        assert t["url"].startswith("https://github.com/")
        subject=dict(id=p,panel=t["sample"],op=NAMES[p],repo=project,url=t["url"],note=notes[p],public=int(t["public"]),
                     printed=float(t["reported"]),local=float(t["speed"]),phase=t["phase"],
                     first=int(t["loss_inputs"]),count=int(t["edit_additional"]),loss=int(t["edit_all_loss"]),
                     model=t["model_status"],settings=model[p],trials={},examples={})
        outcome=full[p] if complete else t
        subject["group"]=outcome["study"] if complete else ("original" if subject["first"] else "pending")
        if complete:
            assert outcome["url"]==t["url"] and outcome["sample"]==subject["panel"]
            assert int(outcome["held_loss"])==subject["first"]
            subject["model"]=outcome["outcome"]
        assert bool(subject["settings"])==(complete or bool(subject["first"]))
        assert len(subject["settings"])==int(outcome["settings"] or 0)
        extra=[x for (pr,j),x in table.items() if pr==p and x["overlap"]!="public"]
        assert subject["loss"]==sum(int(x["loss"]) for x in extra)
        assert subject["count"]==len(extra)
        assert subject["printed"]>=1.10 and subject["local"]>=1.10
        counts=Counter(x[2] for x in model[p])
        assert counts["loss"]==int(outcome["loss"] or 0)
        for j in sorted(used[p],key=int):
            prev=table[p,j]
            origins_for_test=sorted(moves[p,j])
            a,edit,flip=origins_for_test[0]
            sources=[]
            for ix,tag,changed in origins_for_test:
                base=table[p,str(ix)]
                assert base["overlap"]=="public" and prev["overlap"]!="public"
                sources.append([ix,tag,changed,float(base["printed"]),base["status"],param[p,str(ix)]])
            subject["examples"][j]=dict(index=int(j),origin=a,edit=edit,alternatives=len(moves[p,j]),
                                        params=param[p,j],loss=int(prev["loss"]),joint=int(prev["joint_loss"]),
                                        origins=sources,status=prev["status"],
                                        lo=float(prev["lo"]) if prev["lo"] else None,
                                        hi=float(prev["hi"]) if prev["hi"] else None,
                                        prevRatio=float(prev["ratio0"]) if prev["ratio0"] else None,
                                        prevCost=float(prev["cost"]),prevAlarm=int(prev["alarm"]))
        for rule in METHODS:
            results=[]
            for trial in ("0","1","2"):
                k=p,trial,rule
                q=prior.pop(k)
                seq=sorted(author[k],key=lambda a:int(a["pos"]))
                assert [z["index"] for z in seq[-2:]]==[q["first"],q["second"]]
                assert len(seq)==subject["public"]+2
                basis=decisions[k]["actual","count",2]
                job=dict(cost=float(q["suite_s"]),prevCost=float(fixed[p]["public_cost_s"]),
                         speed=float(basis["old_speed"]) if basis["old_speed"] else None,gate=int(q["gate"]),
                         prevSpeed=float(fixed[p]["old_speed0"]) if fixed[p]["old_speed0"] else None,
                         prevGate=int(fixed[p]["old_pass0"] or "0"),tests=[])
                for u in seq[-2:]:
                    assert u["extra"]=="1"
                    j=u["index"]
                    job["tests"].append(dict(**subject["examples"][j],cost=float(u["cost"]),alarm=int(u["alarm"]),
                                           ratio=float(u["old_ratio"]) if u["old_ratio"] else None))
                job["flags"]=schedules(job,decisions[k])
                assert (job["flags"][1]//4)%2==int(q["located"])
                job["tests"]=[[q["index"],q["cost"],q["ratio"],q["alarm"]] for q in job["tests"]]
                results.append(job)
            subject["trials"][rule]=results
        pages.append(subject)
    assert not prior and len(plans)==len(author)==len(decisions)==408
    validate(pages)
    pages.sort(key=lambda p:(p["panel"]!="later",p["model"]!="loss",not p["first"],int(p["id"])))
    return dict(projects=TOPICS,methods=METHODS,items=pages,complete=complete)


def validate(items):
    summary=[s for s in rows("author_summary") if s["method"] in ("actual","replay")]
    assert len(summary)==192
    for t in summary:
        ix=BUDGETS.index((t["kind"],float(t["limit"])))+6*(t["method"]=="replay")
        parts=[(x,j) for x in items if x["panel"]==t["sample"] for j in x["trials"][t["policy"]]]
        decode=dict(located=4,alarm=2,over=8)
        for metric,mask in decode.items():
            assert isclose(sum(bool(job["flags"][ix]&mask) for p,job in parts)/3,float(t[metric]))
        def cost(a,job):
            return sum(z[1] if ix<6 else a["examples"][str(z[0])]["prevCost"]
                       for z in job["tests"][:1+(job["flags"][ix]&1)])
        assert isclose(fsum(cost(q,x) for q,x in parts)/3,float(t["seconds"]))


def render(path,data):
    html=(HERE/"review_flow.html").read_text()
    scope=("先在每项改动的另 16 个输入中筛出八项，再补齐其余九项。八项共 552 个模型设置，另九项共 72 个。不同 PR 的设置数悬殊，测试越多越有可能碰到慢例。"
           if data["complete"] else "在早期另一组 16 个留出输入上确认过回归的八个改动进入模型实验。")
    html=html.replace("%%model-scope%%",scope)
    html=html.replace("%%model-table%%","consumer_settings、consumer_changes" if data["complete"] else "published_deployments")
    for key,file in (("css","review_flow.css"),("script","review_flow.js")):
        html=html.replace("%%"+key+"%%",(HERE/file).read_text())
    obj=json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    html=html.replace("%%data%%",obj)
    assert "%%" not in html
    path.write_text(html)
    print(path,len(data["items"]),len(html))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,default=OUT)
    group=cli.add_mutually_exclusive_group()
    group.add_argument("--original",dest="complete",action="store_false")
    group.add_argument("--complete",dest="complete",action="store_true")
    cli.set_defaults(complete=None)
    args=cli.parse_args()
    render(args.output,build_data(args.complete))
