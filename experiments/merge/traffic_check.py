"""Decode graphs, numerical tests and paired block summaries. CPU only."""
from functools import lru_cache
from itertools import product
import json
from math import isfinite
from statistics import median

from experiments.pilot.assets import HASHES
from .backend_check import accuracy, assignment, decode, expect, hexdigest, records
from .backend_design import LIMITS
from .backend_integrity import integrity
from .build import RESULTS
from .stats import data, flatten_hw, lower_rank
from .traffic_design import ARMS, BLOCKS, FILES, PR, REV, document, order, params, seed, verify

PARENTS = ("old","aa")


@lru_cache(None)
def family():
    return len(verify())*2*2*2*3  # models, parents, confirmation processes, three tails


@lru_cache(None)
def earlier(k):
    return data(RESULTS/"backend"/f"{k}-1.jsonl.gz")[1]["metadata"]


def preamble(raw, k, r, phase, trials, smoke):
    q = params(k)
    cfg = raw[1]
    assert raw[0]["seed"]==seed(k,r,phase)
    assert cfg["kind"]=="configuration" and cfg["params"]==q and cfg["smoke"]==smoke
    assert cfg["metadata"]==earlier(k) and cfg["source"]==records() and cfg["revision"]==REV
    assert cfg["limits"]==LIMITS and cfg["input"]==document(k,r,smoke)
    assert cfg["corpus"]==HASHES["data.zip"] and cfg["files"]=={k:list(v) for k,v in FILES.items()}
    assert hexdigest(cfg["cache"]) and hexdigest(cfg["first"]) and cfg["ncases"]==len(trials)
    assert all((v["model"],v["run"],v["pr"],v["scope"])==(k,r,PR,phase) for v in raw[1:-1])
    assert all(not hw["other"] for hw in flatten_hw(raw))
    t = {x["arm"]:x for x in raw[2:6]}
    assert set(t)==set(ARMS)
    for a,u in t.items():
        assert u["kind"]=="setup"
        assert u["assignment"]==(list(assignment(a,q["layers"])) if phase=="full" else None)
        assert decode(u["plan"])==expect(q,phase,a)
    plans = {a:u["plan"] for a,u in t.items()}
    assert plans["aa"]["launch"]==plans["old"]["launch"]==plans["restore"]["launch"]
    for a,v in plans.items():
        yield dict(model=k,run=r,phase=phase,arm=a,nodes=v["nodes"],other=v["other"],
                   same_other=int(v["other"]==plans["old"]["other"]),cache=cfg["cache"],first=cfg["first"],
                   launch=json.dumps(v["launch"],sort_keys=True))


def numerical(t, u, q, ph):
    assert t["kind"]=="check" and u["kind"]=="replay" and u["phase"]==t["phase"]==ph
    assert hexdigest(t["reference"]) and hexdigest(t["inputs"])
    flags = t["before"],u["terminal"],u["after"]
    assert all(set(v)==set(ARMS) for v in (*flags,t["quality"],u["decisions"]))
    decisions = {}
    row = dict(reference=t["reference"], inputs=t["inputs"])
    for a,quality in t["quality"].items():
        assert hexdigest(quality["output"])
        for x in ("old","stock"):
            score = quality[x]
            accuracy(score,ph)
            if ph=="full":
                row[f"{a}_{x}_top"] = int(score["top"])
            row[f"{a}_{x}_exact"] = int(score["exact"])
            row[f"{a}_{x}_rel"] = score["relative"]
            if quality["output"]==(t["reference"] if x=="stock" else t["quality"]["old"]["output"]):
                assert score["exact"]
        d = integrity(q,ph,a,quality,*flags,False)
        assert d==u["decisions"][a]
        decisions[a] = d["valid"]
        row[a+"_replay"] = d["replay_ok"]
        row[a+"_valid"] = d["valid"]
    assert u["valid"]==all(decisions.values())
    row["valid"] = min(decisions[a] for a in ("old","aa","new"))
    row["repair"] = min(decisions[a] for a in ("old","aa","restore"))
    return row


def timing(t,phase):
    assert t["kind"]=="time" and t["phase"]==phase and t["inner"]==1 and t["prep"] is None
    z = t["samples"]
    n = BLOCKS[phase]
    assert len(t["order"])==n and all(sorted(p)==sorted(ARMS) for p in t["order"])
    assert t["wall_s"]>0 and set(z)==set(ARMS)
    assert all(len(v)==n and all(isfinite(x) and x>0 for x in v) for v in z.values())
    drift = median(b/a for a,b in zip(z["old"],z["aa"],strict=True))
    delta = median(b-a for a,b in zip(z["old"],z["aa"],strict=True))
    row = dict(duplicate=drift,duplicate_us=delta,wall_s=t["wall_s"])
    for label in ARMS:
        row[label+"_us"] = median(z[label])
    for base,a in product(PARENTS,("new","restore")):
        key = f"{base}_{a}_"
        pct = sorted(100*(v-u)/u for u,v in zip(z[base],z[a],strict=True))
        diff = sorted(v-u for u,v in zip(z[base],z[a],strict=True))
        row[key+"pct"] = median(pct)
        row[key+"delta"] = median(diff)
        if phase=="local" and a=="new":
            for tag,c in (("",2),("joint_",family())):
                rank = lower_rank(n,c)
                assert rank>0
                row[key+tag+"lo"] = pct[rank-1]
                row[key+tag+"hi"] = pct[-rank]
                row[key+tag+"delta_lo"] = diff[rank-1]
    return row


def parse(folder,k,r,phase,smoke=False):
    raw = data(folder/f"{phase}-{k}-{r}.jsonl.gz")
    trials = order(k,r,phase,smoke)
    plans = list(preamble(raw,k,r,phase,trials,smoke))
    q = params(k)
    chunks = raw[6:-2]
    width = 2 if smoke else 3
    assert len(chunks)==width*len(trials) and raw[-2]["kind"]=="complete"
    checks,values,bad = [],[],[]
    for i,x in enumerate(trials):
        t,*measure,u = chunks[i*width:(i+1)*width]
        assert all(v["index"]==i for v in (t,*measure,u))
        assert t["request"]==x
        fields = dict(model=k,run=r,index=i,**{name:v for name,v in x.items() if name!="run"})
        result = numerical(t,u,q,phase)
        checks.append(dict(**fields,**result))
        if not u["valid"]:
            bad.append(i)
        if not smoke:
            values.append(dict(**fields,valid=result["valid"],repair=result["repair"],**timing(measure[0],phase)))
    assert raw[-2]["invalid"]==bad
    return plans,checks,values
