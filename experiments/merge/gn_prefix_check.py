"""Reconstruct every plan and check the GroupNorm deployment ledger without CUDA."""
from collections import Counter, defaultdict
from functools import lru_cache
import json
from math import isfinite

from .build import RESULTS
from .gn_prefix_plan import (BLOCKS, FIELDS, ORIGINS, VERSIONS, deployments, requests, seed,
                             sites)
from .gn_prefix_pools import groups
from .graph_report import by
from .partitions import hashed
from .stats import data, flatten_hw


def unique(g, cols):
    result = {}
    for row in g:
        k = tuple(row[c] for c in cols)
        assert k not in result, k
        result[k] = row
    return result


@lru_cache(None)
def provenance(model):
    task = data(RESULTS/"sites"/f"gn-{model}-0.jsonl.gz")[1]
    source = data(RESULTS/"group"/"group-0.jsonl.gz")[1]
    return task["metadata"], task["implementation"], source["hashes"]


def assess(t, b=0):
    assert all(type(t[h]) is bool for h in ("finite","strict","exact","passed"))
    if t["finite"]:
        assert all(isfinite(t[h]) and t[h]>=0 for h in ("max_abs","rel_l2"))
        assert t["exact"] == (t["max_abs"]==0)
        if t["exact"]:
            assert t["strict"] and t["rel_l2"]==0
    else:
        assert not t["strict"] and not t["exact"] and t["rel_l2"] is t["max_abs"] is None
    if b:
        assert t["predictions"]==b and 0 <= t["same_top1"] <= b
    else:
        assert "predictions" not in t and "same_top1" not in t
    ok = t["strict"] and t["rel_l2"]<=1e-4 and (not b or t["same_top1"]==b)
    assert t["passed"] == ok
    return ok


def geometry(trace, key):
    calls = sites()[key]
    names = [v["name"] for v in calls]
    assert trace["order"]==names and len(set(names))==len(calls)
    nodes = trace["signatures"]
    assert set(x["signature"] for x in calls)==set(range(len(nodes)))
    for c in calls:
        assert hashed(nodes[c["signature"]])==c["node"]
    for i,x in enumerate(nodes):
        assert x["sites"]==[v["name"] for v in calls if v["signature"]==i]
        assert x["count"]==len(x["sites"]) and x["shape"][0]==key[2] and x["dtype"]=="torch.float32"
    assert trace["span"]==nodes[0]["shape"][2]*nodes[0]["shape"][3]
    arms = {k:deployments(names,k) for k in BLOCKS}
    assert hashed(arms["graph"])==trace["plan"] and hashed(arms["eager"])==trace["eager"]
    assert all(arms["graph"][k]==v for k,v in arms["eager"].items())
    return arms


def programs(z, nodes, setup, arms, fields):
    traces = unique(z,("index","arm"))
    stages = ("git_old","git_new","release_old","release_new","constants")
    expected = {(i,k) for i in range(len(nodes)) for k in stages} | {(0,"divisor")}
    assert set(traces)==expected
    sig = {site:i for i,node in enumerate(nodes) for site in node["sites"]}
    local = []
    for (i,a),q in sorted(traces.items()):
        label = a.rsplit("_",1)[-1]
        x = q["launch"]
        node = nodes[i]
        assert x["grid"]==[fields["batch"],node["groups"]]
        assert x["executable"]==hashed([d for _,_,d in x["sections"]])
        assert x["warps"]>0 and x["tile"]>0 and x["registers"]>0
        assert q["activation"]==traces[i,"git_old"]["activation"]
        assert len(bytes.fromhex(q["activation"]))==32
        if a in ("constants","divisor"):
            for f in ("tile","warps","grid"):
                assert x[f]==traces[i,"git_new"]["launch"][f]
        tests = q["tests"]
        assert set(tests)==({"parent","fp64","cross","merged"} if a in ("constants","divisor")
                            else {"parent","fp64","cross"})
        result = {}
        for name, group in tests.items():
            assert len(group)==3
            checks = [assess(g) for g in group]
            result.update({name+"_valid":int(all(checks)), name+"_exact":int(all(g["exact"] for g in group)),
                           name+"_failed":" ".join(str(n) for n,y in enumerate(checks) if not y)})
        peer = "git_"+label if label in ("old","new") else "git_new"
        local.append(dict(**fields, index=i, arm=a, span=node["width"], count=node["count"],
                          activation=q["activation"], text_matches_git=int(
                              x["executable"]==traces[i,peer]["launch"]["executable"]),
                          **{k:x[k] for k in ("tile","warps","registers","spills","shared","executable")},
                          **result))
    recorded = unique(setup,("arm",))
    assert set(recorded)=={(k,) for k in arms}
    graphs = []
    for a, plan in arms.items():
        x = recorded[a,]
        assert sum(x["target"].values())==x["gn"] and sum(x["kinds"].values())==x["total"]
        assert x["gn"]==(0 if a=="stock" else len(sig)) and x["total"]>=x["gn"]
        actual, expected = Counter(), Counter()
        for t,n in x["target"].items():
            v = json.loads(t)
            assert "group_norm_forward_kernel" in v["kernel"] and v["block"][1:]==[1,1]
            actual[tuple(v["grid"]),v["block"][0]]+=n
        if a!="stock":
            for s,k in plan.items():
                launch = traces[sig[s],k]["launch"]
                expected[tuple(launch["grid"]+[1]),32*launch["warps"]]+=1
        assert actual==expected, (a,actual,expected)
        graphs.append(dict(**fields, arm=a, gn=x["gn"], total=x["total"], other=x["other"],
                           other_same=int(x["other"]==recorded["git_old",]["other"]),
                           target=hashed(x["target"]), warm_s=x["warm_s"], capture_s=x["capture_s"]))
    return local, graphs


def checks(g, arms, fields):
    rows = unique(g, ("phase","arm","when"))
    assert set(rows)=={(p,a,t) for p in arms for a in arms[p] for t in ("before","after")}
    b = fields["batch"] if fields["model"]!="unet" else 0
    result, issues, valid = [], [], {}
    for phase,names in arms.items():
        for a in names:
            src, _, label = a.partition("_")
            cross = "" if a=="stock" else ORIGINS[1-ORIGINS.index(src)]+"_"+label
            outcomes = defaultdict(list)
            bad = False
            for t in ("before","after"):
                x = rows[phase,a,t]
                tests = x["tests"]
                expected = {"parent","stock"}
                if phase=="graph":
                    expected.add("direct")
                if cross in names:
                    expected.add("cross")
                assert set(tests)==expected and len(bytes.fromhex(x["output"]))==32
                for name, test in tests.items():
                    ok = assess(test, b)
                    outcomes[name].append(test)
                    if name=="parent" and label=="aa":
                        ok &= test["exact"] and x["output"]==rows[phase,src+"_old",t]["output"]
                    if not ok:
                        issues.append(dict(**fields, phase=phase, arm=a, when=t, test=name, **test))
                        bad |= name in ("parent","direct")
            same = rows[phase,a,"before"]["output"]==rows[phase,a,"after"]["output"]
            if not same:
                issues.append(dict(**fields, phase=phase, arm=a, when="both", test="replay"))
            valid[phase,a] = not bad and (phase!="graph" or same)
            attrs = {}
            for label,xx in outcomes.items():
                attrs[label+"_valid"] = sum(int(t["passed"]) for t in xx)
                attrs[label+"_exact"] = sum(int(t["exact"]) for t in xx)
            result.append(dict(**fields, phase=phase, arm=a, valid=int(valid[phase,a]),
                               stable=int(same), **attrs))
    return result, issues, valid


def verify_time(v, expected, smoke):
    phase = v["phase"]
    n = 3 if smoke else BLOCKS[phase]
    assert len(v["order"])==n and v["inner"]==1 and v["wall_s"]>0
    assert all(sorted(seq)==sorted(expected) for seq in v["order"])
    assert set(v["samples"])==set(expected)
    assert all(len(series)==n and all(isfinite(y) and y>0 for y in series) for series in v["samples"].values())
    assert v["prep"] is None if phase=="graph" else v["warm"]==2


def parse(folder, m, r, smoke=False):
    raw = data(folder/f"{m}-{r}.jsonl.gz")
    config = raw[1]
    assert raw[0]["seed"]==seed(m,r)
    assert config["kind"]=="configuration" and config["smoke"]==smoke
    assert tuple(config["versions"])==VERSIONS
    assert (config["metadata"], config["release"], config["hashes"])==provenance(m)
    assert all(not x["other"] for x in flatten_hw(raw))
    assert all((x["model"],x["run"],x["pr"])==(m,r,1112) for x in raw[1:-1])
    tab = by(raw[2:-1],FIELDS)
    assert set(tab)=={k for k in sites() if k[0]==m}
    timings, local, graphs, results, problems, inputs = [], [], [], [], [], []
    for key, values in sorted(tab.items()):
        fields = dict(zip(FIELDS,key),run=r)
        records = requests()[key,r,smoke]
        info, = [q for q in values if q["kind"]=="requests"]
        ids = [[i] for i in info["seeds"]] if m=="unet" else info["image_ids"]
        assert ids==[list(map(int,w["sources"].split())) for w in records]
        trace, = [q for q in values if q["kind"]=="trace"]
        arms = geometry(trace,key)
        panels = groups(key, arms["graph"], arms["eager"])
        assert {t["panel"] for t in values if t["kind"]=="setup" or "request" in t} == set(panels)
        assert values[-1]["kind"]=="complete" and values[-1]["peak"]>0
        same = {}
        for p, subset in panels.items():
            expected = {"graph":subset} if p else {"graph":subset, "eager":arms["eager"]}
            current = [q for q in values if q.get("panel")==p]
            part, graph = programs([q for q in values if q["kind"]=="local"],trace["signatures"],
                                   [q for q in current if q["kind"]=="setup"],subset,fields)
            if not p:
                local.extend(part)
            graphs.extend(dict(**z,panel=p) for z in graph)
            batches = by([q for q in current if "request" in q],("request",))
            assert set(batches)=={(i,) for i in range(len(records))}
            for j,row in enumerate(records):
                req = batches[j,]
                f = dict(**fields,request=j,panel=p)
                item, replay = req[0], req[-1]
                assert (item["kind"],replay["kind"])==("input","replayed")
                assert row["content"]==item["content"] and row["sources"]==item["sources"]
                assert len(bytes.fromhex(item["sha"]))==32
                assert same.setdefault(j,item["sha"])==item["sha"]
                if not p:
                    inputs.append(dict(**fields,request=j,sha=item["sha"],sources=item["sources"],content=item["content"]))
                active = [q for q in req if q["kind"]=="time"]
                assert [q["phase"] for q in active]==item["modes"] and sorted(item["modes"])==sorted(expected)
                for q in req:
                    if q["kind"]=="check":
                        assert q["s"]<=active[0]["s"] if q["when"]=="before" else q["s"]>=active[-1]["s"]
                marks, errors, valid = checks([q for q in req if q["kind"]=="check"],expected,f)
                assert replay["differences"]==sorted(v["arm"] for v in marks
                                                      if v["phase"]=="graph" and not v["stable"])
                results.extend(marks)
                problems.extend(errors)
                for q in active:
                    phase = q["phase"]
                    verify_time(q,expected[phase],smoke)
                    timings.append(dict(**f, phase=phase, samples=q["samples"],
                                        valid={a:valid[phase,a] for a in expected[phase]}))
    return timings, local, graphs, results, problems, inputs
