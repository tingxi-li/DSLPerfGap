"""Measure two successive changes without treating shared revisions as independent."""
from statistics import median
from .build import RESULTS
from .graph_report import STUDIES, ROOT, extract, by, checks_table, confirm, process
from .stats import data, write_csv

NAME = "w8"
SETTING = ("pr","model","path","batch","tokens","past")
PROJECTIONS = ("qkv","o","gate_up","down")
NL = {"w8q15":28, "w8l1":16, "w8l8":32}


def contrast(records, pr):
    """Relabel arms, retaining the paired timing order and exactness requirement."""
    mapping = ({"old":"old","aa":"aa","new":"new","first":"first","half":"half","all":"all"}
               if pr==20331 else {"ancestor":"old","ancestor_aa":"aa","old":"new"})
    for x in records:
        r = dict(x,pr=pr)
        if "arm" in r:
            if r["arm"] not in mapping:
                continue
            r["arm"] = mapping[r["arm"]]
        if pr == 19233 and r.get("phase")=="full" and r.get("arm")=="new":
            r["arm"] = "all"
        if x["kind"]=="time":
            def key(a):
                name = mapping[a]
                return "all" if pr==19233 and x["phase"]=="full" and name=="new" else name
            r["samples"] = {key(k):v for k,v in x["samples"].items() if k in mapping}
            r["order"] = [[key(k) for k in one if k in mapping] for one in x["order"]]
        yield r


def audit(items):
    cfg, = [r for r in items if r["kind"]=="configuration"]
    model = cfg["model"]
    n = NL[model]*4
    traces = [r for r in items if r["kind"]=="trace"]
    assert len(traces)==5 and len({(r["path"],r["batch"],r["tokens"]) for r in traces})==5
    for r in traces:
        assert r["selected"]==[[n//8,s] for s in PROJECTIONS]
        assert len(r["calls"])==n and r["counts"]==dict(old=0,aa=0,first=1,half=n//2,all=n,
                                                        ancestor=n,ancestor_aa=n)
        for idx,c in enumerate(r["calls"]):
            assert c["layer"] == idx//4 and c["projection"] == PROJECTIONS[idx%4] and c["side"]=="old"
            assert c["shape"][0] == r["tokens"]*r["batch"]
            assert c["stride"] == [c["shape"][1],1]
    launches = [r for r in items if r["kind"]=="launches"]
    assert len(launches)==5*7
    for r in launches:
        obs = r["observed"]
        arm = r["arm"]
        assert sum(obs.values())==n
        assert obs.get("new",0)=={"first":1,"half":n//2,"all":n}.get(arm,0)
        assert obs.get("ancestor",0)==(n if arm.startswith("ancestor") else 0)
    return cfg


def effects(summary, traces):
    trace = by(traces,SETTING)
    for k, rows in by(summary,SETTING).items():
        setting = dict(zip(SETTING,k))
        info, *more = trace[k]
        assert len(more)==2 and all(x["calls"] == info["calls"] for x in more)
        n = NL[setting["model"]]
        base = next(x for x in rows if x["phase"]=="full" and x["arm"]=="all")
        for scope, regime in (("op","evict"),("op","repeat"),("module",None)):
            selected = sorted([x for x in rows if x["phase"]==scope and x["arm"]=="new"
                               and x["prep"]==regime],key=lambda y:y["index"])
            assert len(selected)==4
            prediction = sum(c["delta0"] for c in selected)*n
            factor = 100/base["old_us"]
            record = dict(**setting, phase=scope, prep=regime, layers=n, physical_calls=n*4,
                          valid=int(all(x["valid"] and x["valid_screen"] for x in selected+[base])),
                          exact=int(all(x["exact"] for x in selected+[base])),
                          width=info["calls"][0]["shape"][1], hidden=info["calls"][3]["shape"][1],
                          any_local_harm=int(any(x["harm20"] for x in selected)),
                          any_local_gain=int(any(x["gain10"] for x in selected)),
                          local_ratio=median(v["ratio"] for v in selected),
                          predicted_us=prediction, predicted_pp=prediction*factor,
                          delta_us=base["delta"], delta_pp=base["delta"]*factor,
                          residual_pp=(base["delta"]-prediction)*factor, ratio=base["ratio"],
                          lower=base["lower"], upper=base["upper"], material=base["material"],
                          old_us=base["old_us"], aa=base["worst_aa"])
            for name,t in zip(PROJECTIONS,selected,strict=True):
                record[name+"_ratio"] = t["ratio"]
                record[name+"_us"] = t["delta"]
            yield record


def report(root=RESULTS,dest=ROOT):
    STUDIES[NAME]=SETTING
    configs,reqs,scores,traces,anchors = [],[],[],[],[]
    for f in sorted((root/NAME).glob("*.jsonl.gz")):
        items = data(f)
        configs.append(audit(items))
        for r in items:
            if r["kind"]=="anchor":
                anchors.append({**{k:r[k] for k in (*SETTING[1:],"run","request")},**r["dynamic"]})
        for pr in (19233,20331):
            extract(NAME,list(contrast(items,pr)),reqs,scores,traces)
    assert len(configs)==9 and len(anchors)==9*5*6
    for key in NL:
        cfg = [r for r in configs if r["model"]==key]
        assert sorted(r["run"] for r in cfg)==[0,1,2]
        assert len({x[0] for c in cfg for x in c["prefill"]})==18
        folds = [{doc for batch in c["decode"] for doc,pos in batch} for c in cfg]
        assert all(not a & b for j,a in enumerate(folds) for b in folds[:j])
    assert all(len({str(c["prefill"]) for c in configs if c["run"]==i})==1 for i in range(3))
    assert all(x["blocks"]==dict(op=31,module=15,full=11)[x["phase"]] for x in reqs)
    runs = list(process(reqs,NAME))
    checks = list(checks_table(scores,NAME))
    summary = list(confirm(runs,NAME))
    results = list(effects(summary,traces))
    assert len(results)==2*3*5*3
    for tag,rows in (("requests",reqs),("anchors",anchors),("checks",checks),
                     ("runs",runs),("summary",summary),("projection",results)):
        write_csv(dest/f"w8_{tag}.csv",rows)
    return results


if __name__=="__main__":
    for x in report():
        if x["prep"]=="evict":
            print(x["model"],x["pr"],x["path"],x["batch"],x["tokens"],x["ratio"],x["material"])
