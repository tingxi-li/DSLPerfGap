"""Recompute the framework denominators, decisions and selected controls.

Run with python3 -I -S. Only raw logs, the three grids, the public
timing transcription and the release repository index enter the estimates.
Derived tables are read at the end of each analysis to detect disagreement.
"""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from functools import lru_cache
import gzip
from itertools import groupby
import json
from math import comb, isfinite, isclose
from pathlib import Path
from statistics import median
from types import SimpleNamespace as Row

HERE = Path(__file__).resolve().parent
RAW = HERE / "results"
TABLES = RAW / "tables"
BASE = ("old", "aa", "new")
RELEASE = {
    "framework": (900, 15, ("direct", "graph")),
    "burst": (846, 15, ("cold", "repeat", "eight")),
    "properties": (846, 15, ("direct",)),
    "geometry": (726, 6, ("cold", "eight")),
    "fw_dispatch": (672, 9, ("cold", "repeat")),
}
FAMILIES = dict(framework=900*2*2*2*3, burst=900*3*2*2*3, properties=900*2*2*3*3,
                geometry=726*2*2*3*8*3, fw_dispatch=1000*2*2*9*3*3)
ENVIRONMENTS = set()


def table(name, base=TABLES):
    with (base / (name+".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def key(q):
    return int(q["pr"]), int(q["index"])


def bootstrap(n):
    """Exact discrete 2.5% quantile of the bootstrap median rank."""
    assert n > 0 and n % 2
    for j in range(1, n+1):
        mass = sum(comb(n, r)*j**r*(n-j)**(n-r) for r in range(n//2+1, n+1))
        if 40*mass >= n**n:
            return j
    raise AssertionError(n)


@lru_cache(None)
def order(family):
    """Largest one-sided lower rank with tail probability at most .05/family."""
    mass = 0
    for i in range(31):
        mass += comb(31, i)
        if 20*family*mass > 2**31:
            assert i > 0
            return i
    raise AssertionError(family)


def graph(nodes, detail=True):
    out = []
    for x in nodes:
        if x["kind"]:
            out.append((x["kind"],))
        else:
            assert x["status"] == 0 and x["kernel"] and min(x["block"]+x["grid"]) > 0
            out.append((0, x["kernel"], tuple(x["block"]), x["shared"], tuple(x["grid"]) if detail else ()))
    assert out
    return tuple(sorted(out))


def launches(name, setup, meta, times):
    if name in ("framework", "burst", "properties"):
        d = setup["nodes" if name == "framework" else "short"]
        assert graph(d["old"]) == graph(d["aa"])
        if name == "properties":
            assert setup["calls"]["aa"] == setup["calls"]["old"]
            for arm in BASE:
                assert graph(setup["measured"]["lookup"][arm]) == graph(setup["measured"]["copy"][arm])
        if name == "burst":
            for arm in BASE:
                assert graph(d[arm]*8) == graph(setup["long"][arm])
        return graph(d["old"], False), graph(d["new"], False)
    if name == "fw_dispatch":
        assert setup["same_address"]
        d = setup["traces"]
        assert graph(d["new"]) == graph(d["twin"])
        if meta["pr"] == 78409:
            forced = "multi" if meta["multiblock"] else "single"
            assert graph(d["new"]) == graph(d[forced])
        elif meta["pr"] == 78321:
            assert graph(d["bypass"]) == graph(d["old"])
        else:
            assert meta["pr"] == 38602
            assert len({graph(d[a])[0][1] for a in d if a not in ("old","aa")}) == 1
        return setup["digest"]
    assert name == "geometry" and setup["same_output"]
    d = setup["traces"]["cold"]
    assert graph(d["new"]) == graph(d["twin"])
    assert graph(d["twin"], False) == graph(d["grid"], False)
    for arm in times["eight"]["samples"]:
        assert graph(d[arm]*8) == graph(setup["traces"]["eight"][arm])
    return setup["matched"]


def logs(name):
    count, nfiles, phases = RELEASE[name]
    paths = sorted((RAW/name).glob("*.jsonl.gz"))
    assert len(paths) == nfiles, (name,len(paths),nfiles)
    gridname = name if name in ("geometry","fw_dispatch") else "framework"
    grid = {key(q):q for q in table(gridname+"_grid",HERE)}
    if name in ("burst","properties"):
        grid = {k:q for k,q in grid.items() if k[0] not in (43226,46535,65711)}
    assert len(grid)==count
    cases = defaultdict(dict)
    numerically_equal = set()
    for path in paths:
        with gzip.open(path,"rt",encoding="utf-8") as f:
            h,run,*stream,complete,done = [json.loads(line) for line in f]
        assert h["kind"]=="env" and h["gpu"]=="NVIDIA A100-SXM4-40GB"
        ENVIRONMENTS.add((h["gpu"],h["driver"],h["nvcc"],h["cuda"],h["python"]))
        assert complete["kind"]=="complete" and done["kind"]=="done"
        r = run["run"]
        assert r in range(3) and not run["smoke"] and path.name.endswith(f"-{r}.jsonl.gz")
        for t in [h,*stream,done]:
            if "hw" in t:
                v=t["hw"]
                assert (v["other"],v["sm"],v["mem"])==(0,1215,1215), (path,v)
        for pos,(ident,records) in enumerate(groupby(stream,key)):
            bag=list(records)
            q=bag[0]["params"]
            assert all(t["pos"]==pos and t["run"]==r for t in bag)
            assert bag[0]["kind"]=="case" and ident==key(q) and r not in cases[ident]
            assert {k:str(v) for k,v in q.items()}==grid[ident], (name,ident)
            if bag[-1]["kind"]=="invalid":
                assert name=="framework" and not any(t["kind"]=="time" for t in bag)
                cases[ident][r]=None
                continue
            assert bag[-1]["kind"]=="finish" and bag[-1].get("valid",True)
            checks=[t for t in bag if t["kind"]=="check"]
            assert len(checks)>len(phases)
            for c in checks:
                if name=="geometry":
                    assert c["safe"] and all(c["exact"].values())
                else:
                    assert c["valid"] and c["intact"] and c.get("guards",True)
                    assert all(v["valid"] for v in c["quality"].values())
                    if not all(c.get("duplicate_equal",{}).values()):
                        numerically_equal.add(ident)
                    assert c.get("twin",True) and c.get("aa",True)
            setup,=[t for t in bag if t["kind"]=="setup"]
            times={t["phase"]:t for t in bag if t["kind"]=="time"}
            assert set(times)==set(phases)
            values={}
            for tag,t in times.items():
                samples=t["samples"]
                repeat=8 if tag=="eight" else 1
                assert t.get("calls",1)==repeat and t["inner"]==1
                assert t["prep"]==("repeat" if tag in ("eight","repeat") else "evict")
                assert len(t["order"])==31 and all(sorted(v)==sorted(samples) for v in t["order"])
                assert all(len(x)==31 and all(isfinite(v) and v>0 for v in x) for x in samples.values())
                values[tag]={k:[v/repeat for v in x] for k,x in samples.items()}
            path_signature=launches(name,setup,q,times)
            cases[ident][r]=Row(q=q,samples=values,trace=path_signature,seed=bag[0]["input_seed"],
                                setup=setup["elapsed"],price={tag:t["wall_s"] for tag,t in times.items()},
                                calls=setup.get("calls"))
    assert cases.keys()==grid.keys() and all(v.keys()=={0,1,2} for v in cases.values())
    if name in ("framework","burst","properties"):
        assert Counter(p for p,j in numerically_equal) == {39596:32}, name
    return {k:tuple(d[r] for r in range(3)) for k,d in cases.items() if all(d.values())}


def contrast(runs, tag, baseline, arm, rank):
    ratios=[]
    differences=[]
    for case in runs:
        u,v=map(case.samples[tag].__getitem__,(baseline,arm))
        ratios.append(sorted(y/x for x,y in zip(u,v,strict=True)))
        differences.append(sorted(y-x for x,y in zip(u,v,strict=True)))
    return Row(screen=ratios[0][15],med=tuple(x[15] for x in ratios),
               delta=tuple(x[15] for x in differences),
               lo=min(x[rank-1] for x in ratios[1:]),hi=max(x[-rank] for x in ratios[1:]),
               floor=min(x[rank-1] for x in differences[1:]))


def status(runs,tag,arm="new",rank=11,prefix=""):
    refs=[contrast(runs,tag,prefix+base,prefix+arm,rank) for base in ("old","aa")]
    check=contrast(runs,tag,prefix+"old",prefix+"aa",rank)
    stable=all(1/1.05<=x<=1.05 or abs(y)<2 for x,y in zip(check.med[1:],check.delta[1:]))
    lo,hi=min(x.lo for x in refs),max(x.hi for x in refs)
    return Row(x=refs[0],stable=stable,lo=lo,hi=hi,floor=min(x.floor for x in refs),
               harm=stable and lo>1.2,gain=stable and hi<1/1.1,alarm=refs[0].screen>1.2)


def index_trials(name, cases, phase):
    decisions={}
    for ident,runs in cases.items():
        a=status(runs,phase)
        b=status(runs,phase,rank=order(FAMILIES[name]))
        # The main flag uses the first parent. The stricter label uses both.
        decisions[ident]=Row(ratio=a.x.med,alarm=a.alarm,harm=a.x.lo>1.2,lower=a.x.lo,
                             gain=a.x.hi<1/1.1,robust=b.harm and b.floor>2 and a.harm)
    done=set()
    for q in table(name+"_inputs"):
        if q["phase"]!=phase:
            continue
        i=key(q)
        assert int(q["valid"])==(i in decisions)
        if i not in decisions:
            continue
        a=decisions[i]
        for r in range(3):
            value=a.ratio[r]
            if name=="framework" and (q["public"]!="0" or q["dev"]=="1") and abs(value-10/11)<1.e-12:
                w=cases[i][r].samples[phase]
                value=sorted(round(1e6*b)/round(1e6*d) for b,d in zip(w["new"],w["old"]))[15]
                assert value==10/11
            assert float(q["ratio"+str(r)])==value
        assert a.lower==float(q["lower"])
        assert tuple(int(q[t]) for t in ("alarm","harmed","gain","robust"))==(a.alarm,a.harm,a.gain,a.robust)
        assert i not in done
        done.add(i)
    assert done==decisions.keys()
    return decisions


def admitted(x):
    return x<=10/11


def author_panel(cases, measurements):
    digits=table("fw_public_numbers", HERE)
    values={(int(q["pr"]),int(q["public"])):Fraction(q["old"])/Fraction(q["new"]) for q in digits}
    assert len(values)==len(digits)==90
    rows=table("framework_grid",HERE)
    matched=defaultdict(list)
    for q in rows:
        p,i=key(q)
        label=p,int(q["public"])
        if label in values:
            matched[p].append(((p,i),values[label]))
    assert sum(map(len,matched.values()))==90 and len(matched)==11
    good={}
    for p, tests in matched.items():
        ids=[t[0] for t in tests]+[(p,j) for j in range(1,17)]
        if all(i in cases for i in ids):
            good[p]=all(speed>=Fraction(11,10) and admitted(measurements[ident].ratio[0])
                        for ident,speed in tests)
    assert len(good)==10
    passed={p for p,ok in good.items() if ok}
    assert sum(len(matched[p]) for p in passed)==47
    return passed


def losses(accepted,scores):
    return {(p,j) for p in accepted for j in range(1,17) if scores[p,j].harm}


def all_gates(name, cases, phase, locked=None, original=None):
    scores=index_trials(name,cases,phase)
    eligible={p for p,_ in cases if all((p,j) in cases for j in range(17))}
    passed={p for p in eligible if admitted(scores[p,0].ratio[0])}
    assert len(eligible)==37
    public=author_panel(cases,scores)
    assert public=={32396,38602,40941,51131,77098,78409}
    assert {p for p,j in losses(public,scores)}=={38602,40941,78409}
    if locked is None:
        locked=passed
    all_losses=losses(locked,scores)
    harmed={p for p,j in all_losses}
    if original is None:
        original=all_losses
    assert len(locked)==22
    if name=="framework":
        assert len(harmed)==8 and len(all_losses)==24
        assert harmed=={6869,31821,38602,40941,72225,72623,78321,78409}
    print(f"{phase:7s} accepted {len(passed)}/37, fixed 22 with losses {len(harmed)}, "
          f"held losses {len(all_losses)}/352, at the same input {len(original & all_losses)}/24, public 3/6")
    return passed,all_losses,scores


def pick_order(cases,p,policy):
    if policy!="observed":
        ids=sorted(range(1,17),key=lambda i:cases[p,i][0].q[policy])
        assert [cases[p,i][0].q[policy] for i in ids]==list(range(1,17))
        return ids
    # In alternating-size order, first cover novel pairs of actual launch signatures.
    visited={cases[p,0][0].trace}
    front,back=[],[]
    for i in pick_order(cases,p,"extremes"):
        x=cases[p,i][0].trace
        (back if x in visited else front).append(i)
        visited.add(x)
    return front+back


def timing_distribution(alarm,harm,price):
    """All random orders. Enumerate silent prefixes by their subsets, then the first alert."""
    if not any(alarm):
        return []
    quiet=[i for i in range(16) if not alarm[i]]
    candidates=[i for i in range(16) if alarm[i] and harm[i]]
    if not candidates:
        return []
    subsets=[(0,0.)]
    for i in quiet:
        subsets += [(k+1,seen+price[i]) for k,seen in subsets]
    weights=[1/comb(16,j)/(16-j) for j in range(16)]
    return [(cost+price[i],weights[j]) for j,cost in subsets for i in candidates]


def budget(cases,scores,locked):
    from math import fsum
    strategies={(int(t["pr"]),t["policy"],int(t["budget"])):t for t in table("framework_strategy") if t["phase"]=="graph"}
    times={(int(t["pr"]),t["policy"],float(t["limit"])):t for t in table("fw_budget_times") if int(t["locked"])}
    limits=sorted({k[2] for k in times})
    summary=defaultdict(float)
    for p in sorted(locked):
        samples=[cases[p,i][0] for i in range(1,17)]
        alarm=[scores[p,i].alarm for i in range(1,17)]
        harm=[scores[p,i].harm for i in range(1,17)]
        prices=[x.price["graph"]+x.setup for x in samples]
        distribution=timing_distribution(alarm,harm,prices)
        for policy in ("minimum","maximum","extremes","path","boundary","observed","uniform"):
            clock=0.
            stop=None
            valid=False
            if policy!="uniform":
                if policy=="observed":
                    clock=fsum(x.setup for x in samples)
                for j,idx in enumerate(pick_order(cases,p,policy),1):
                    i=idx-1
                    clock+=samples[i].price["graph"] if policy=="observed" else prices[i]
                    if alarm[i]:
                        stop=j
                        valid=harm[i]
                        break
            for k in (1,2,3,5,8,16):
                if policy=="uniform":
                    # Given any alert, each alert has the same chance of being first.
                    seen=1-Fraction(comb(16-sum(alarm),k),comb(16,k))
                    value=float(seen*sum(a and b for a,b in zip(alarm,harm))/max(1,sum(alarm)))
                else:
                    value=int(valid and stop is not None and stop<=k)
                recorded=float(strategies[p,policy,k]["located"])
                assert isclose(value,recorded,abs_tol=1e-11), (p,policy,k,value,recorded)
                if k==2:
                    summary[policy,"two"]+=value
            for cap in limits:
                value=(fsum(w for s,w in distribution if s<=cap) if policy=="uniform"
                       else int(valid and clock<=cap))
                recorded=float(times[p,policy,cap]["located"])
                assert isclose(value,recorded,abs_tol=1e-11),(p,policy,cap,value,recorded)
                if cap==.1:
                    summary[policy,"time"]+=value
    for policy in ("observed","extremes","uniform"):
        print(f"First confirmed alarm {policy:8s}, two tests {summary[policy,'two']:.4f}/8, "
              f"100 ms {summary[policy,'time']:.4f}/8")
    assert tuple(summary[k,c] for k in ("observed","extremes") for c in ("two","time"))==(6,2,5,5)


def lookup(scores):
    raw=logs("properties")
    counts=Counter()
    derived={key(x):x for x in table("properties_escapes")}
    assert raw.keys()==derived.keys()
    for i,runs in raw.items():
        calls=runs[0].calls
        assert all(t.calls==calls for t in runs)
        group="more" if calls["new"]>calls["old"] else ("none" if not any(calls.values()) else "other")
        counts[group,"total"]+=1
        for kind,rank in (("resolved",11),("strict_resolved",order(FAMILIES["properties"]))):
            a=status(runs,"direct",prefix="lookup_",rank=rank)
            b=status(runs,"direct",prefix="copy_",rank=rank)
            c=contrast(runs,"direct","copy_new","lookup_new",rank)
            change=a.harm and b.stable and b.hi<1.20 and c.lo>1.10 and c.floor>2
            assert int(derived[i][kind])==change
            if change and group=="more":
                assert not scores[i].harm
            counts[group,kind]+=change
    assert [counts["more",k] for k in ("resolved","strict_resolved","total")]==[63,39,113]
    assert counts["none","total"]==584 and not counts["none","resolved"]
    print("Query replacement resolved 63/113 increased-query inputs, 39 under simultaneous bounds, 0/584 no-query controls")


def treatment(runs, phase, arm, rank):
    a=status(runs,phase,rank=rank)
    b=status(runs,phase,"twin",rank)
    c=status(runs,phase,arm,rank)
    active=a.harm and b.harm
    vs_control=contrast(runs,phase,"twin",arm,rank)
    return dict(at_risk=active,rescue=active and c.hi<1.2 and vs_control.hi<1/1.1,
                new_losses=c.harm and not b.harm)


def indexing():
    raw=logs("geometry")
    computed={}
    tallies=Counter()
    matched=defaultdict(list)
    for i,runs in raw.items():
        q=runs[0].q
        panel=q["panel"]
        if panel=="common":
            group=tuple(q[k] for k in ("t","k","dist","inner"))
            matched[group].append(runs)
        for phase in RELEASE["geometry"][2]:
            for arm in ("grid","plan","scalar","previous","unit","both"):
                if arm not in runs[0].samples[phase]:
                    continue
                row={}
                for mark,rank in (("",11),("strict_",order(FAMILIES["geometry"]))):
                    stats=treatment(runs,phase,arm,rank)
                    for k,v in stats.items():
                        row[mark+k]=int(v)
                        tallies[phase,panel,arm,mark+k]+=v
                computed[i,phase,arm]=row
    for x in table("geometry_effects"):
        if x["policy"] in ("twin","conditional"):
            continue
        for k,v in computed.pop((key(x),x["phase"],x["policy"])).items():
            assert v==int(x[k])
    assert not computed
    assert len(matched)==226
    for group in matched.values():
        assert len(group)==3
        for r in range(3):
            assert group[0][r].trace==group[1][r].trace==group[2][r].trace
    for panel,expected in (("earlier",(12,12)),("common",(435,436))):
        assert tuple(tallies["cold",panel,"grid",f] for f in ("rescue","at_risk"))==expected
        assert not tallies["cold",panel,"scalar","rescue"]
    assert tuple(tallies["cold","common","grid",f] for f in ("strict_rescue","strict_at_risk"))==(341,352)
    print("Grid-only rescues 12/12 earlier and 435/436 new, simultaneous 341/352. Identical value/index/output digests on 226 triples")


def branches():
    raw=logs("fw_dispatch")
    effects={}
    tallies=Counter()
    for i,runs in raw.items():
        pr=i[0]
        q=runs[0].q
        alt="single" if q["multiblock"] else "multi"
        for phase in RELEASE["fw_dispatch"][2]:
            for policy in (("focal","x4wide") if pr==38602 else ("focal",)):
                arm={38602:"x4",78321:"bypass",78409:alt}[pr] if policy=="focal" else policy
                row={}
                for mark,rank in (("",11),("strict_",order(FAMILIES["fw_dispatch"]))):
                    for k,v in treatment(runs,phase,arm,rank).items():
                        row[mark+k]=int(v)
                        tallies[pr,phase,arm if pr!=78409 else "opposite",mark+k]+=v
                effects[i,phase,policy]=row
    for x in table("fw_dispatch_effects"):
        if x["policy"] in ("focal","x4wide"):
            for k,v in effects.pop((key(x),x["phase"],x["policy"])).items():
                assert v==int(x[k])
    assert not effects
    for pr,arm,expected in ((38602,"x4",(0,16)),(38602,"x4wide",(16,16)),
                            (78321,"bypass",(90,90)),(78409,"opposite",(4,83))):
        a,b=[tallies[pr,"cold",arm,k] for k in ("rescue","at_risk")]
        assert (a,b)==expected
        print(f"#{pr} {arm}, rescues {a}/{b}, additional regressions {tallies[pr,'cold',arm,'new_losses']}")
    grouped=defaultdict(list)
    for (pr,_),runs in raw.items():
        if pr==78409:
            grouped[runs[0].q["m"],runs[0].q["n"]].append(runs)
    assert len(grouped)==61
    for g in grouped.values():
        assert all(len({runs[r].trace for runs in g})==1 for r in range(3))
    for phase,total in (("cold",34),("repeat",41)):
        mixed=0
        for g in grouped.values():
            flags=[status(runs,phase) for runs in g]
            mixed+=any(t.gain for t in flags) and any(t.harm for t in flags)
        assert mixed==total
        print(f"Fixed inputs, vary k. {phase} reversals {mixed}/61")


def main():
    if not __debug__:
        raise RuntimeError("Use an interpreter with assertions enabled")
    assert bootstrap(31)==11
    print("31 paired observations. Bootstrap ranks 11 and 21. Simultaneous lower ranks",
          {k:order(v) for k,v in FAMILIES.items()})
    records=table("framework_records",HERE)
    hist=table("framework_frame",HERE)
    assert len(hist)==114 and len(records)==50
    attempted=[q for q in hist if q["action"]=="attempt"]
    assert len(attempted)==40
    for q in attempted:
        z,=[t for t in records if t["url"]==q["url"]]
        assert z["parent"]==q["old"] and z["landing"]==q["new"] and z["pr"]==q["pr"]
    assert all(int(t["api_merged"]) for t in records)
    raw=logs("framework")
    assert len(raw)==895 and {int(t["pr"]) for t in attempted}=={p for p,i in raw}
    locked,orig,scores=all_gates("framework",raw,"graph")
    direct=index_trials("framework",raw,"direct")
    direct_edge,=[q for q in table("framework_changes")
                  if q["phase"]=="direct" and q["pr"]=="29404"]
    assert direct_edge["primary"]==direct_edge["repeated"]=="1" and direct_edge["harm"]=="0"
    assert all(float(direct_edge["worst"+str(r)])==10/11 and direct_edge["passed"+str(r)]=="1"
               for r in range(3))
    assert not losses({29404},direct)
    budget(raw,scores,locked)
    extra=logs("burst")
    for tag in RELEASE["burst"][2]:
        all_gates("burst",extra,tag,locked,orig)
    lookup(scores)
    indexing()
    branches()
    assert len(ENVIRONMENTS)==1
    print("OK. Checked",sum(n for _,n,_ in RELEASE.values()),"raw files, one GPU and toolchain configuration")


if __name__=="__main__":
    main()
