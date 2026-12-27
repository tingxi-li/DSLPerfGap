"""Independent timing reconstruction for consumers of historical framework changes.

Only the Python standard library is used. Numerical checks are taken from
the observations. This cannot independently verify the checkpoint or kernel
source. The separate offline verifier checks source provenance and capture.
"""
from argparse import ArgumentParser
from hashlib import sha256
from fractions import Fraction
from struct import pack
from collections import Counter,defaultdict
import csv
import gzip
import json
from math import comb,isclose,isfinite
from pathlib import Path
from statistics import mean,median

ROOT=Path(__file__).resolve().parent/"results"


def batches(part,n):
    files=sorted((ROOT/part).glob("*.jsonl.gz"))
    assert len(files)==n,(part,len(files))
    seen=set()
    for path in files:
        with gzip.open(path,"rt") as f:
            it=(json.loads(t) for t in f)
            env,h=next(it),next(it)
            assert env["kind"]=="env" and h["kind"]==("panel" if part in ("tail_order","topk_switch","pd_rank") else "model") and not h["smoke"]
            model=h.get("model",h.get("key",str(h.get("pr"))))
            p=model,h["run"]
            assert p not in seen
            seen.add(p)
            assert h["run"] in (0,1,2) and path.name=="%s-%d.jsonl.gz"%p
            def clean():
                complete=done=False
                for t in it:
                    assert not done
                    if complete:
                        assert t["kind"]=="done"
                        done=True
                    elif t["kind"]=="complete":
                        complete=True
                    else:
                        yield t
                assert complete and done
            body=clean()
            yield *p,body
            assert not list(body)
    assert len(set(t[0] for t in seen))*3==n


def check(table,records,index):
    n=len(records)
    with (ROOT/"tables"/(table+".csv")).open(newline="") as f:
        for v in csv.DictReader(f):
            key=tuple(v[i] for i in index.split())
            item=records.pop(key)
            for k,x in item.items():
                if type(x) in (str,int):
                    assert v[k]==str(x),(key,k,x,v[k])
                else:
                    assert isclose(float(v[k]),x,rel_tol=1e-11,abs_tol=1e-11),(key,k,x,v[k])
    assert not records
    print(table,n,"reproduced")


def rank(n,factor):
    # lower cumulative binomial tail at familywise error .05
    return sum(20*factor*sum(comb(n,j) for j in range(i+1))<=2**n for i in range(n))


def pair(a,b):
    return sorted(float(y/x) for x,y in zip(a,b,strict=True)),sorted(y-x for x,y in zip(a,b,strict=True))


def coherent(t):
    ratios,gaps=pair(t["old"],t["aa"])
    return 1/1.05<=median(ratios)<=1.05 or abs(median(gaps))<2


def values(t,n):
    assert t["kind"]=="time" and t["inner"]==1
    q=t["samples"]
    assert len(t["order"])==n and all(sorted(r)==sorted(q) for r in t["order"])
    assert all(len(v)==n and all(isfinite(x) and x>0 for x in v) for v in q.values())
    return q


def result(q,new,k):
    assert set(q)=={0,1,2}
    confirmed=[pair(q[i][old],q[i][new]) for i in (1,2) for old in ("old","aa")]
    stable=int(all(coherent(q[i]) for i in (1,2)))
    lo=min(x[10] for x,d in confirmed)
    hi=max(x[-11] for x,d in confirmed)
    delta=min(d[10] for x,d in confirmed)
    strict=min(x[k-1] for x,d in confirmed)
    severe=max(x[-k] for x,d in confirmed)
    ratios=[median(pair(q[i]["old"],q[i][new])[0]) for i in (0,1,2)]
    return dict(lo=lo,hi=hi,delta_lo=delta,ratio0=ratios[0],stable=stable),ratios,strict,severe


def local():
    data=defaultdict(dict)
    sites={}
    for m,r,body in batches("bias_local",48):
        for t in body:
            if t["kind"]=="site":
                pos=m,t["dtype"],str(t["site"])
                assert sites.setdefault(pos,t["hashes"])==t["hashes"]
            if t["kind"]!="time":
                continue
            key=(*pos,t["phase"])
            q=values(t,31)
            assert t["model"]==m and t["run"]==r and t["calls"]==(1 if t["phase"]=="cold" else 8)
            assert r not in data[key] and set(q)=={"old","aa","new","grid"}
            data[key][r]={a:[x/t["calls"] for x in v] for a,v in q.items()}
    family=264*2*2*2*2*2*3
    assert len(data)==1056 and len(sites)==528
    results={}
    for key,q in data.items():
        for arm in ("new","grid"):
            row,ratios,lo,_=result(q,arm,rank(31,family))
            s=row["stable"]
            row.update(ratio=median(ratios),harm=int(s and row["lo"]>1.2),gain=int(s and row["hi"]<1/1.1),
                       adjusted=int(s and lo>1.2),alarm=int(ratios[0]>1.2),strict_lo=lo,
                       harm2=int(s and row["lo"]>1.2 and row["delta_lo"]>2))
            results[*key,arm]=row
    check("bias_local_cases",results,"model dtype site phase arm")


def model_class(low,high,ok,n):
    if not ok:
        return "unstable"
    if low>n:
        return "loss"
    if high<-n:
        return "gain"
    return "bounded" if low>-n and high<n else "unresolved"


def paired_groups(requests,arm,base):
    assert len(requests)==9 and set(requests)==set(range(9))
    obs=[pair(t[base],t[arm]) for t in requests.values()]
    return sorted(median(q) for q,_ in obs),sorted(median(d) for _,d in obs)


def batch_contrasts(groups,signatures):
    """Read single-image and 16-image inputs in the same request order."""
    sites={}
    time={}
    for m,r,body in batches("bias_local",48):
        for t in body:
            if t["kind"]=="site":
                dt,i=t["dtype"],t["site"]
                key=m,dt,i
                shape=tuple(t["call"][a] for a in ("axis","m","n","k","inner"))
                assert sites.setdefault(key,shape)==shape
                assert t["hashes"]==signatures[m,dt][i]
            if t["kind"]=="time" and r==0:
                q=values(t,31)
                increments=pair(q["old"],q["new"])[1]
                time[m,dt,i,t["phase"]]=median(increments)/t["calls"]
    assert len(time)==1056
    compared={}
    requests={}
    scores={}
    for m,dt in sorted(signatures):
        if m in ("g09n","g09p"):
            continue
        k=len(signatures[m,dt])
        plans={}
        for ph in ("cold","eight"):
            ds=[time[m,dt,i,ph] for i in range(k)]
            first={}
            estimates=[first.setdefault(sites[m,dt,i],ds[i]) for i in range(k)]
            plans["first",ph]=k*ds[0],1
            plans["shape",ph]=sum(estimates),len(first)
            plans["all",ph]=sum(ds),k
        for panel in ("scope","choice"):
            key=m,dt,panel
            result={}
            windows={}
            truth={}
            parent={}
            for b in ("1","16"):
                frames=[groups[m,dt,b,panel,r] for r in range(3)]
                drift=max(abs(100*(median(paired_groups(t,"aa","old")[0])-1)) for t in frames[1:])
                parent[b]=median(median(row["old"]) for row in frames[0].values())
                for ref in ("old","aa"):
                    for r,t in enumerate(frames):
                        pairs=[pair(t[i][ref],t[i]["new"]) for i in range(9)]
                        windows[b,ref,r]=([100*(median(a)-1) for a,_ in pairs],[median(d) for _,d in pairs])
                observations=[sorted(windows[b,j,r][0]) for j in ("old","aa") for r in (1,2)]
                d=dict(drift=drift,stable=int(drift<1),lo=min(s[1] for s in observations),
                       hi=max(s[7] for s in observations),old0=parent[b],
                       observed0=median(windows[b,"old",0][0]),
                       pct=mean(median(windows[b,"old",r][0]) for r in (1,2)),
                       delta=mean(median(windows[b,"old",r][1]) for r in (1,2)),
                       old_us=mean(median(median(row["old"]) for row in t.values()) for t in frames[1:]))
                for h in (1,2,5):
                    d["label"+str(h)]=model_class(d["lo"],d["hi"],d["stable"],h)
                truth[b]=d
                result.update({f"b{b}_{label}":v for label,v in d.items()})
            result["stable"]=int(all(v["stable"] for v in truth.values()))
            for h in (1,2,5):
                label={v[f"label{h}"] for v in truth.values()}
                result["minimum"+str(h)]=int("loss" in label and bool({"gain","bounded"}&label))
            for pos,name in enumerate(("pp","us")):
                vals=[]
                for ref in ("old","aa"):
                    for r in (1,2):
                        a,b=[windows[batch,ref,r][pos] for batch in ("1","16")]
                        u=sorted(x-y for x,y in zip(a,b,strict=True))
                        vals.append(u)
                        requests.setdefault((*key,ref,str(r)),{}).update(
                            {name+"_med":u[4],name+"_lo":u[1],name+"_hi":u[7]})
                lo=min(x[1] for x in vals)
                hi=max(x[7] for x in vals)
                result[name+"_lo"]=lo
                result[name+"_hi"]=hi
                result[name+"_med"]=mean(x[4] for x in vals[:2])
                result[name+"_direction"]=("unstable" if not result["stable"] else "lower" if hi<0
                                           else "higher" if lo>0 else "unresolved")
            compared[key]=result
            for b,d in truth.items():
                observed=d["pct"]
                estimates={("zero","none","none"):(0.0,0),("observed","none","paired"):(d["observed0"],0)}
                for spec,(value,count) in plans.items():
                    for name,price in (("fixed",parent["1"]),("batch",parent[b])):
                        estimates[*spec,name]=100*value/price,count
                for variant,(prediction,count) in estimates.items():
                    scores[*key,b,*variant]=dict(actual=observed,prediction=prediction,sites=count,
                        error=prediction-observed,stable=d["stable"],
                        **{f"label{x}":d[f"label{x}"] for x in (1,2,5)})
    assert len(compared)==56 and len(requests)==224 and len(scores)==1568
    aggregated={}
    policy=defaultdict(list)
    for (_,_,p,b,method,mode,normalizer),fields in scores.items():
        policy[p,method,mode,normalizer].append((b,fields))
    for k,observations in policy.items():
        for h in (1,2,5):
            totals=Counter(dict(hit=0,miss=0,false=0,unresolved=0,harm=0,alerts=0,determinate=0))
            errors=[]
            for b,d in observations:
                state=d["label"+str(h)]
                bad=state=="loss"
                known=bad or state in ("bounded","gain")
                alert=d["prediction"]>h
                totals.update(harm=bad,determinate=known,alerts=alert,hit=bad and alert,
                              miss=bad and not alert,false=alert and known and not bad,
                              unresolved=not known and alert,tests=d["sites"] if b=="1" else 0)
                if d["stable"]:
                    errors.append(abs(d["error"]))
            totals.update(n=len(observations),errors=totals["miss"]+totals["false"],
                          stable=len(errors),mae=mean(errors),blind=int(k[-1] in ("none","fixed")),
                          minimum=sum(t["minimum"+str(h)] for (_,_,p),t in compared.items() if p==k[0]))
            aggregated[*k,str(h)]=totals
    check("bias_batch_pairs",compared,"model dtype panel")
    check("bias_batch_contrasts",requests,"model dtype panel base run")
    check("bias_batch_forecasts",scores,"model dtype panel batch method phase denom")
    check("bias_batch_policy",aggregated,"panel method phase denom margin")


def full():
    signatures={}
    identities={}
    panels={"scope":{"native","first","rest","grid"},"choice":{"narrow","screen","frequent","positive"}}
    groups=defaultdict(dict)
    checks={}
    for m,r,body in batches("bias_full",48):
        seen=Counter()
        for t in body:
            if t["kind"]=="direct":
                assert t["exact"] and t["final"]
            if t["kind"]=="setting":
                group=m,t["dtype"]
                assert signatures.setdefault(group,t["hashes"])==t["hashes"]
                assert t["warm"]==(0 if m in ("g09p","g09n") else len(t["hashes"]))
            if t["kind"]=="input":
                assert t["constant"] and len(t["ids"])==int(t["batch"])
                first=r,t["request"]
                assert identities.setdefault(first,t["ids"][0])==t["ids"][0]
            if t["kind"] not in ("time","check"):
                continue
            dt,b,p,d=t["dtype"],str(t["batch"]),t["panel"],t["request"]
            names=panels[p]|{"old","aa","new"}
            if t["kind"]=="check":
                assert set(t["equal"])==set(t["top"])==names and all(t["equal"].values())
                assert set(t["top"].values())=={int(b)}
                key=m,r,dt,b,d
                assert checks.setdefault(key,t["reference"])==t["reference"]
                seen[p,dt,b,d,t["stage"]]+=1
                continue
            q=values(t,21)
            assert set(q)==names and t["phase"]=="full"
            item=groups[m,dt,b,p,r]
            assert d not in item
            item[d]=q
        assert len(seen)==8*9*2 and set(seen.values())=={1}
    assert len(checks)==16*2*2*3*9 and len(groups)==384
    final={}
    for m,dt,b,p in {k[:4] for k in groups}:
        def order(a,z,r):
            x,y=paired_groups(groups[m,dt,b,p,r],a,z)
            return [100*(v-1) for v in x],y
        drift=max(abs(median(order("aa","old",r)[0])) for r in (1,2))
        for a in panels[p]|({"new"} if p=="scope" else set()):
            for z in (("old","new") if a in {"grid",*panels["choice"]} else ("old",)):
                refs=(z,"aa") if z=="old" else (z,)
                pairs=[order(a,ref,r) for ref in refs for r in (1,2)]
                lo=min(x[1] for x,_ in pairs)
                hi=max(x[-2] for x,_ in pairs)
                item=dict(panel=p,drift=drift,stable=int(drift<1),lo=lo,hi=hi,
                          pct=mean(median(x) for x,_ in pairs[:2]),delta=mean(median(y) for _,y in pairs[:2]))
                for n in (1,2,5):
                    item["label"+str(n)]=model_class(lo,hi,drift<1,n)
                final[m,dt,b,a,z]=item
    assert len(final)==64*14
    check("bias_full_summary",final,"model dtype batch arm base")
    batch_contrasts(groups,signatures)


def op_label(lo,hi,ok):
    if not ok:
        return "unstable"
    return "loss" if lo>1.2 else "gain" if hi<1/1.1 else "unresolved"


def lm_events():
    data=defaultdict(dict)
    valid=defaultdict(dict)
    for m,r,body in batches("warper",15):
        current=None
        for t in body:
            if t["kind"]=="case":
                assert current is None
                current=m,t["context"],str(t["k"])
                keys=["40941","45312"]+([] if t["k"]==1 else ["78409"])
                arms={p+"_"+code for p in keys for code in ("old","new","aa")}|{"40941_set","native"}
                assert set(t["arms"])==arms
                good=True
            if t["kind"]=="check":
                good &= set(t["arms"])==arms and all(v["valid"] for v in t["arms"].values())
            if t["kind"]=="capture":
                good &= all(v["valid"] for v in t["checks"].values())
            if t["kind"]=="time":
                assert current==(m,t["context"],str(t["k"]))
                row=values(t,15)
                assert set(row)==arms
                group=data[*current,r,t["phase"]]
                assert t["doc"] not in group
                group[t["doc"]]=row
            if t["kind"]=="finish":
                assert r not in valid[current] and bool(good)==bool(t["valid"])
                valid[current][r]=good
                current=None
        assert current is None
    assert len(valid)==120
    for key,runs in valid.items():
        assert set(runs)=={0,1,2}
        if not all(runs.values()):
            continue
        for phase in ("op","filter","model"):
            for p in ("40941","45312","78409"):
                if p=="78409" and key[2]=="1":
                    continue
                def metrics(a,b):
                    return [paired_groups(data[*key,r,phase],p+"_"+a,p+"_"+b) for r in (1,2)]
                controls=metrics("aa","old")
                drift=max(abs(median(x)-1) for x,_ in controls)
                ok=(drift<.01 if phase=="model" else
                    all(1/1.05<=median(x)<=1.05 or abs(median(y))<2 for x,y in controls))
                for a,b in ([("new","old"),("set","old"),("set","new")] if p=="40941" else [("new","old")]):
                    tests=metrics(a,b)+(metrics(a,"aa") if b=="old" else [])
                    mean_effect=mean(median(x) for x,_ in tests[:2])
                    item=dict(aa_pct=drift*100,ratio=mean_effect,delta=mean(median(y) for _,y in tests[:2]),stable=int(ok))
                    for prefix,j in (("",1),("all_",0)):
                        lo=min(x[j] for x,_ in tests)
                        hi=max(x[-j-1] for x,_ in tests)
                        slow=min(y[j] for _,y in tests)
                        fast=max(y[-j-1] for _,y in tests)
                        if phase=="model":
                            for n in (1,2,5):
                                item[prefix+"margin"+str(n)]=model_class((lo-1)*100,(hi-1)*100,ok,n)
                            state=item[prefix+"margin1"]
                        else:
                            state=op_label(lo,hi,ok)
                        props=dict(label=state,lo=lo,hi=hi,loss2=int(state=="loss" and slow>2),
                                   gain2=int(state=="gain" and fast < -2))
                        item.update({prefix+k:v for k,v in props.items()})
                    yield (*key,p,phase,a,b),item


def lm():
    check("warper_decisions",dict(lm_events()),"model context k pr phase arm base")


def between(real,control,target,margins=(),exact_edge=False):
    """Check the order of paired block effects, with two independent references."""
    if len(real)!=3 or len(control)!=3:
        assert margins
        return dict(valid=0,stable=0,**{k+str(m):"invalid" for k in ("label","strict") for m in margins})
    limits=[x for m in margins for x in (1+m/100,100/(100+m))]
    good=all(coherent(q[i]) for q in (real,control) for i in (1,2))
    def effects(i,arm):
        out=[]
        for j in range(31):
            def ratio(key):
                return real[i][key][j]/control[i][key][j]
            val=ratio("new")/ratio(arm) if target=="change" else ratio(arm)
            if exact_edge and any(abs(val-w)<1e-12 for w in limits):
                def exact(name):
                    return Fraction(str(real[i][name][j]))/Fraction(str(control[i][name][j]))
                val=float(exact("new")/exact(arm) if target=="change" else exact(arm))
            out.append(val)
        return sorted(out)
    refs=("new",) if target=="new" else ("old","aa")
    observations=[effects(i,a) for a in refs for i in (1,2)]
    lo,lower=(min(z[j] for z in observations) for j in (10,2))
    hi,upper=(max(z[-j] for z in observations) for j in (11,3))
    row=dict(ratio=mean(a[15] for a in observations[:2]),ratio0=effects(0,refs[0])[15],
             lo=lo,hi=hi,lower=lower,upper=upper,stable=int(good))
    if margins:
        row["valid"]=1
    for m in margins or [10]:
        limit=1+m/100
        for name,a,b in (("label",lo,hi),("strict",lower,upper)):
            key=name+(str(m) if margins else "")
            row[key]=("unstable" if not good else "higher" if a>limit else "lower" if b<1/limit else
                      "bounded" if 1/limit<a and b<limit else "unresolved")
    return row


def tails():
    orders=("rise","fall","half","mix")
    arms={"old","aa","new"}
    with (ROOT.parent/"tail_order_grid.csv").open(newline="") as src:
        grid={t["index"]:t for t in csv.DictReader(src)}
    assert len(grid)==572 and sum(int(t["core"]) for t in grid.values())==308
    data=defaultdict(dict)
    attempts=defaultdict(dict)
    for p,r,body in batches("tail_order",18):
        current=None
        for t in body:
            i=str(t["index"])
            if t["kind"]=="case":
                assert current is None and grid[i]=={k:str(v) for k,v in t["params"].items()}
                current=i
                n,m,k=(int(grid[i][key]) for key in ("n","m","k"))
                truth=b"".join(pack("<f",v) for v in range(n,n-k,-1))*m
                assert sha256(truth).hexdigest()==t["hashes"]["values"]
                assert len(set(t["hashes"]["x"].values()))==4
                checked=set()
                ok=True
            assert current==i and grid[i]["pr"]==p==str(t["pr"]) and t["run"]==r
            if t["kind"]=="check":
                assert set(t["versions"])==set(orders) and t["stage"] not in checked
                checked.add(t["stage"])
                valid=t["safe"]
                for group in t["versions"].values():
                    assert set(group)==arms
                    valid &= all(all(rec["matches"].values()) and rec["intact"] for rec in group.values())
                assert valid==t["valid"]
                ok &= valid
            if t["kind"]=="time":
                names=values(t,31)
                assert set(names)=={s+"_"+a for s in orders for a in arms}
                assert t["prep"]=={"cold":"evict","repeat":"repeat"}[t["phase"]]
                for s in orders:
                    key=i,t["phase"],s
                    assert r not in data[key]
                    data[key][r]={a:names[s+"_"+a] for a in arms}
            if t["kind"]=="finish":
                assert t["valid"]==ok and r not in attempts[i]
                if ok:
                    assert checked=={"direct","captured","cold","repeat"}
                attempts[i][r]=ok
                current=None
        assert current is None
    assert set(attempts)==set(grid) and rank(31,572*8*23)==3
    versions={}
    paired={}
    for i,history in attempts.items():
        assert set(history)=={0,1,2}
        if not all(history.values()):
            continue
        for phase in ("cold","repeat"):
            for name in orders:
                key=i,phase,name
                v=data[key]
                out,ratios,lower,upper=result(v,"new",3)
                def state(a,b):
                    z=op_label(a,b,out["stable"])
                    return "other" if z=="unresolved" else z
                versions[key]=dict(**out,ratio=mean(ratios[1:]),lower=lower,upper=upper,
                                   label=state(out["lo"],out["hi"]),strict=state(lower,upper))
                if name=="rise":
                    continue
                comp={}
                for target,prefix in (("change",""),("old","old_"),("new","new_")):
                    effect=between(data[i,phase,"rise"],v,target)
                    comp.update({prefix+field:x for field,x in effect.items()})
                comp["flip"]=int({versions[i,phase,"rise"]["label"],versions[key]["label"]}=={"loss","gain"})
                paired[key]=comp
    check("tail_order_variants",versions,"index phase order")
    check("tail_order_order",paired,"index phase baseline")


def vision():
    prs={"layer":[6842,9195,9518,39167,43118,50362,76890,77337,78321],
         "softmax":[3853,4058,4977,29404,30217,31821,38602,46535]}
    with (ROOT.parent/"vtrace_sites.csv").open(newline="") as f:
        sites=list(csv.DictReader(f))
    expected=set()
    for t in sites:
        for p in prs[t["op"]]:
            for b in (1,16):
                for name in ("real","control"):
                    if (b==16 or name=="control") and t["example"]!="1":
                        continue
                    for dtype in ("f16","f32"):
                        expected.add((t["model"],t["site"],str(p),str(b),dtype,name))
    assert len(expected)==15728 and len(sites)==691
    phases=("cold","repeat")
    data=defaultdict(dict)
    by_condition=defaultdict(dict)
    for m,r,body in batches("vtrace",54):
        active=None
        for t in body:
            if t["kind"]=="site":
                hashes=t["hashes"]
                if len(hashes)==2:
                    assert hashes["real"]["parameters"]==hashes["control"]["parameters"]
                    assert hashes["real"]["x"]!=hashes["control"]["x"]
            if t["kind"]=="trial":
                assert active is None
                active=m,str(t["site"]),str(t["pr"]),str(t["batch"]),t["dtype"]
                ok=set()
                assert set(t["reports"])==set(hashes)
                for src,report in t["reports"].items():
                    key=(*active,src)
                    assert key in expected and r not in by_condition[key]
                    by_condition[key][r]=report["status"]
                    if report["status"]=="ready":
                        assert report["intact"] and report["guards"] and report["same"]
                        assert all(report["graph"].values()) and not any(report["attempts"].values())
                        ok.add(src)
            if t["kind"]=="time":
                z=values(t,31)
                assert active and ok and t["phase"] in phases
                assert set(z)=={s+"_"+a for s in ok for a in ("old","new","aa")}
                for src in ok:
                    key=(*active,src,t["phase"])
                    assert r not in data[key]
                    data[key][r]={a:z[src+"_"+a] for a in ("old","new","aa")}
            if t["kind"]=="checked":
                assert set(t["valid"])==ok and all(all(u.values()) for u in t["valid"].values())
            if t["kind"]=="finish":
                assert active
                active=None
        assert active is None
    k=rank(31,len(expected)*2*2*2*3)
    assert k==2
    results={}
    pairs={}
    for entry in expected:
        if entry[-1]!="control":
            continue
        for phase in phases:
            base=(*entry[:-1],"control",phase)
            actual=(*entry[:-1],"real",phase)
            for name in ("old","new","change"):
                pairs[*entry[:-1],phase,name]=between(data[actual],data[base],name,(5,10,20),exact_edge=True)
    assert len(pairs)==2496*2*3
    check("vtrace_pair_estimates",pairs,"model site pr batch dtype phase target")
    for entry in expected:
        history=[by_condition[entry].get(i,"missing") for i in (0,1,2)]
        for phase in phases:
            key=(*entry,phase)
            q=data.pop(key,{})
            assert set(q)=={i for i,state in enumerate(history) if state=="ready"}
            alarm=int(0 in q and median(pair(q[0]["old"],q[0]["new"])[0])>1.2)
            row=dict(phase=phase,reason="|".join(history),alarm=alarm)
            if len(q)==3:
                stats,ratios,lower,upper=result(q,"new",k)
                stable=bool(stats["stable"])
                label=op_label(stats["lo"],stats["hi"],stable)
                strict=op_label(lower,upper,stable)
                row.update(**stats,lower=lower,upper=upper,ratio=mean(ratios[1:]),
                           valid=1,label="other" if label=="unresolved" else label,
                           strict="other" if strict=="unresolved" else strict)
            else:
                row.update(valid=0,stable=0,label="invalid",strict="invalid")
            row["joint"]=int(row["alarm"] and row["label"]=="loss")
            results[key]=row
    assert not data and set(by_condition)<=expected and len(results)==31456
    check("vtrace_cases",results,"model site pr batch dtype input phase")


def as_decimals(t):
    # For the final mechanism probes read the decimal times independently of
    # the production unit conversion. Cast the final ratio only once.
    return {k:[Fraction(str(x)) for x in seq] for k,seq in values(t,31).items()}


def choices():
    """Independent factorial effects and PR decisions from the 18-event blocks."""
    sources=defaultdict(dict)
    labels={}
    terms={}
    recorded=set()
    for name,r,body in batches("topk_switch",3):
        assert name=="45312"
        for t in body:
            if t["kind"]=="case":
                cfg=t["params"]
                n,k=cfg["n"],cfg["k"]
                assert cfg["m"]==1
                width=64 if n==8192 else 256 if n==32768 else 512
                size=1 if k<=9 else 5
                ident=str(n),str(k)
                assert (ident,r) not in recorded
                recorded.add((ident,r))
                bank={}
                controls=[f"b{width}c{size}",f"b256c{size}",f"b{width}c5","b256c5"]
            if t["kind"]=="setup":
                assert t["matched"] and t["identical_arguments"]
                assert t["nodes"]["new"]==t["nodes"][controls[0]]
                assert t["nodes"]["old"]==t["nodes"]["aa"]
                assert len(t["nodes"])==9
                for num in (64,256,512):
                    for count in (1,5):
                        node,=t["nodes"][f"b{num}c{count}"]
                        assert node["block"]==[num,1,1] and node["grid"]==[1,1,1]
                        assert f"TopKIfLi{count}ELi{num}EE" in node["kernel"]
            if t["kind"]=="time":
                vec=as_decimals(t)
                assert len(vec)==18
                bank[t["phase"]]={order:{arm.split("_")[1]:points for arm,points in vec.items()
                                    if arm.split("_")[0]==order} for order in ("rise","fall")}
            if t["kind"]=="finish" and t["valid"]:
                assert set(bank)=={"cold","repeat"}
                for mode,v in bank.items():
                    sources[*ident,mode][r]=controls,v
    assert len(recorded)==144
    assert rank(31,48*2*2*2*40)==4

    for idx,cases in sources.items():
        if len(cases)<3:
            continue
        chosen,block,capacity,both=arms=cases[0][0]
        assert all(v[0]==arms for v in cases.values())
        ok=True
        for run in (1,2):
            for item in cases[run][1].values():
                ok=ok and coherent(item) and coherent(dict(old=item["new"],aa=item[chosen]))
        for direction in ("rise","fall"):
            q={j:cases[j][1][direction] for j in cases}
            for arm in set(q[0])-{"aa","old"}:
                out,ratios,lo,hi=result(q,arm,4)
                x=dict(ratio=mean(ratios[1:]),screen=ratios[0],lo=out["lo"],hi=out["hi"],
                       lower=lo,upper=hi,stable=int(ok))
                for key,a,b in (("label",out["lo"],out["hi"]),("strict",lo,hi)):
                    ans=op_label(a,b,ok)
                    x[key]="other" if ans=="unresolved" else ans
                labels[*idx,arm,direction]=x
        def calc(tst,which,row):
            v=cases[which][1]
            def part(d):
                x=v[d]
                if tst=="factorial":
                    return (x[chosen][row]*x[both][row])/(x[capacity][row]*x[block][row])
                return x[chosen][row]/x[{"block":block,"capacity":capacity,"both":both}[tst]][row]
            return part(direction) if direction!="interaction" else part("rise")/part("fall")
        for t in ("block","capacity","both","factorial"):
            if len(set(arms))<4 and t=="factorial":
                continue
            for direction in ("rise","fall","interaction"):
                samples=[sorted(float(calc(t,r0,j)) for j in range(31)) for r0 in range(3)]
                res=dict(stable=int(ok),ratio=mean(x[15] for x in samples[1:]),screen=samples[0][15])
                for left,right,key,d in (("lo","hi","label",10),("lower","upper","strict",3)):
                    a=res[left]=min(g[d] for g in samples[1:])
                    b=res[right]=max(g[-1-d] for g in samples[1:])
                    res[key]=("unstable" if not ok else "lower" if b<1/1.1 else "higher" if a>1.1
                              else "bounded" if 1/1.1<a and b<1.1 else "unresolved")
                terms[*idx,t,direction]=res
    check("topk_switch_versions",labels,"n k phase arm order")
    check("topk_switch_contrasts",terms,"n k phase arm order")


def ranks():
    """The rank comparison keeps all physical arguments fixed except dispatch metadata."""
    raw=defaultdict(dict)
    trials=set()
    for name,r,log in batches("pd_rank",3):
        assert name=="41296"
        for t in log:
            if t["kind"]=="case":
                n,k=t["params"]["n"],t["params"]["k"]
                assert (n,k,r) not in trials
                trials.add((n,k,r))
                phases={}
            if t["kind"]=="setup":
                sig=t["signatures"]
                assert sig["old"]==sig["aa"]==sig["historical"]==sig["outer"]
                assert sig["new"]==sig["landed"] and (sig["old"]!=sig["new"])==(n>=1024)
                assert t["same_address"]
            if t["kind"]=="time":
                q=as_decimals(t)
                assert len(q)==6
                phases[t["phase"]]={s[5:]:v for s,v in q.items()}
            if t["kind"]=="finish" and t["valid"]:
                assert len(phases)==2
                for phase,q in phases.items():
                    raw[str(n),str(k),phase][r]=q
    assert len(trials)==207 and rank(31,69*2*2*2*5)==5
    out={}
    for n,k in {(str(n),str(k)) for n,k,r in trials}:
        for phase in ("cold","repeat"):
            seq=raw[n,k,phase]
            for a,arm in (("vector","new"),("original","landed"),("control","outer")):
                key=n,k,phase,a
                if len(seq)!=3:
                    out[key]=dict(valid=0,label="invalid",strict="invalid")
                    continue
                bs=("historical",) if a=="original" else ("aa","old")
                primary=bs[-1]
                z=[pair(seq[j][b],seq[j][arm])[0] for j in (1,2) for b in bs]
                ok=all(coherent(seq[j]) for j in (1,2))
                med=[median(pair(seq[j][primary],seq[j][arm])[0]) for j in range(3)]
                info=dict(valid=1,stable=int(ok),ratio0=med[0],ratio=mean(med[1:]))
                for left,right,keyname,d in (("lo","hi","label",10),("lower","upper","strict",4)):
                    x=info[left]=min(g[d] for g in z)
                    y=info[right]=max(g[-d-1] for g in z)
                    info[keyname]=("unstable" if not ok else "slower" if x>1.2 else "faster" if y<1/1.1
                                   else "bounded" if 1/1.1<x and y<1.1 else "unresolved")
                out[key]=info
    assert len(out)==414
    check("pd_rank_cases",out,"n k phase comparison")


def remedies():
    """Read each observation independently of the historical-checkpoint loader."""
    refs={"old":"aa","new":"bb"}
    split={"padguard":"new","scopeboth":"scopeinv"}
    proposals=("padguard","scopeinv","scopeboth")
    candidates=[("old","new")]+[(b,p) for p in proposals for b in refs]
    site=defaultdict(dict)
    net=defaultdict(dict)
    counts=Counter()
    def identical(q,choice):
        d=q.get("hashes",q.get("outputs"))
        return choice not in split or d[choice]==d[split[choice]]
    for model,r,log in batches("soft_scope",24):
        case={}
        sites={}
        for t in log:
            if t["kind"]=="site":
                j=str(t["site"])
                assert j not in sites
                sites[j]=t
                assert all(t["outputs"][base]==t["outputs"][aa] for base,aa in refs.items())
            if t["kind"]=="check":
                assert t["request"] not in case
                case[t["request"]]=t
                assert all(t["hashes"][base]==t["hashes"][aa] for base,aa in refs.items())
            if t["kind"]=="time":
                full=t["phase"]=="full"
                data=values(t,21 if full else 31)
                assert len(data)==7
                z={k.split("_",1)[1]:[round(x*1e6) for x in values_] for k,values_ in data.items()}
                for b,a in candidates:
                    names=(b,refs[b],a)
                    if full:
                        j=t["request"]
                        q=case[j]
                        check_pass=all(not q["calls"][name][field] for name in names
                                       for field in ("failure","distribution"))
                        fixture=q["comparisons"][b][a]
                        valid=check_pass and identical(q,a) and fixture["top"] and fixture["finite"] and fixture["rel_l2"]<=.005
                        records=net[model,b,a].setdefault(r,{})
                        assert j not in records
                        records[j]=z,valid,fixture["exact"]
                    else:
                        j=str(t["site"])
                        q=sites[j]
                        valid=identical(q,a) and all(q["quality"][key]["checks"]["y"]["ok"] and
                            q["quality"][key]["checks"]["y"]["distribution"] for key in names)
                        idx=(model,j,t["phase"],b,a)
                        assert r not in site[idx]
                        site[idx][r]=z,valid,q["outputs"][b]==q["outputs"][a]
        assert len(case)==9 and len(sites) in (12,24)
        counts[model]+=len(sites)
    assert len(site)==2016 and len(net)==56 and sum(counts.values())==3*144
    assert rank(31,144*2*2*2*7*2)==4
    def paired(q,b,a):
        x=sorted(v/w for v,w in zip(q[a],q[b],strict=True))
        d=sorted(v-w for v,w in zip(q[a],q[b],strict=True))
        return x,d
    lookup={}
    sums=defaultdict(float)
    for key,idx in site.items():
        m,i,phase,b,a=key
        ok=True
        samples=[]
        for r in (1,2):
            q=idx[r][0]
            drift,gap=paired(q,b,refs[b])
            ok=ok and (1/1.05<=median(drift)<=1.05 or abs(median(gap))<2000000)
            samples.extend([paired(q,u,a)[0] for u in (b,refs[b])])
        valid=int(all(idx[r][1] for r in range(3)))
        exact=int(all(idx[r][2] for r in range(3)))
        screen,delta=paired(idx[0][0],b,a)
        sums[m,b,a,phase]+=median(delta)/1e6
        z=dict(valid=valid,stable=int(ok),exact=exact,delta0=median(delta)/1e6,
               ratio0=median(screen),ratio=mean((median(samples[0]),median(samples[2]))))
        for left,right,lab,j in (("lo","hi","label",10),("lower","upper","strict",3)):
            x=z[left]=min(q[j] for q in samples)
            y=z[right]=max(q[-1-j] for q in samples)
            z[lab]=("invalid" if not valid else "unstable" if not ok else "loss" if x>1.2 else "gain" if y<10/11
                    else "bounded" if x>10/11 and y<1.1 else "unresolved")
        lookup[key]=z
    check("soft_scope_sites",lookup,"model site phase base arm")
    lookup={}
    projections={}
    for key,rec in net.items():
        m,b,a=key
        assert len(rec)==3 and all(len(q)==9 for q in rec.values())
        nv=sum(v for g in rec.values() for z,v,e in g.values())
        ne=sum(e for g in rec.values() for z,v,e in g.values())
        valid=nv==27
        drift=[]
        ranges=[]
        centers=[]
        old=[]
        delta=[]
        for r in (1,2):
            values_=[z for z,valid_,ex in rec[r].values()]
            old.append(median(median(v[b]) for v in values_))
            delta.append(median(median(paired(v,b,a)[1]) for v in values_))
            drift.append(median(median(paired(v,b,refs[b])[0]) for v in values_))
            for i in (b,refs[b]):
                t=sorted(median(paired(v,i,a)[0]) for v in values_)
                ranges.append((t[1],t[7]))
                if b==i:
                    centers.append(t[4])
        l=min(t[0] for t in ranges)
        h=max(t[1] for t in ranges)
        ok=all(.99<x<1.01 for x in drift)
        lab=("invalid" if not valid else "unstable" if not ok else "loss" if l>1.01 else
             "gain" if h<.99 else "bounded" if l>.99 and h<1.01 else "unresolved")
        lookup[key]=dict(valid=int(valid),valid_n=nv,exact_n=ne,stable=int(ok),ratio=mean(centers),
                         lo=l,hi=h,label=lab,delta=mean(delta)/1e6,old_us=mean(old)/1e6)
        for mode in ("cold","repeat"):
            projections[m,b,a,mode]=dict(actual_pp=100*mean(delta)/mean(old),label=lab,
                                          estimate_pp=1e8*sums[m,b,a,mode]/mean(old))
    check("soft_scope_models",lookup,"model base arm")
    check("soft_scope_predictions",projections,"model base arm phase")


def padding():
    """Within-block contrasts for the two independent dynamic parameters."""
    data=defaultdict(dict)
    valid=set()
    assert rank(31,2*5*2*2*2*25)==5
    for m,r,stream in batches("soft_pad",3):
        assert m=="g06n"
        for t in stream:
            if t["kind"]=="setup":
                pr=str(t["pr"])
                assert pr in ("30217","31821")
                assert len(t["controls"])==16
                good=[]
                values0=dict(k=-1,z=0,a=2.**-64,b=2.**-140)
                for (left,right),param in t["controls"].items():
                    assert param==[values0[left],values0[right],144.]
                assert t["wide"]["paddiv"]==t["nodes"]["paddiv"]
                assert t["wide"]["padmul"]==t["nodes"]["padmul"]
            if t["kind"]=="quality":
                key=pr,r,t["score"]
                assert key not in valid
                valid.add(key)
                a=t["mark"]["paddiv"]
                assert a==t["mark"]["padmul"]
                assert a["right"]["right"]==9216*(256-144)
                assert a["right"]["left"]==a["left"]["right"]==0
                if t["passed"]:
                    good.append(t["score"])
                    assert all(t["stable"].values()) and t["exact"]
                    assert all(v["checks"]["y"]["ok"] and v["checks"]["y"]["distribution"]
                               for v in t["checks"].values())
                    assert t["outputs"]["new"]==t["outputs"]["paddiv"]
                    if pr=="31821":
                        assert t["outputs"]["new"]==t["outputs"]["padguard"]
            if t["kind"]=="time":
                q=as_decimals(t)
                assert len(q)==(35+int(pr=="31821"))*len(good)
                for s in good:
                    a=data[pr,t["phase"],s]
                    assert r not in a
                    a[r]={name[len(s)+1:-6]:pts for name,pts in q.items()
                          if name.startswith(s+"_") and name.endswith("_graph")}
            if t["kind"]=="after":
                assert t["safe"] and t["verified"]==len(good)*(35+int(pr=="31821"))
    assert len(valid)==30
    rebuilt={}
    for p in ("30217","31821"):
        for ph in ("cold","repeat"):
            for s in ("flat","off","m64","m160","native"):
                points=data[p,ph,s]
                ok=all(coherent(dict(old=v["old_kk"],aa=v["aa_kk"])) for r,v in points.items() if r)
                def score(t,arm,name,i):
                    def contrast(a):
                        def term(x,y):
                            return t[a+"_"+x+y][i]
                        if name=="coupling":
                            return (term("b","b")/term("a","b"))/(term("b","a")/term("a","a"))
                        u,v={"right":("ab","aa"),"left":("ba","aa"),"joint":("bb","aa"),
                             "replace_r":("ka","kk"),"replace_l":("ak","kk"),
                             "replace_both":("aa","kk"),"zero":("az","aa")}[name]
                        return term(*u)/term(*v)
                    if name=="split":
                        return t["padguard_kk"][i]/t["new_kk"][i]
                    return contrast("paddiv")/contrast("padmul") if arm=="interaction" else contrast(arm)
                for name in ("left","right","joint","coupling","zero","replace_l","replace_r","replace_both","split"):
                    if name=="split" and p!="31821":
                        continue
                    arms=("padguard",) if name=="split" else ("paddiv","padmul","interaction")
                    for a in arms:
                        key=p,ph,s,a,name
                        if len(points)<3:
                            rebuilt[key]=dict(valid=0,label="invalid",strict="invalid")
                            continue
                        z=[sorted(float(score(points[r],a,name,i)) for i in range(31)) for r in range(3)]
                        cell=dict(valid=1,stable=int(ok),screen=z[0][15],ratio=mean(v[15] for v in z[1:]))
                        for l,u,side,j in (("lo","hi","label",10),("lower","upper","strict",4)):
                            x=cell[l]=min(v[j] for v in z[1:])
                            y=cell[u]=max(v[-1-j] for v in z[1:])
                            cell[side]=("unstable" if not ok else "higher" if x>1.1 else "lower" if y<10/11
                                        else "bounded" if 10/11<x and y<1.1 else "unresolved")
                        rebuilt[key]=cell
    assert len(rebuilt)==490
    check("soft_pad_effects",rebuilt,"pr phase score arm term")


def numerators():
    """The same graph reads all numerator controls. Check the numerical treatment and timing."""
    data=defaultdict(dict)
    names={}
    for model,r,events in batches("soft_round",3):
        assert model=="g06n"
        for t in events:
            if t["kind"]=="setup":
                p=str(t["pr"])
                assert p in ("30217","31821")
                names=t["levels"]
                assert len(names)==19 and names["keep"]<0 and names["zero"]==0
                assert all(names[k]==2.**-int(k) for k in names if k.isdigit())
                good=set()
            if t["kind"]=="quality":
                if t["passed"]:
                    assert t["outputs"]["new"]==t["outputs"]["rounddiv"]
                    assert all(t["stable"].values())
                    assert t["outputs"]["aa"]==t["outputs"]["old"]
                    good.add(t["score"])
            if t["kind"]=="time":
                samples=as_decimals(t)
                assert len(samples)==len(good)*41
                for s in good:
                    ref=data[p,t["phase"],s]
                    assert r not in ref
                    ref[r]={name.removeprefix(s+"_").removesuffix("_graph"):v for name,v in samples.items()
                            if name.startswith(s+"_")}
            if t["kind"]=="after":
                assert t["safe"] and t["verified"]==41*len(good)
    check_rows={}
    assert rank(31,2*5*2*2*2*3*18)==4
    for p in ("30217","31821"):
        for phase in ("cold","repeat"):
            for score in ("native","m64","m160","off","flat"):
                q=data[p,phase,score]
                ok=all(coherent(dict(old=t["old_keep"],aa=t["aa_keep"])) for r,t in q.items() if r>0)
                for lev in names:
                    for a in ("rounddiv","roundmul","interaction"):
                        k=p,phase,score,a,lev
                        if len(q)!=3:
                            check_rows[k]=dict(valid=0,label="invalid",strict="invalid")
                            continue
                        z=[]
                        for r in range(3):
                            samples=q[r]
                            def point(i):
                                if a=="interaction":
                                    return ((samples["rounddiv_"+lev][i]*samples["roundmul_64"][i])/
                                            (samples["roundmul_"+lev][i]*samples["rounddiv_64"][i]))
                                return samples[a+"_"+lev][i]/samples[a+"_64"][i]
                            z.append(sorted(float(point(i)) for i in range(31)))
                        v=dict(stable=int(ok),valid=1,ratio=mean(g[15] for g in z[1:]),screen=z[0][15])
                        for left,right,field,index in (("lo","hi","label",10),("lower","upper","strict",3)):
                            x=v[left]=min(s[index] for s in z[1:])
                            y=v[right]=max(s[-1-index] for s in z[1:])
                            v[field]=("unstable" if not ok else "higher" if x>1.1 else "lower" if y<1/1.1
                                      else "bounded" if 1/1.1<x and y<1.1 else "unresolved")
                        check_rows[k]=v
    assert len(check_rows)==1140
    check("soft_round_effects",check_rows,"pr phase score arm level")


def penalties():
    """A second calculation from the paired graph blocks and stored checks."""
    data=defaultdict(dict)
    hashes=defaultdict(dict)
    for model,r,body in batches("shift",24):
        for t in body:
            if t["kind"]=="operands":
                marks=t["marks"]
                assert set(marks)>={"0"}
            if t["kind"]=="capture":
                base=model,str(t["site"]),str(t["pr"]),t["dtype"]
                assert t["initial"]["status"]=="ready"
                ready=set()
            if t["kind"]=="check":
                assert t["intact"] and t["guards"]
                p=str(t["penalty"])
                if t["valid"]:
                    assert t["replay"] and t["duplicate"]
                    ready.add(p)
                h=hashes[base+(p,)]
                assert r not in h
                h[r]=marks[p]["gold"],t["hashes"]
            if t["kind"]=="after":
                assert t["stable_address"] and set(map(str,t["verified"]))==ready
            if t["kind"]=="time":
                vals=values(t,31)
                assert len(vals)==3*len(ready)
                for p in ready:
                    group=data[base+(p,t["phase"])]
                    assert r not in group
                    group[r]={a:vals[p+"_"+a] for a in ("old","new","aa")}
    assert len(hashes)==3596
    main,changes={},{}
    assert rank(31,98*4*2*3*3*2*2*2*2)==3
    for idx,h in hashes.items():
        assert len(h)==3
        for mode in ("cold","repeat"):
            key=idx+(mode,)
            q=data[key]
            signal=int(0 in q and median(pair(q[0]["old"],q[0]["new"])[0])>1.2)
            row=dict(valid=int(len(q)==3),alarm=signal)
            if len(q)==3:
                out,ratios,_,_=result(q,"new",3)
                out["floor"]=out.pop("delta_lo")
                lab=op_label(out["lo"],out["hi"],out["stable"])
                row.update(**out,ratio=mean(ratios[1:]),label="other" if lab=="unresolved" else lab,
                           joint=int(ratios[0]>1.2 and lab=="loss"))
            else:
                row.update(label="invalid",joint=0)
            main[key]=row
            if idx[-1]!="100":
                continue
            for mag in ("0","64","160"):
                other=idx[:-1]+(mag,)
                control=data[other+(mode,)]
                for target in ("change","old","new"):
                    z=between(q,control,target,(10,),exact_edge=True)
                    z.pop("ratio0",None)
                    for f in ("label","strict"):
                        k=z.pop(f+"10")
                        z[f]={"higher":"larger","lower":"smaller"}.get(k,k)
                    for f,j in (("gold",0),("exact",1)):
                        z[f]=int(all(h[i][j]==hashes[other][i][j] for i in h))
                    changes[idx[:-1]+(mode,mag,target)]=z
    assert len(main)==7192 and len(changes)==14112
    check_menus(main)
    check("shift_cases",main,"model site pr dtype penalty phase")
    check("shift_changes",changes,"model site pr dtype phase other target")


def check_menus(main):
    """Reconstruct one draw per shape with rational weights, including failed slots."""
    with (ROOT.parent/"shift_sites.csv").open(newline="") as f:
        roster=list(csv.DictReader(f))
    keys={(pr,dtype,phase) for m,s,pr,dtype,p,phase in main}
    assert len(keys)==16 and len(roster)==144
    groups=defaultdict(list)
    for item in roster:
        groups[item["m"],item["n"]].append(item)
    assert len(groups)==24
    policy=defaultdict(Counter)
    details={}
    for pr,dtype,phase in sorted(keys):
        for mode in ("first","last","second","masked","uniform"):
            n=Counter()
            miss=Fraction(1)
            for (m,w),sites in groups.items():
                flags=[t["role"]=="shift" for t in sites]
                opts={"first":[0],"last":[-1],"second":[int(len(sites)>1)],
                      "masked":[flags.index(True) if any(flags) else 0],"uniform":range(len(sites))}
                keep=opts[mode]
                observations=[main[t["model"],t["site"],pr,dtype,"100" if is_shift else "0",phase]
                              for t,is_shift in zip(sites,flags,strict=True)]
                positive=any(t["label"]=="loss" for t in observations)
                bad=any(t["label"] in ("unstable","invalid") for t in observations)
                picked=[observations[i] for i in keep]
                den=len(picked)
                successful=Fraction(sum(t["joint"] for t in picked),den)
                alarms=Fraction(sum(t["alarm"] for t in picked),den)
                mark=Fraction(sum(t["label"]=="loss" for t in picked),den)
                miss*=1-successful
                metrics=dict(alarm=alarms,located=successful,unconfirmed=alarms-successful,
                             selected=mark,positive=int(positive),unknown=int(bad and not positive))
                n.update(metrics)
                n["tests"]+=1
                details[pr,phase,dtype,m,w,mode]=dict(metrics,positions=len(sites),mixed=int(any(flags)),
                    site=sites[keep[0]]["site"] if mode!="uniform" else "")
            n.update(units=1,harmful=int(n["positive"]>0),joint=1-miss)
            for token in (pr,"all"):
                policy[phase,mode,token].update(n)
    assert len(details)==1920 and len(policy)==50
    check("shift_shapes",details,"pr phase dtype m n strategy")
    check("shift_policy",policy,"phase strategy pr")


def budget_swin(groups,found):
    """Direct enumeration on raw pass-zero local blocks and held model blocks."""
    from itertools import combinations,product
    import math
    roster=defaultdict(list)
    with (ROOT.parent/"shift_sites.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            roster[row["model"]].append(row)
    native={row["site"]:row["native"] for items in roster.values() for row in items}
    isolated={}
    for model,r,body in batches("shift",24):
        for t in body:
            if r==0 and t["kind"]=="time" and t["dtype"]=="f16" and t["pr"] in (30217,31821):
                site=str(t["site"])
                prefix=native[site]+"_"
                q=values(t,31)
                k=model,str(t["pr"]),site,t["phase"]
                assert k not in isolated
                x,y=q[prefix+"new"],q[prefix+"old"]
                v=median(round(a*1e6)-round(b*1e6) for a,b in zip(x,y))
                isolated[k]=v,median(x)+median(y)
    assert len(isolated)==576
    detail={}
    agg=defaultdict(list)
    for (m,p,phase) in sorted({(m,p,ph) for m,p,i,ph in isolated}):
        label=found[m,p,"new","100"]["label"]
        old,new=[],[]
        for i in (1,2):
            ref=groups[m,p,i]
            _,changes=paired_groups(ref,"100_new","100_old")
            old.append(median(median(s["100_old"]) for s in ref.values()))
            new.append(changes[4])
        scale=100/mean(old)
        y=scale*mean(new)
        blocks=defaultdict(list)
        role={}
        for row in roster[m]:
            site=row["site"]
            blocks[row["m"],row["n"]].append(site)
            role[site]=row["role"]=="shift"
        allsites=list(role)
        delta={i:isolated[m,p,i,phase][0] for i in allsites}
        cost={i:isolated[m,p,i,phase][1] for i in allsites}
        for mode in ("mixed","single"):
            portions=[(b,1+int(mode=="mixed" and any(role[j] for j in b))) for b in blocks.values()]
            assert all(not role[b[0]] for b,_ in portions)
            k=sum(n for _,n in portions)
            for method in ("global","shape","first","last","role","ends"):
                if mode=="single" and method in ("role","ends"):
                    continue
                selected=[]
                work=0
                if method=="global":
                    values_=list(delta.values())
                    scores=Counter(map(sum,combinations(values_,k)))
                    unit=scale*len(allsites)/(k*1e6)
                    work=sum(cost.values())*k/len(allsites)
                else:
                    sequence=[]
                    for b,a in portions:
                        if method=="shape":
                            work+=a*mean(cost[j] for j in b)
                            sequence.append([sum(delta[j] for j in ids)*len(b)//a for ids in combinations(b,a)])
                            continue
                        if method=="first":
                            take=b[:a]
                        elif method=="last":
                            take=b[-a:]
                        elif method=="role":
                            take=[next(j for j in b if role[j]==bool(flag)) for flag in range(a)]
                        else:
                            take=[b[0],b[-1]][:a]
                        selected+=take
                        work+=sum(cost[z] for z in take)
                        sequence.append([sum(delta[j] for j in take)*len(b)//a])
                    scores=Counter(map(sum,product(*sequence)))
                    unit=scale/1e6
                total=scores.total()
                mae=math.fsum(f*abs(x*unit-y) for x,f in scores.items())/total
                pred=math.fsum(x*unit*f for x,f in scores.items())/total
                positive=sum(n for x,n in scores.items() if x*unit>1.)
                rec=dict(selected=" ".join(selected),tests=k,sites=len(role),work_us=work,label=label,
                         eligible=int(label not in ("invalid","unstable")),draws=total,levels=len(scores),
                         actual_pp=y,mean_pp=pred,mae=mae,alerts=positive,alarm=positive/total)
                detail[p,m,phase,mode,method]=rec
                agg[p,phase,mode,method].append(rec)
    summary={}
    for idx,s in agg.items():
        v=[t for t in s if t["eligible"]]
        d=dict(n=len(s),valid=len(v),mae=mean(t["mae"] for t in v),
               tests=sum(t["tests"] for t in s),work_us=sum(t["work_us"] for t in s))
        for names,field,category in (({"loss"},"hits","positives"),({"gain","bounded"},"false","negatives"),
                                    ({"unresolved"},"open","unresolved")):
            z=[t for t in v if t["label"] in names]
            d[field]=sum(t["alarm"] for t in z)
            d[category]=len(z)
        summary[idx]=d
    assert len(detail)==320 and len(summary)==40
    check("shift_budget_examples",detail,"pr model phase budget method")
    check("shift_budget_totals",summary,"pr phase budget method")


def shift_full():
    groups=defaultdict(dict)
    checks={}
    identity={}
    for model,r,body in batches("shift_full",24):
        for t in body:
            if "request" not in t:
                continue
            k=model,str(t["pr"]),r
            j=t["request"]
            if t["kind"]=="check":
                p=t["penalty"]
                assert t["outputs"]["old"]==t["outputs"]["aa"]
                for a,z in t["parent"].items():
                    checks[k,j,p,a]=bool(t["calls"][a]["passed"] and z["finite"] and z["top"] and z["rel_l2"]<=.005)
            if t["kind"]=="image":
                for a,z in t["same"].items():
                    identity[k,j,a]=z["exact"]
            if t["kind"]=="time":
                assert j not in groups[k]
                groups[k][j]=values(t,21)
            if t["kind"]=="after":
                assert t["stable"] and t["guards"]
    assert len(groups)==48 and len(checks)==4320
    found={}
    for model,pr in {(k[0],k[1]) for k in groups}:
        for scope in ("shift","plain","new"):
            for p,penalties_ in (("100",(100,)),("64",(64,)),("interaction",(100,64))):
                valid=same=True
                aa=0.
                ratios=[]
                points=[]
                for r in (0,1,2):
                    key=model,pr,r
                    observations=groups[key]
                    assert set(observations)==set(range(9))
                    for a in (scope,"old","aa"):
                        for j in range(9):
                            same &= identity[key,j,a]
                            for level in penalties_:
                                valid &= checks[key,j,level,a]
                    if not r:
                        continue
                    for level in penalties_:
                        parent,delta=paired_groups(observations,str(level)+"_aa",str(level)+"_old")
                        aa=max(aa,abs(parent[4]-1))
                    for base in ("old","aa"):
                        values_by_request=[]
                        for t in observations.values():
                            def value(x,i):
                                return t[str(x)+"_"+scope][i]/t[str(x)+"_"+base][i]
                            v=[value(penalties_[0],i)/(value(64,i) if len(penalties_)==2 else 1) for i in range(21)]
                            values_by_request.append(median(v))
                        ordered=sorted(values_by_request)
                        ratios.append((ordered[1],ordered[7]))
                        if base=="old":
                            points.append(ordered[4])
                lo=min(v[0] for v in ratios)
                hi=max(v[1] for v in ratios)
                label=model_class(100*(lo-1),100*(hi-1),aa<.01,1) if valid else "invalid"
                found[model,pr,scope,p]=dict(ratio=mean(points),lo=lo,hi=hi,valid=int(valid),same=int(same),
                                             label=label,drift=aa)
    assert len(found)==144
    budget_swin(groups,found)
    check("shift_full_effects",found,"model pr arm penalty")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Do not use -O for these checks.")
    tests={"local":local,"full":full,"vision":vision,"lm":lm,"tails":tails,"choices":choices,"ranks":ranks,"numerators":numerators,"padding":padding,"remedies":remedies,"penalties":penalties,"shift_full":shift_full}
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--only",nargs="+",choices=tests)
    args=cli.parse_args()
    for name in args.only or tests:
        tests[name]()
