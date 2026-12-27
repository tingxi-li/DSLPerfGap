"""PR-level comparisons of three-test budgets on matched sets of nine inputs."""
from itertools import permutations
from fractions import Fraction as F
from math import fsum
from statistics import median

from .build import RESULTS,HERE
from .design import read
from .graph_report import ROOT,by
from .neighbors_report import effects,RANK
from .stats import lower_rank,write_csv
from .triplets_design import PANEL,ALL,RULES,CENTERS,verify,context
from .triplets_suite import checked

LIMIT=2835*2*2*2*2
assert RANK==lower_rank(31,LIMIT)==3
ENDPOINTS=("loss","joint_loss","plus2")
BUDGETS=(1,2,3)
FIELDS=("eligible","coverage","alarm","located","unsupported","unconfirmed","miss","tests","seconds")
FRAMES=("later","framework","light","light_admit")
DOMAINS=("fresh","overlap")


def eligibility(dest):
    primary=read(dest/"augment_panels.csv")
    assert {int(t["pr"]) for t in primary}=={p for p in PANEL if PANEL[p]!="light"}
    gate={int(t["pr"]):1 for t in primary}
    additional=read(dest/"light_panels.csv")
    for t in additional:
        p=int(t["pr"])
        if p in PANEL and t["phase"]=="graph":
            assert t["primary_admission"]==t["admit"]
            gate[p]=int(t["admit"])
    assert set(gate)==set(PANEL)
    return gate


def collect(root,grid,gates):
    raw=[]
    for p in PANEL:
        checks=list(checked(HERE/"attempts/triplets_preflight",p,3,root))
        assert all(q["valid"] for q in checks)
        for r in range(3):
            raw.extend(checked(root/"triplets",p,r,root))
    obs=by(raw,("pr","index"))
    assert len(obs)==len(grid) and len(raw)==3*len(grid)
    cells=[]
    for g in grid:
        p=g["pr"]
        trials=sorted(obs[p,g["index"]],key=lambda t:t["run"])
        val=effects(dict(pr=p,index=g["index"],overlap=g["domain"]),trials,{})
        for field in ("printed","printed_fast","overlap"):
            del val[field]
        if val["valid"]:
            for key in ("before","after","ratio","delta"):
                val[key]=median(v["old_"+key] for v in trials[1:])
            assert bool(val["alarm"])==(5*trials[0]["old_num"]>6*trials[0]["old_den"])
        cells.append({**g,"admit":gates[p],**val})
    return raw,cells


def triples(cells):
    for block in by(cells,("pr","domain","set","center")).values():
        l,c,u=sorted(block,key=lambda x:x["value"])
        assert l["step"]==-1 and c["step"]==0 and u["step"]==1
        result={k:c[k] for k in ("pr","panel","admit","domain","set","origin","axis","b","center","value","phase")}
        result.update(first=l["index"],center_id=c["index"],last=u["index"],
                      valid=int(all(t["valid"] for t in block)),stable=int(all(t["stable"] for t in block)),
                      losses=sum(t["loss"] for t in block),gains=sum(t["gain"] for t in block))
        for marker,q in zip(("lower","at","upper"),(l,c,u),strict=True):
            result[marker+"_label"]=q["status"]
            result[marker+"_ratio"]=q.get("ratio","")
        for label in ("","joint_"):
            result[label+"loss"]=int(any(t[label+"loss"] for t in block))
            result[label+"forward"]=int(c[label+"gain"] and (l[label+"loss"] or u[label+"loss"]))
            result[label+"reverse"]=int(c[label+"loss"] and (l[label+"gain"] or u[label+"gain"]))
        for field in ("old_names","new_names","old_block","new_block"):
            codes={q.get(field,"") for q in block}
            result[field+"_changed"]=int(len(codes)>1) if "" not in codes else ""
        yield result


def orders(seq,k):
    assert tuple(v["slot"] for v in seq)==tuple(range(9)) and k in BUDGETS
    fixed={}
    for name in RULES:
        idx=tuple(sorted((j for j,x in enumerate(seq) if x[name]!=""),key=lambda j:seq[j][name]))
        assert [seq[i][name] for i in idx]==[1,2,3]
        fixed[name]=idx[:k]
        yield name,(idx[:k],)
    yield "symmetric",(fixed["lower"],fixed["upper"])
    yield "uniform",permutations(range(9),k)


def expectation(seq,paths,endpoint):
    # Integer event counts under randomization. Charge process-zero time
    # only for the inputs reached, whether or not their output is usable.
    n=cover=alarm=located=tests=0
    tests_at=[0]*9
    hit=[t["alarm"] for t in seq]
    marked=[t[endpoint] for t in seq]
    pos=any(marked)
    for path in paths:
        n+=1
        cover+=any(marked[j] for j in path)
        for j in path:
            tests+=1
            tests_at[j]+=1
            if hit[j]:
                alarm+=1
                located+=marked[j]
                break
    assert 0<=located<=min(cover,alarm)<=n
    seconds=fsum(c*t["cost"] for c,t in zip(tests_at,seq,strict=True))/n
    return dict(permutations=n,eligible=int(pos),coverage=F(cover,n),alarm=F(alarm,n),
                located=F(located,n),unsupported=(1-int(pos))*F(alarm,n),
                unconfirmed=F(alarm-located,n),miss=int(pos)-F(located,n),tests=F(tests,n),seconds=seconds)


def common(cells):
    for group in by(cells,("pr","domain","set")).values():
        seq=sorted(group,key=lambda q:q["slot"])
        meta={k:seq[0][k] for k in ("pr","panel","admit","domain","set","origin","axis","original","b")}
        for endpoint in ENDPOINTS:
            for budget in BUDGETS:
                for rule,path in orders(seq,budget):
                    stat=expectation(seq,path,endpoint)
                    yield dict(**meta,endpoint=endpoint,budget=budget,policy=rule,**stat)


def aggregate(rows):
    out=[]
    for (p,d,metric,k),g in by(rows,("pr","domain","endpoint","budget")).items():
        blocks=by(g,("set",))
        this={v[0]:{q["policy"]:q for q in seq} for v,seq in blocks.items()}
        n=len(this)
        assert n and all(set(v)==set(ALL) for v in this.values())
        for rule in ALL:
            entry=dict(pr=p,panel=PANEL[p],admit=g[0]["admit"],domain=d,endpoint=metric,budget=k,
                       policy=rule,sets=n,ever=int(any(v[rule]["eligible"] for v in this.values())))
            for what in FIELDS:
                entry[what]=sum((v[rule][what] for v in this.values()),F())/n
            # Compare with power using the same randomly drawn nine-input set.
            better=worse=0
            for v in this.values():
                x,y=v["power"]["located"],v[rule]["located"]
                assert x in (0,1)
                better+=x*(1-y)
                worse+=(1-x)*y
            entry.update(power_only=better/n,other_only=worse/n,difference=(better-worse)/n)
            assert entry["difference"]==sum(v["power"]["located"] for v in this.values())/n-entry["located"]
            out.append(entry)
    return out


def subset(f,d,obs):
    sample="light" if f=="light_admit" else f
    return [t for t in obs if t["panel"]==sample and t["domain"]==d and (f!="light_admit" or t["admit"])]


def overview(prs):
    for f in FRAMES:
        for d in DOMAINS:
            points=by(subset(f,d,prs),("endpoint","budget","policy"))
            for metric in ENDPOINTS:
                for k in BUDGETS:
                    for rule in ALL:
                        selected=points.get((metric,k,rule),[])
                        assert len({t["pr"] for t in selected})==len(selected)
                        entry=dict(panel=f,domain=d,endpoint=metric,budget=k,policy=rule,prs=len(selected))
                        for z in ("sets","ever",*FIELDS,"power_only","other_only","difference"):
                            entry[z]=sum(t[z] for t in selected)
                        diff=[q["difference"] for q in selected]
                        entry.update(power_better=sum(x>0 for x in diff),other_better=sum(x<0 for x in diff),
                                     same=sum(x==0 for x in diff))
                        yield entry


def center_summary(detail):
    for f in FRAMES:
        for d in DOMAINS:
            view=subset(f,d,detail)
            for name in CENTERS:
                selected=[v for v in view if v["center"]==name]
                prs=by(selected,("pr",))
                out=dict(panel=f,domain=d,center=name,sets=len(selected),prs=len(prs))
                for field in ("valid","stable","losses","gains","loss","forward","reverse",
                              "joint_loss","joint_forward","joint_reverse"):
                    out[field]=sum(x[field] for x in selected)
                    out[field+"_prs"]=sum(any(t[field] for t in rows) for rows in prs.values())
                for col in ("old_names","new_names","old_block","new_block"):
                    col+="_changed"
                    vals=[v[col] for v in selected if v[col]!=""]
                    out[col]=sum(vals)
                    out[col+"_observed"]=len(vals)
                yield out


def decimals(records):
    for q in records:
        yield {k:float(v) if isinstance(v,F) else v for k,v in q.items()}


def report(raw,cells,dest):
    detail=list(triples(cells))
    controls=list(center_summary(detail))
    matched=list(common(cells))
    prs=aggregate(matched)
    totals=list(overview(prs))
    assert (len(detail),len(controls),len(matched),len(prs),len(totals))==(945,24,25515,3483,648)
    for name,seq in (("runs",raw),("cells",cells),("triples",detail),("centers",controls),
                     ("decisions",matched),("changes",prs),("panels",totals)):
        write_csv(dest/f"triplets_{name}.csv",list(decimals(seq)))
        print(name,len(seq))
    for t in totals:
        if t["domain"]=="fresh" and t["endpoint"]=="loss" and t["budget"]==3 and t["policy"]=="symmetric":
            print("Matched",t["panel"],t["prs"],"ever",t["ever"],"power minus symmetric",float(t["difference"]))


def main(root=RESULTS,dest=ROOT):
    grid=verify()
    write_csv(dest/"triplets_known.csv",[dict(pr=p,params=z) for p in PANEL for z in sorted(context(p)[0])])
    gate=eligibility(dest)
    raw,cells=collect(root,grid,gate)
    report(raw,cells,dest)


if __name__=="__main__":
    main()
