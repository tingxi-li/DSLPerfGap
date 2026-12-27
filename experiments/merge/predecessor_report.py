"""T. Decision sensitivity to measurement order on the fixed K–M tests."""
from argparse import ArgumentParser
from pathlib import Path

from .build import RESULTS
from .design import read
from .graph_report import ROOT,by
from .predecessor_check import manifest,parse,preflight
from .predecessor_design import DESIGNS,NATURAL,TARGETS
from .predecessor_stats import (RECORDS,REGIMES,collect,combine,intervened,precursors,
                                runs,shift)
from .stats import write_csv

ID=("study","pr","index","op","dev","ip")


def merge(table,columns,fn,*args):
    for key,group in sorted(by(table,columns).items()):
        yield dict(zip(columns,key,strict=True),**fn(group,*args))


def movement(cells):
    for _,v in sorted(by(cells,ID).items()):
        base={k:v[0][k] for k in ID}
        reg={t["phase"]:t for t in v}
        assert len(v)==len(REGIMES) and set(reg)==set(REGIMES)
        for a,b in (("two_old","two_new"),("self","opposite")):
            yield dict(**base,start=a,end=b,**shift(reg[a],reg[b]))


def screen(cells):
    for (study,p),g in sorted(by(cells,("study","pr")).items()):
        sets={ph:sorted(u,key=lambda t:t["index"]) for (ph,),u in by(g,("phase",)).items()}
        old=sets["original"]
        complete=all(x["valid"] for x in old)
        fixed=int(complete and old[0]["admitted"])
        for ph in REGIMES:
            a,*held=sets[ph]
            assert len(held)==16 and a["dev"] and all(not t["dev"] for t in held)
            valid=all(t["valid"] for t in [a,*held])
            z=dict(study=study,pr=p,op=a["op"],phase=ph,complete=int(valid),original=int(complete),
                   fixed=fixed,anchor=int(valid and a["admitted"]),repeat=int(valid and a["repeat"]))
            if valid:
                for f in ("alarm","harmed","gain","plus2"):
                    z[f]=sum(t[f] for t in held)
                    z[f+"_ids"]=" ".join(str(t["index"]) for t in held if t[f])
                z.update(speed=1/a["ratio0"],admission_change=int(complete and fixed!=a["admitted"]))
                if ph!="pair":
                    z.update(unstable=sum(not t["stable"] for t in held),
                             stable_losses=sum(t["stable"] and t["harmed"] for t in held))
                if complete:
                    for f in ("harmed","gain","alarm","plus2"):
                        z[f+"_added"]=sum(t[f] and not prev[f] for prev,t in zip(old[1:],held,strict=True))
                        z[f+"_lost"]=sum(prev[f] and not t[f] for prev,t in zip(old[1:],held,strict=True))
            yield z


def summary(groups,regions=("all","other","trigger","aten","lanes","lm")):
    base={(z["study"],z["pr"]):z for z in groups if z["phase"]=="original"}
    for (ph,),items in sorted(by(groups,("phase",)).items()):
        for name in regions:
            region=[t for t in items if name=="all" or name=="other" and t["pr"]!=3465
                    or name=="trigger" and t["pr"]==3465 or t["study"]==name]
            eligible=[t for t in region if t["original"] and t["complete"]]
            for k in ("all","fixed","anchor","repeat"):
                x=[t for t in eligible if k=="all" or t[k]]
                z=dict(phase=ph,subset=name,gate=k,n=len(region),matched=len(eligible),selected=len(x),
                       changed=sum(t["admission_change"] for t in eligible),held=16*len(x))
                for field in ("alarm","harmed","plus2","gain"):
                    def truth(q):
                        return base[q["study"],q["pr"]][field]>0
                    z[field]=sum(t[field] for t in x)
                    z[field+"_prs"]=sum(t[field]>0 for t in x)
                    z[field+"_added"]=sum(t[field+"_added"] for t in x)
                    z[field+"_lost"]=sum(t[field+"_lost"] for t in x)
                    z[field+"_added_prs"]=sum(not truth(t) and t[field]>0 for t in x)
                    z[field+"_lost_prs"]=sum(truth(t) and not t[field] for t in x)
                if ph!="pair":
                    z.update(stable_losses=sum(t["stable_losses"] for t in x),
                             stable_prs=sum(t["stable_losses"]>0 for t in x),
                             unstable=sum(t["unstable"] for t in x))
                yield z


def counts(sides,shifts,regions=("all","other","trigger","aten","lanes","lm")):
    for label,d in (("side",sides),("start",shifts)):
        for (tag,),v in by(d,(label,)).items():
            for subset in regions:
                g=[t for t in v if t["valid"] and (subset=="all" or subset=="other" and t["pr"]!=3465
                    or subset=="trigger" and t["pr"]==3465 or t["study"]==subset)]
                q=dict(comparison=tag,subset=subset,n=len(g),prs=len({t["pr"] for t in g}),
                       larger=sum(t["direction"]==1 for t in g),smaller=sum(t["direction"]==-1 for t in g))
                def add(name,items):
                    q[name]=len(items)
                    q[name+"_prs"]=len({t["pr"] for t in items})
                add("sensitive",[t for t in g if t["direction"]])
                add("material",[t for t in g if t["material"]])
                if label=="start":
                    for s in ("harmed_change","gain_change","alarm_change","plus2_change","reversal"):
                        add(s,[t for t in g if t[s]])
                yield q


def original_match(dest,panels):
    reference={(z["study"],int(z["pr"])):z for z in read(dest/"chain_panels.csv") if z["phase"]=="original"}
    assert len(reference)==23
    for t in panels:
        if t["phase"]=="original":
            prev=reference[t["study"],t["pr"]]
            assert int(prev["complete"])==t["complete"]
            if t["complete"]:
                assert all(int(prev[k])==t[k] for k in ("anchor","repeat","harmed","alarm"))
                assert int(prev["harm2"])==t["plus2"]


def main(root=RESULTS,dest=ROOT):
    builds=manifest(root)
    checks,records,arms,history=[],[],[],[]
    for study in DESIGNS:
        for r in range(3):
            path=root/"predecessor"/f"{study}-{r}.jsonl.gz"
            for tags,measurements in parse(root,path,study,r,builds,checks):
                records.extend(runs(tags,measurements))
                arms.extend(intervened(tags,measurements))
                for ph in ("original",*NATURAL):
                    if ph in measurements:
                        history.extend(dict(**tags,phase=ph,**z) for z in precursors(measurements[ph]))
    assert len(checks)==3*RECORDS and len(records)==len(checks)*len(REGIMES)
    assert len(arms)==len(checks)*len(TARGETS)
    cells=list(merge(records,(*ID,"phase"),collect,"pair"))
    targets=list(merge(arms,(*ID,"side","target"),collect,"target"))
    sides=list(merge(targets,(*ID,"side"),combine))
    shifts=list(movement(cells))
    panels=list(screen(cells))
    assert len(panels)==23*len(REGIMES) and len(sides)==len(shifts)==2*RECORDS
    original_match(dest,panels)
    for name,t in (("checks",checks),("runs",records),("pairs",cells),("strata",history),("targets",arms),
                   ("target_cells",targets),("effects",sides),("shifts",shifts),("panels",panels),
                   ("decisions",list(summary(panels))),("counts",list(counts(sides,shifts)))):
        write_csv(dest/f"predecessor_{name}.csv",t)
        print(name,len(t))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--smoke",type=Path)
    args=cli.parse_args()
    preflight(args.smoke) if args.smoke else main()
