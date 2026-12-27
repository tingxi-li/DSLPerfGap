"""T and T2. Keep admissions and input lists fixed while changing timing order."""
from itertools import permutations
from math import isclose

from .design import read
from .frontier import TARGETS
from .graph_report import ROOT,by
from .policies import FIXED,POLICIES
from .predecessor_report import REGIMES
from .stats import write_csv

FRAME={v:k for k,v in TARGETS.items()}
KEY=("url","frame","pr","op")
TARGETS_S=("relative","plus2")


def cells(dest):
    """Index the replays by canonical PR URL, count missing runs explicitly."""
    inventory={(z["frame"],z["pr"]):z for z in read(dest/"frontier_inventory.csv") if z["frame"] in FRAME.values()}
    assert len(inventory)==52
    history={}
    outputs=[]
    for name in ("predecessor","preceding_inputs"):
        for z in read(dest/f"{name}_pairs.csv"):
            f,p=FRAME[z["study"]],z["pr"]
            t=inventory[f,p]
            k=t["url"],z["phase"],int(z["index"])
            assert k not in history
            history[k]=z
        for z in read(dest/f"{name}_panels.csv"):
            f,p=FRAME[z["study"]],z["pr"]
            t=inventory[f,p]
            assert t["eligible"]=="1" and z["fixed"]==t["admitted"]
            if z["phase"]=="original" and t["admitted"]=="1":
                assert int(z["harmed"])==int(t["losses"])
            outputs.append(dict(url=t["url"],frame=f,**z))
    assert len(history)==50*17*len(REGIMES) and len(outputs)==50*len(REGIMES)
    return history,outputs


def metrics(order,reference,current,truth):
    """Use the very same two distinct queries under both screening rules."""
    n=len(reference)
    assert n==len(current)==len(truth) and n>=2
    orders=[order] if order is not None else list(permutations(range(n),2))
    total={k:0 for k in ("alert","found","unsupported","elsewhere","changed","new","lost","rerouted","cases")}
    harm=any(truth)
    for seq in orders:
        assert len(seq)==2 and seq[0]!=seq[1]
        def first(a):
            return next((j for j in seq if a[j]),None)
        old,now=first(reference),first(current)
        alarm=now is not None
        found=alarm and bool(truth[now])
        total["cases"]+=1+int(not current[seq[0]])
        total["alert"]+=alarm
        total["found"]+=found
        total["unsupported"]+=alarm and not harm
        total["elsewhere"]+=alarm and harm and not found
        total["changed"]+=old!=now
        total["new"]+=alarm and old is None
        total["lost"]+=not alarm and old is not None
        total["rerouted"]+=alarm and old is not None and old!=now
    assert total["changed"]==total["new"]+total["lost"]+total["rerouted"]
    assert total["alert"]==total["found"]+total["elsewhere"]+total["unsupported"]
    return dict(harm=int(harm),**{k:y/len(orders) for k,y in total.items()})


def outcomes(table,menus):
    for keys,items in sorted(by(menus,KEY).items()):
        url=keys[0]
        q=sorted(items,key=lambda t:int(t["index"]))
        assert [int(v["index"]) for v in q]==list(range(1,17))
        ranks={k:(sorted(range(16),key=lambda j:int(q[j][k]))[:2] if k in FIXED else None) for k in POLICIES}
        assert all(sorted(int(t[k]) for t in q)==list(range(1,17)) for k in FIXED)
        def selected(ph):
            return [table[url,ph,j] for j in range(1,17)]
        valid=all(table[url,ph,i]["valid"]=="1" for ph in REGIMES for i in range(17))
        base=dict(zip(KEY,keys,strict=True),complete=int(valid))
        for target in TARGETS_S:
            absolute=target=="plus2"
            ref=[int(t["alarm2" if absolute else "alarm"]) for t in q]
            confirmed=[int(t["harm2" if absolute else "harmed"]) for t in q]
            for ph in REGIMES:
                if valid:
                    present=selected(ph)
                    assertions=[int(v["alarm"]=="1" and (not absolute or float(v["delta0"])>2)) for v in present]
                    labels=[int(v["plus2" if absolute else "harmed"]) for v in present]
                    if ph=="original":
                        assert assertions==ref and labels==confirmed
                for rule in ("fixed","retest"):
                    for policy,order in ranks.items():
                        row=dict(**base,target=target,phase=ph,labels=rule,policy=policy)
                        if valid:
                            row.update(metrics(order,ref,assertions,confirmed if rule=="fixed" else labels))
                        yield row


def summaries(decisions):
    for key,group in sorted(by(decisions,("target","phase","labels","policy")).items()):
        for sample in ("IJKLM","IJ","KLM",*FRAME.values()):
            subset=[t for t in group if t["frame"] in sample]
            if not subset:
                continue
            valid=[t for t in subset if t["complete"]]
            assert len(subset)==len({t["url"] for t in subset})
            fields=("harm","alert","found","unsupported","elsewhere","changed","new","lost","rerouted","cases")
            results={k:sum(t[k] for t in valid) for k in fields}
            yield dict(zip(("target","phase","labels","policy"),key,strict=True),sample=sample,
                       admitted=len(subset),n=len(valid),**results,miss=results["harm"]-results["found"])


def main(dest=ROOT):
    entries,panels=cells(dest)
    menus=read(dest/"charge_menus.csv")
    decisions=list(outcomes(entries,menus))
    original={(t["url"],t["policy"],t["target"]):t for t in read(dest/"charge_decisions.csv")
              if t["rule"]=="alert" and t["unit"]=="queries" and float(t["budget"])==2}
    assert len(decisions)==len(original)*2*len(REGIMES)
    for t in decisions:
        if t["complete"] and t["phase"]=="original":
            q=original[t["url"],t["policy"],t["target"]]
            assert all(isclose(t[k],float(q[v]),abs_tol=1e-9) for k,v in (
                     ("found","found"),("alert","alarms"),("harm","harm"),("cases","started")))
            assert not t["changed"]
    counts=list(summaries(decisions))
    gates=[]
    for (phase,),items in sorted(by(panels,("phase",)).items()):
        for group in ("IJKLM","IJ","KLM",*FRAME.values()):
            subset=[z for z in items if z["frame"] in group]
            complete=[z for z in subset if int(z["complete"])]
            for key in ("all","fixed","anchor","repeat"):
                take=[z for z in complete if key=="all" or int(z[key])]
                score=dict(phase=phase,sample=group,gate=key,eligible=len(subset),complete=len(complete),n=len(take),
                           admissions_changed=sum(int(z["admission_change"]) for z in complete))
                for field in ("harmed","plus2","alarm","gain"):
                    score[field]=sum(int(z[field]) for z in take)
                    score[field+"_prs"]=sum(int(z[field])>0 for z in take)
                    for part in ("added","lost"):
                        score[field+"_"+part]=sum(int(z[field+"_"+part]) for z in take)
                gates.append(score)
    for name,t in (("panels",panels),("gates",gates),("decisions",decisions),("counts",counts)):
        write_csv(dest/f"order_review_{name}.csv",t)
        print(name,len(t))


if __name__=="__main__":
    main()
