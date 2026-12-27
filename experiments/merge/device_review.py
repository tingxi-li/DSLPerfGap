"""Cross-device keys for the full second sampling frame, including non-admissions."""
from collections import defaultdict

from .devices import extend,fingerprint,validate
from .frontier import HERE,PRIMARY,ROOT,TARGETS,read,write_csv
from .landing import selected


def grid(folder,inventory,include="IJKLM"):
    changes={(x["frame"],x["pr"]):x for x in selected() if x["frame"] in include}
    decisions={x["url"]:x for x in inventory if x["frame"] in include}
    assert len(decisions)==len(changes)
    for sym in include:
        name=TARGETS[sym]
        phase=PRIMARY[sym]
        key=name+("_inputs.csv" if sym=="I" else "_grid.csv")
        plan={(r["pr"],r["index"]):r for r in read(HERE/key) if r["core"]=="1"}
        rows=defaultdict(list)
        for r in read(folder/(name+"_cells.csv")):
            if r["core"]=="1" and r.get("relation","primary")=="primary" and r["phase"]==phase:
                rows[r["pr"]].append(r)
        for p,runs in sorted(rows.items(),key=lambda v:int(v[0])):
            x=changes.pop((sym,p))
            entry=decisions.pop(x["url"])
            assert (entry["mode"],entry["op"])==(phase,x["op"])
            assert len(runs)==17 and sum(int(t["dev"]) for t in runs)==1
            eligible,admitted=map(int,[entry["eligible"],entry["admitted"]])
            assert not eligible or all(int(t["valid"]) for t in runs)
            assert not admitted or eligible
            if admitted:
                assert int(entry["losses"])==sum(int(t["harmed"]) for t in runs if t["dev"]=="0")
            for z in sorted(runs,key=lambda r:int(r["index"])):
                record=plan.pop((p,z["index"]))
                assert {k:z[k] for k in record}==record,(p,z["index"])
                good=int(z["valid"])
                assert not good or z["timed"]=="3"
                label=("withdrawn" if z.get("withdrawn")=="1" else "missing" if not good else
                       "loss" if int(z["harmed"]) else "gain" if int(z["gain"]) else "other")
                measured=dict(eligible=eligible,admitted=admitted,valid=good,raw_label=label,
                              ratio1=z["ratio1"] if good else "",ratio2=z["ratio2"] if good else "",
                              counted=int(z["harmed"]) if admitted and z["dev"]=="0" else "")
                context=dict(**x,phase=phase,inputs=key,index=z["index"],dev=z["dev"])
                yield dict(**context,fingerprint=fingerprint(dict(**context,plan=record)),**extend(measured))
        assert not plan
    assert not changes and not decisions


def main(folder=ROOT):
    items=list(grid(folder,read(folder/"frontier_inventory.csv")))
    validate(items,884)
    assert len({r["url"] for r in items})==52
    write_csv(folder/"device_review.csv",items)
    print("A100",len(items),"later anchor and query rows",sum(int(t["a100_valid"]) for t in items),"valid")


if __name__=="__main__":
    main()
