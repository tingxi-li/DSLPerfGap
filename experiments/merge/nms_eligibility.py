"""Separate mismatch to a historical parent from mismatch to a common detector reference."""
from collections import Counter

from .build import RESULTS
from .design import read
from .graph_report import by
from .nms_cases import CONFIGS, MODELS, PAIRS
from .stats import write_csv

UNIT=("model","config","image_id","slot","run")
PR_UNIT=("pr","model","config")
STATES=("pass","parent_only","merged_only","both","copy_disagreement","stock")


def state(stock,old,aa,new):
    if not stock:
        return "stock"
    if old!=aa:
        return "copy_disagreement"
    if old:
        return "pass" if new else "merged_only"
    return "parent_only" if new else "both"


def check(rows,field):
    return all(int(t[field])==1 for t in rows)


def observations(arms,requests):
    pool={}
    for row in arms:
        if row["phase"]!="full":
            continue
        cfg=tuple(row[k] for k in UNIT)
        unit=pool.setdefault(cfg,{})
        arm=row["arm"]
        assert arm not in unit
        unit[arm]=row
        assert int(row["valid"])==int(check([row],"exact") and check([row],"replay"))
    seen=set()
    for row in requests:
        if row["phase"]!="full" or row["scope"]!="all" or not int(row["pr"]):
            continue
        p=int(row["pr"])
        cfg=tuple(row[k] for k in UNIT)
        assert (p,cfg) not in seen
        seen.add((p,cfg))
        old,new=PAIRS[p]
        names=("stock",old,old+"_aa",new)
        group=[pool[cfg][k] for k in names]
        item=dict(zip(UNIT,cfg),pr=p,parent=old,merged=new)
        for col,pair in (("final","visible"),("valid","valid"),("exact","exact"),("same_set","same_set")):
            label=state(*(int(t[col]) for t in group))
            item[col+"_failure"]=label
            assert (label=="pass")==bool(int(row[pair]))
        for col in ("inputs","replay"):
            item[col+"_failure"]=state(*(int(t[col]) for t in group))
        if item["valid_failure"]=="pass":
            assert all(item[k+"_failure"]=="pass" for k in ("exact","same_set","final","inputs","replay"))
        item["hidden"]=int(item["final_failure"]=="pass" and item["valid_failure"]!="pass")
        yield item
    assert seen=={(p,cfg) for p in PAIRS for cfg in pool}


def summarize(cases):
    for p in (*PAIRS,"all"):
        for config in (*CONFIGS,"all"):
            subset=[x for x in cases if (p=="all" or x["pr"]==p) and (config=="all" or x["config"]==config)]
            groups=by(subset,PR_UNIT)
            row=dict(pr=p,config=config,observations=len(subset),settings=len(groups),images=len({x["image_id"] for x in subset}))
            for col in ("final","valid","same_set","exact","inputs","replay"):
                key=col+"_failure"
                totals=Counter(x[key] for x in subset)
                assert set(totals)<=set(STATES)
                for flag in STATES:
                    row[col+"_"+flag]=totals[flag]
                row[col+"_settings"]=sum(any(x[key]!="pass" for x in g) for g in groups.values())
                row[col+"_images"]=len({x["image_id"] for x in subset if x[key]!="pass"})
            row["hidden"]=sum(t["hidden"] for t in subset)
            row["hidden_images"]=len({x["image_id"] for x in subset if x["hidden"]})
            row["only_hidden_settings"]=sum(all(x["final_failure"]=="pass" for x in g)
                                             and any(x["hidden"] for x in g) for g in groups.values())
            assert row["final_settings"]+row["only_hidden_settings"]==row["valid_settings"]
            assert row["final_pass"]-row["valid_pass"]==row["hidden"]
            yield row


def main(dest=RESULTS/"tables"):
    cases=list(observations(read(dest/"nms_model_arms.csv"),read(dest/"nms_model_requests.csv")))
    groups=by(cases,PR_UNIT)
    assert len(cases)==3780 and len(groups)==105 and set(t["model"] for t in cases)==set(MODELS)
    assert all(len(v)==len({x["image_id"] for x in v})==36 for v in groups.values())
    summary=list(summarize(cases))
    assert len(summary)==24
    for name,rows in (("checks",cases),("exclusions",summary)):
        write_csv(dest/f"nms_stock_{name}.csv",rows)
    print("Historical all-site pairs",len(cases),"of which final-only agreement",summary[-1]["hidden"])


if __name__=="__main__":
    main()
