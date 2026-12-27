"""Compare actual first-hit distributions, isolated changes, and the entire selector."""
import argparse
from pathlib import Path
import statistics as st

from .build import RESULTS
from .graph_report import STUDIES, ROOT, by, graph_study
from .stats import data, write_csv


def report(dest):
    settings=("model","chunks","threshold")
    STUDIES["vmoba"]=settings
    d=graph_study("vmoba",dest=dest)
    raw=[]
    for f in sorted((RESULTS/"vmoba").glob("*.jsonl.gz")):
        for x in data(f):
            if x["kind"]=="path":
                raw.append({k:v for k,v in x.items() if k not in ("s","kind")})
    dist=by(raw,settings)
    assert len(dist)==12 and all(len(g)==18 for g in dist.values())
    rows=[]
    for key,values in by(d["summary"],settings).items():
        full={x["arm"]:x for x in values if x["phase"]=="full"}
        assert set(full)=={"aa","new","any","argmax","torch"}
        valid=all(x["valid"] for x in values)
        group=dist[key]
        count=group[0]["chunks"]
        positions=count*12*4096
        context=dict(**dict(zip(settings,key)),valid=int(valid),contiguous=int(all(x["contiguous"] for x in group)),
                     unres_pct=100*sum(x["never"] for x in group)/(18*12*4096),
                     selected_pct=100*st.median(x["selected"] for x in group)/positions,
                     hits_pct=100*st.median(x["density"] for x in group),
                     first_mean=st.median(x["first_mean"] for x in group), old_us=full["new"]["old_us"])
        for arm in ("new","any","argmax","torch","aa"):
            x=full[arm]
            for k in ("ratio","delta","lower","upper","material","exact"):
                context[f"{arm}_{k}"]=x[k]
        context["interaction_us"]=full["new"]["delta"]-full["any"]["delta"]-full["argmax"]["delta"]
        for prep in ("evict","repeat"):
            z={x["phase"]:x for x in values if x["prep"]==prep and x["arm"]=="new"}
            assert set(z)=={"any","argmax"}
            gap=sum(x["delta"] for x in z.values())
            row=dict(**context,prep=prep,predicted_us=gap,error_us=gap-full["new"]["delta"])
            for name,x in z.items():
                for k in ("ratio","delta","old_us","lower","upper","harm20","gain10","exact"):
                    row["local_"+name+"_"+k]=x[k]
            rows.append(row)
    assert len(rows)==24
    write_csv(dest/"vmoba_paths.csv",raw)
    write_csv(dest/"vmoba_transfer.csv",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dest",type=Path,default=ROOT)
    report(p.parse_args().dest)
