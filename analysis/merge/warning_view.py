"""Link pass-zero requests to the independent deployment classifications."""
from math import isclose

from effect_grid import read_csv

FIELDS={"kv_history":"pr model length chunk","sites":"op pr model size batch",
        "lm_scope":"pr model path batch tokens","awq":"op pr model size batch",
        "air_model":"pr model batch p","lookup":"pr model length pattern"}
REVIEW=("minimum","maximum","extremes","boundary","path","uniform","all")
MEASURED=("local20","local20us","local_band","projected","single_site","complete")


def link(folder,grid):
    by_id={v["case"]:v for v in grid}
    index={v["case"]:v for v in grid if v["series"]=="later"}
    for t in read_csv(folder,"transfer_settings"):
        if t["study"] not in FIELDS or t["pr"]=="4733":
            continue
        s=t["study"]
        fields=FIELDS[s].split()
        case="/".join([s,t["pr"],t["model"],*(t[f] for f in fields if f not in ("pr","model","pattern"))])
        lookup="/".join([s,*(t[f] for f in fields),t["full_arm"]])
        assert lookup not in index
        index[lookup]=by_id[case]
    return index


def load_warnings(folder,other,grid,partial=False):
    if partial and not (other/"deployment_warning_settings.csv").exists():
        return []
    index=link(folder,grid)
    seen=set()
    entries=[]
    for t in read_csv(other,"deployment_warning_settings"):
        z=index[t["key"]]
        tag=(z["case"],t["rule"])
        assert tag not in seen
        seen.add(tag)
        assert all(t[k]==z[k] for k in ("study","pr","status","frame","url","model"))
        assert t["panel"]==z["series"] and int(t["sites"])==z["active"]
        assert t["model_source"]==z["source"] and int(t["comparable"])==int(z["timer"]=="events")
        assert isclose(float(z["full_ratio"]),float(t["confirmed"]))
        if t["rule"]=="primary":
            assert t["label"]==(z["full"] or t["status"])
        if t["admitted"]=="0":
            assert z["gate"]=="below"
            continue
        assert z["gate"]!="below"
        item=dict(key=t["key"],case=z["case"],rule=t["rule"],label=t["label"],
                  changed=bool(int(t["source_changed"])),n=int(t["review_inputs"]))
        for k in ("local_delta","local","old_us","single","full","forecast",
                  *("review_"+qn for qn in REVIEW),*MEASURED):
            item[k]=float(t[k]) if t[k] else None
        assert all(item["review_"+q] in (0,1) or q=="uniform" for q in REVIEW)
        entries.append(item)
    if not partial:
        assert len(seen)==1082 and len(index)==541
    assert len({(v["key"],v["rule"]) for v in entries})==len(entries)
    return entries
