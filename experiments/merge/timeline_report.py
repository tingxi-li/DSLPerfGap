"""Observable timing evidence and discussion of tradeoffs in historical reviews."""
from collections import Counter,defaultdict
from itertools import chain
import re

from .account_report import inputs
from .build import HERE
from .design import read
from .graph_report import ROOT
from .stats import write_csv
from .timeline_source import PATH,validate

LABELS = HERE/"timeline_labels.csv"
OBSERVED = {"observed","revised","concern","clear"}
OMIT = {"outside","reference","former","unclear"}
SCREENS = ("snapshot","pre","undated_edit")
PANEL = {"op","model"}


def target(row):
    return (row["period"]=="pre" and row["actor"] in ("submitting","other")
            and any(int(row[k]) for k in ("signal","numeric","timing")))


def interested(row):
    return row["period"] in SCREENS and int(row["signal"])==1


def unpack(x):
    return set(x.split("+")) if x else set()


def match(labels,index):
    coded={}
    for label in labels:
        key=label["record"]
        assert key not in coded
        m=index[key]
        assert interested(m) or target(m) or label["aside"]
        assert bool(label["flags"])==interested(m)==bool(label["description"])==bool(label["lines"])
        assert bool(label["evidence"])==target(m)
        if label["flags"]:
            assert re.fullmatch(r"\d+(?:,\d+)*",label["lines"])
            lines=[int(t) for t in label["lines"].split(",")]
            assert min(lines)>0 and lines==sorted(set(lines))
            allowed=OBSERVED|OMIT
            if m["kind"]=="body":
                allowed=(allowed-{"observed"})|{"residual"}
            assert unpack(label["flags"])<=allowed
        if label["evidence"]:
            assert label["evidence"] in ("relative","pair","single","alternative","unclear","other","query","budget")
            assert bool(label["note"])==(label["level"] in PANEL)==(label["evidence"]!="other")
        else:
            assert not label["note"] and not label["level"]
        if label["additional"]:
            assert target(m) and not label["flags"] and label["note"]
            assert unpack(label["additional"])<=OBSERVED
        coded[key]=m|label
    assert all(k in coded for k,m in index.items() if interested(m) or target(m))
    return coded


def mark(items):
    return set(chain.from_iterable(unpack(r.get("flags","")) | unpack(r.get("additional","")) for r in items))


def summarize(records,labels):
    g=[labels.get(v["record"],v) for v in records]
    body,=[v for v in g if v["period"]=="snapshot"]
    pre=[v for v in g if v["period"]=="pre"]
    unknown=[v for v in g if v["period"]=="undated_edit"]
    eligible=[v for v in pre if target(v)]
    pairs=[v for v in eligible if v["evidence"]=="pair"]
    comparisons=pairs+[v for v in eligible if v["evidence"]=="relative"]
    before=mark(pre)
    undated=mark(unknown)
    snapshot=mark([body])
    public=before|undated|snapshot
    return {
        "comments":len(g)-1,"dated":len(pre),"undated":len(unknown),
        "changed":sum(v["period"]=="changed" for v in g),
        "after":sum(v["period"]=="after" for v in g),
        "screened":len(eligible),"n_numeric":len(comparisons),"n_pairs":len(pairs),
        "numeric":int(bool(comparisons)),"pair":int(bool(pairs)),
        "op_pair":int(any(v["level"]=="op" for v in pairs)),
        "model_pair":int(any(v["level"]=="model" for v in pairs)),
        "other_pair":int(any(v["actor"]=="other" for v in pairs)),
        "submitting_pair":int(any(v["actor"]=="submitting" for v in pairs)),
        "body_residual":int("residual" in snapshot),
        "discussed":int("observed" in before),
        "undated_observation":int("observed" in undated),
        "reported_slow":int(bool(public & {"observed","residual"})),
        "revised":int("revised" in public),
        "clear":int("clear" in public),
        "caution":int(bool(public & {"observed","residual","revised","concern"})),
        "signal":int(any(interested(v) for v in g)),
    }


def ledger():
    records=read(PATH)
    labels=match(read(LABELS),validate(records))
    groups=defaultdict(list)
    for r in records:
        groups[r["url"]].append(r)
    flagged={u:summarize(v,labels) for u,v in groups.items()}
    assert len(flagged)==174
    assert sum(v["screened"] for v in flagged.values())==259
    assert sum(v["n_pairs"] for v in flagged.values())==19
    assert sum(v["n_numeric"] for v in flagged.values())==40
    body={v["url"]:int(v["basis"] in ("pair","gain")) for f in ("claims","review_claims") for v in read(HERE/(f+".csv"))}
    assert set(body)==set(flagged)
    return {u:dict(**v,body_numeric=body[u],new_numeric=int(v["numeric"] and not body[u]))
            for u,v in flagged.items()}


def restrictions(group):
    yield "all", group
    for item in ("body_numeric","numeric","new_numeric","pair","op_pair","model_pair","submitting_pair",
                 "other_pair","body_residual","discussed","undated_observation","reported_slow","revised",
                 "clear","caution","signal"):
        yield item,[r for r in group if r[item]]
    for name in ("reported_slow","caution","signal"):
        yield "drop_"+name,[r for r in group if not r[name]]
    yield "drop_both",[r for r in group if not (r["signal"] or r["caution"])]


def summarize_gate(name,scope,group):
    passed=[r for r in group if r["admitted"]]
    confirmed=[r for r in passed if r["harm"]]
    assert all(v["eligible"] for v in passed)
    return dict(sample=name,scope=scope,attempted=len(group),eligible=sum(v["eligible"] for v in group),
                admitted=len(passed),harm=len(confirmed),
                plus2=sum(r["plus2"] for r in passed),
                repeated=sum(r["repeated"] for r in passed),
                repeated_harm=sum(r["repeated"] for r in confirmed),
                repeated_plus2=sum(r["repeated"]*r["plus2"] for r in passed))


def main(dest=ROOT):
    flags=ledger()
    cases=[]
    counts=[]
    for name,group in inputs(dest):
        joined=[dict(**v,**flags[v["url"]]) for v in group]
        if name in ("inventory","reported_pass"):
            cases.extend(dict(sample=name,**v) for v in joined)
        for scope,part in restrictions(joined):
            counts.append(summarize_gate(name,scope,part))
            if name in ("early","review","reported_pass") and scope in ("all","pair","drop_both","reported_slow"):
                print(name,scope,*(counts[-1][k] for k in ("attempted","admitted","harm")))
    write_csv(dest/"timeline_prs.csv",cases)
    write_csv(dest/"timeline_summary.csv",counts)


if __name__=="__main__":
    main()
