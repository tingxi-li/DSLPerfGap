"""Build the discussion sampling ledger without distributing participant text."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import re

from .build import HERE
from .design import read
from .stats import write_csv


PATH = HERE / "timeline.csv"
NEGATIVE = re.compile(
    r"regress|slow|degrad|wors|underperform|less (?:perf|efficien)|trade[ _-]?off|"
    r"(?:perf(?:ormance)?|speed|throughput|latency|tps)[ _-]?(?:decreas|increas|drop|hurt|hit|issue|bad|poor|lower|loss|impact|overhead|cost|down|penalty)|"
    r"(?:hurt|reduce|lower|affect|worse|impact|bad|poor|decreas\w*|negative|drop\w*|cost|loss|hit)(?:s|ed)? (?:to |the |in |a |on )*(?:perf|speed|throughput|tps)|"
    r"(?:drop|loss|hit|decreas\w*|penalty) (?:of |by )?[~\d][.0-9]*\s*%|"
    r"退化|下降|回退|回归|负优化|变慢|掉速|性能损|更慢|劣化",re.I)
TEST = re.compile(
    r"\b(?:bench|perf|measur|profil|throughput|latenc|tps|qps|tpot|ttft|tokens?[/ ]s|"
    r"end[ -]?to[ -]?end|e2e|timings?|speed|faster|nsight|ncu|nsys)|"
    r"\d[ \t]*(?:ns|[µμum]s|t/s|tok/s)\b|性能|压测|测速|耗时|实测|吞吐|延迟",re.I)
NUMBER = re.compile(r"(?:\d+[.]\d+|\d+ ?(?:[×％%]|x(?![\da-z])|us|ms))",re.I)
URL = re.compile(r"(.*?/pull/\d+)#(issuecomment-|pullrequestreview-|discussion_r)(\d+)$")
KINDS = {"issuecomment-":"issue","discussion_r":"inline","pullrequestreview-":"review"}


def signature(text):
    clean=text.replace("\r","")
    return dict(chars=len(clean),sha256=sha256(clean.encode()).hexdigest(),raw_sha=sha256(text.encode()).hexdigest(),
                signal=int(bool(NEGATIVE.search(clean))),timing=int(bool(TEST.search(clean))),numeric=int(bool(NUMBER.search(clean))))


def landmarks():
    accounts={v["url"]:v for v in read(HERE/"accounts.csv")}
    land={v["url"]:v["landed"] for v in read(HERE/"landing_sources.csv")}
    bodies={v["url"]:v["body_sha"] for f in ("claims","review_claims") for v in read(HERE/(f+".csv"))}
    assert set(accounts)==set(bodies) and len(accounts)==174
    return {u:(v["merged_at"] if int(v["api_merged"]) else land[u],bodies[u]) for u,v in accounts.items()}


def period(created,edited,cutoff):
    if not created:
        return "unknown"
    date=datetime.fromisoformat
    a,b,t=date(created),date(edited or created),date(cutoff)
    assert a<=b
    if a>=t:
        return "after"
    if b>=t:
        return "changed"
    return "pre" if edited else "undated_edit"


def assemble(comments,bodies):
    markers=landmarks()
    assert set(markers)==set(comments)==set(bodies)
    for u,(t,h) in markers.items():
        body=bodies[u]
        assert body["url"]==u
        sig=signature(body["body"] or "")
        assert sig["sha256"]==h
        yield dict(url=u,record=u,cutoff=t,kind="body",period="snapshot",
                   created="",edited="",state="",actor="",**sig)
        for m in sorted(comments[u],key=lambda e:(e["created"],e["url"])):
            link=m["url"]
            match=URL.fullmatch(link)
            assert match and match[1]==u,(u,link)
            when=period(m["created"],m["edited"],t)
            yield dict(url=u,record=link,cutoff=t,kind=KINDS[match[2]],period=when,
                       created=m["created"],edited=m["edited"],state=m["state"],
                       actor=m["actor"],**signature(m["body"]))


def load_records(folder):
    load=lambda f: json.loads((folder/(f+".json")).read_text())
    return load("timeline"),dict(**load("coding"),**load("coding_more"))


def validate(rows):
    index=landmarks()
    keys={}
    for r in rows:
        u,k=r["url"],r["record"]
        assert k not in keys
        keys[k]=r
        assert r["cutoff"]==index[u][0]
        assert all(re.fullmatch("[0-9a-f]{64}",r[k]) for k in ("sha256","raw_sha"))
        assert int(r["chars"])>=0
        assert all(int(r[c]) in (0,1) for c in ("signal","timing","numeric"))
        if int(r["chars"])==0:
            assert not any(int(r[c]) for c in ("signal","timing","numeric"))
            assert r["sha256"]==signature("")["sha256"]
        if k==u:
            assert r["sha256"]==index[u][1] and r["kind"]=="body" and r["period"]=="snapshot"
            assert not any(r[f] for f in ("created","edited","actor","state"))
        else:
            assert r["actor"] in {"submitting","marked_bot","other","unknown"}
            a=URL.fullmatch(k)
            assert a and a[1]==u and KINDS[a[2]]==r["kind"]
            assert period(r["created"],r["edited"],index[u][0])==r["period"]
            assert (r["kind"]=="review")==bool(r["state"])
    assert set(index)=={r["record"] for r in rows if r["kind"]=="body"}
    for d in read(HERE/"discussion.csv"):
        if d["review"].split("#")[0] in index:
            r=keys[d["review"]]
            assert tuple(d[c] for c in ("published","edited","merged","state","sha256"))==tuple(
                r[c] for c in ("created","edited","cutoff","state","raw_sha")),d["review"]
    return keys


def main():
    from argparse import ArgumentParser
    from pathlib import Path
    p=ArgumentParser()
    p.add_argument("--from-records",type=Path)
    a=p.parse_args()
    rows=list(assemble(*load_records(a.from_records))) if a.from_records else read(PATH)
    validate(rows)
    print("Timeline entries",len(rows),dict(Counter(r["period"] for r in rows)))
    if a.from_records:
        write_csv(PATH,rows)


if __name__=="__main__":
    main()
