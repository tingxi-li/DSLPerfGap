"""Paired timings in PR descriptions and pinned screenshots, joined to disjoint tests."""
from argparse import ArgumentParser
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

from .build import HERE
from .design import read
from .framework_design import source_notes,verify
from .framework_report import labels
from .graph_report import ROOT,by
from .stats import write_csv

PAIRS=HERE/"fw_public_numbers.csv"
# Column numbers exclude an optional leading table delimiter.
TEXT={32396:(3,4),38602:(2,4),38992:(2,4),40941:(2,4),51131:(5,4),72225:(2,3)}


def body_times(pr,txt):
    left,right=TEXT[pr]
    count=0
    for line in txt.splitlines():
        fields=[v.strip() for v in line.strip().strip("|").split("|")]
        if "<!--" in line or len(fields)<=max(left,right) or not any("[" in v for v in fields[:2]):
            continue
        if pr==32396 and "fp32" not in fields[0]:
            continue
        if pr==51131 and count>=4:
            break
        yield tuple(Decimal(fields[i].replace(",","")) for i in (left,right))
        count+=1


def evidence(folder=None):
    notes={x["pr"]:x for x in source_notes() if x["kind"]=="pair"}
    public={(x["pr"],x["public"]):x for x in verify() if x["public"] and x["pr"] in notes}
    meta={int(t["pr"]):t for t in read(HERE/"framework_records.csv")}
    images={(int(t["pr"]),int(t["image"])):t for t in read(HERE/"framework_images.csv")}
    nums=read(PAIRS)
    assert len(nums)==len(public)==90 and len(notes)==11
    assert [(int(t["pr"]),int(t["public"])) for t in nums]==sorted(public)
    for (p,),group in sorted(by(nums,("pr",)).items()):
        pr=int(p)
        name=notes[pr]["where"]
        assert len(group)==notes[pr]["matched"]
        if name=="body":
            source=notes[pr]["url"]
            digest=meta[pr]["body_sha256"]
            if folder:
                body=json.loads((folder/"fmeta"/f"{pr}.json").read_text())["body"]
                assert sha256(body.encode()).hexdigest()==digest
                assert list(body_times(pr,body))==[(Decimal(x["old"]),Decimal(x["new"])) for x in group],pr
        else:
            assert name.startswith("image") and pr not in TEXT
            i=int(name[5:])
            ref=images[pr,i]
            source,digest=ref["url"],ref["sha256"]
            if folder:
                assert sha256((folder/"fpic"/f"{pr}-{i}.png").read_bytes()).hexdigest()==digest
        for row in group:
            c=public[pr,int(row["public"])]
            x,y=map(float,(row["old"],row["new"]))
            assert min(x,y)>0
            yield dict(**c,report_old=row["old"],report_new=row["new"],units=row["units"],
                       public_ratio=y/x,public_speed=x/y,where=name,url=notes[pr]["url"],source=source,hash=digest)


def panels(dest=ROOT):
    cases=list(evidence())
    numbers=[]
    local={(int(t["pr"]),int(t["public"])):t for t in read(dest/"framework_inputs.csv")
           if t["public"]!="0" and t["phase"]=="graph"}
    outcomes={int(t["pr"]):t for t in read(dest/"framework_public.csv")
              if t["kind"]=="pair" and t["phase"]=="graph"}
    assert len(outcomes)==11
    for x in cases:
        c=local[x["pr"],x["public"]]
        assert all(str(x[k])==c[k] for k in ("op","index","m","n","t","mode","inner","k"))
        assert c["valid"]=="1"
        x.update(local_speed0=1/float(c["ratio0"]),local_speed=1/float(c["ratio"]),
                 local_gain=int(c["gain"]),local_strict_gain=int(c["strict_gain"]),
                 local_lower=c["lower"],local_upper=c["upper"])
    for (pr,),bag in sorted(by(cases,("pr",)).items()):
        row=outcomes[pr]
        n=len(bag)
        assert n==int(row["examples"])
        src=labels([r["public_ratio"] for r in bag])
        counts={k:int(row[k]) for k in ("complete","every","primary","guarded","example_strict_gains")}
        record=dict(pr=pr,url=bag[0]["url"],where=bag[0]["where"],examples=n,**counts,
                    shown_speed=src["speed"],shown_worst=1/src["worst"],shown_pass=src["guarded"],
                    shown_every=src["all_pass"],local_worst=1/float(row["worst0"]),
                    **{k:float(row[k]) for k in ("speed0","speed1","speed2")},
                    harm=row["harm"],hits=row.get("harmful_inputs"),robust=row["robust"],worst=row["worst"],
                    worst_index=row["worst_index"])
        record.update(mean=src["passed"]*counts["primary"],paired=src["guarded"]*counts["guarded"],
                      all_pass=src["all_pass"]*counts["every"])
        record.update(repeated=int(record["all_pass"] and all(int(row[f"all_pass{i}"]) for i in (1,2))),
                      strict=int(record["all_pass"] and counts["example_strict_gains"]==n))
        numbers.append(record)
    totals=[]
    for criterion in ("complete","mean","paired","all_pass","repeated","strict"):
        keep=[x for x in numbers if x[criterion]]
        bad=[x for x in keep if int(x["harm"])]
        totals.append(dict(criterion=criterion,admitted=len(keep),harm=len(bad),
                           robust=sum(int(x["robust"]) for x in bad),changes="|".join(str(x["pr"]) for x in bad),
                           examples=sum(x["examples"] for x in keep),held=16*len(keep),hits=sum(int(x["hits"]) for x in keep)))
    write_csv(dest/"fw_published_rows.csv",cases)
    write_csv(dest/"fw_published_panels.csv",numbers)
    write_csv(dest/"fw_published_gates.csv",totals)
    return totals


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--sources",type=Path)
    a=p.parse_args()
    if a.sources:
        print(Counter(x["where"] for x in evidence(a.sources)))
    else:
        for q in panels():
            print(q)
