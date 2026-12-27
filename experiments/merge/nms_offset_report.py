"""Localize the first disagreement in each switched #8925 call."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from pathlib import Path
import json
import struct

import numpy as np

from .build import RESULTS
from .nms_offset_plan import SEED,STUDIES,plan
from .nms_validate import source
from .stats import write_csv


def f32(v):
    return struct.unpack("f",struct.pack("f",v))[0]


def area(a):
    return max(0,a[2]-a[0])*max(0,a[3]-a[1])


def rational_iou(boxes):
    a,b=([Fraction(v) for v in row] for row in boxes)
    xy=[fn(x,y) for fn,x,y in zip((max,max,min,min),a,b,strict=True)]
    cross=area(xy)
    total=area(a)+area(b)-cross
    return Fraction(cross,total) if total else Fraction(0)


def verify_pair(rec):
    pair=rec["pair"]
    assert pair["old"]+pair["new"]==1 and 0<=pair["rank"]<rec["info"]["n"]
    assert 0<=pair["tried"]<=min(16,pair["eligible"])
    first=dict(first=pair["first"],rank=pair["rank"],kept_old=pair["old"],kept_new=pair["new"],
               label=pair["label"],offset=pair["offset"],score=pair["score"],tried=pair["tried"],
               matched=int(pair["found"]))
    assert pair["offset"]==f32(f32(rec["maximum"]+1)*pair["label"])
    if not pair["found"]:
        return first
    assert pair["prior_score"]>=pair["score"]
    assert pair["before"]==([0,1] if pair["old"] else [0])
    assert pair["after"]==([0,1] if pair["new"] else [0])
    a,b=pair["original"],pair["translated"]
    assert all(f32(v)==v for p in a+b for v in p)
    assert np.array_equal(np.asarray(a,dtype="f")+np.float32(pair["offset"]),b)
    raw,shifted=map(rational_iou,(a,b))
    threshold=Fraction(f32(rec["info"]["threshold"]))
    changed=(raw>threshold)!=(shifted>threshold)
    follows=(raw<=threshold)==pair["old"] and (shifted<=threshold)==pair["new"]
    return dict(**first,prior=pair["prior"],prior_score=pair["prior_score"],
                score_tie=int(pair["prior_score"]==pair["score"]),native_threshold=float(threshold),
                before_iou=float(raw),after_iou=float(shifted),cross=int(changed),consistent=int(follows),
                boxes=json.dumps(a,separators=(",",":")),moved_boxes=json.dumps(b,separators=(",",":")))


def records(root,label,smoke=False):
    model="faster" if label=="cap" else label
    raw=source(root/f"{label}.jsonl.gz",dict(study=label,model=model,smoke=smoke),SEED+STUDIES.index(label))
    for block,(image,cfg,calls,control) in zip(raw,plan(label,smoke),strict=True):
        start=block[0]
        assert start["config"]==cfg and start["image"]==image
        phases=[t["phase"] for t in block[1:-1]]
        assert phases==sorted(set(phases))
        if not smoke:
            assert sorted(calls)==phases
        for t in block[1:-1]:
            p=t["phase"]
            synthetic=p.startswith("rpn-")
            assert t["kind"]=="probe" and 5000<t["info"]["n"]<=25000
            assert t["direct"]==t["new"] and t["new"]["ordered"] and t["new"]["same_set"]
            assert ("pair" in t)==bool(t["delta"])==bool(not t["old"]["same_set"])
            if smoke:
                if t["delta"]:
                    verify_pair(t)
                continue
            match=start["tensor"]==control["tensor"] and calls[p]["info"]==t["info"]
            oldnew=all(calls[p][q]["indices"]==t[q]["indices"] for q in ("old","new"))
            fields=dict(origin="synthetic" if synthetic else "fresh" if label=="cap" else "original",
                        model=model,slot=int(image["slot"]),image_id=int(image["image_id"]),
                        config=cfg,phase=p,n=t["info"]["n"],ties=t["info"]["ties"],threshold=t["info"]["threshold"],
                        same_inputs=int(match),reproduced=int(oldnew),eligible=int(oldnew and match),
                        limit=t["limit"] if not synthetic else "",prefix=int(t["old"]["prefix"]) if not synthetic else "",
                        final_old=int(control["last"]) if not synthetic else "",
                        exact_old=int(control["exact"]) if not synthetic else "",delta=t["delta"],
                        maximum=t["maximum"],ordered=int(t["old"]["ordered"]),same_set=int(t["old"]["same_set"]),
                        stock_new=int(t["stock"]["ordered"]),moved=int(t["moved"]["ordered"]),
                        moved_set=int(t["moved"]["same_set"]))
            if t["delta"]:
                fields.update(verify_pair(t))
            yield fields


def totals(rows):
    for key in sorted({(t["origin"],t["model"]) for t in rows}|{(t["origin"],"all") for t in rows}):
        origin,m=key
        group=[q for q in rows if q["origin"]==origin and m in ("all",q["model"])]
        keep=[q for q in group if q["eligible"]]
        dif=[q for q in keep if q["delta"]]
        solved=[q for q in dif if q["matched"]]
        yield dict(origin=origin,model=m,calls=len(group),recovered=len(keep),
                   released=sum(q["stock_new"] for q in keep),
                   unordered=sum(1-q["ordered"] for q in keep),changed=len(dif),
                   moved_matches=sum(q["moved"] for q in dif),moved_sets=sum(q["moved_set"] for q in dif),
                   matched=len(solved),tie=sum(q["score_tie"] for q in solved),
                   crossed=sum(q["cross"] for q in solved),consistent=sum(q["consistent"] for q in solved),
                   admitted_changed=sum(1-q["prefix"] for q in dif) if origin!="synthetic" else "",
                   final_changed=sum(1-q["final_old"] for q in dif) if origin!="synthetic" else "",
                   already_same=sum(not q["delta"] and q["moved_set"] for q in keep))


def main(args):
    if args.smoke:
        assert list(records(args.smoke,"cap",True))==[]
        print("Offset diagnostic preflight passed")
        return
    choose=args.study or STUDIES
    rows=[t for label in choose for t in records(RESULTS/"nms_offset",label)]
    print("Recaptured",len(rows),Counter(t["origin"] for t in rows))
    stat=list(totals(rows))
    for t in stat:
        if t["model"]=="all":
            print(t)
    if not args.study:
        write_csv(RESULTS/"tables"/"nms_offset_replays.csv",rows)
        write_csv(RESULTS/"tables"/"nms_offset_counts.csv",stat)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--smoke",type=Path)
    p.add_argument("--study",nargs="+",choices=STUDIES)
    main(p.parse_args())
