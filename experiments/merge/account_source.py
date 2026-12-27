"""Generate source-group labels without publishing GitHub user identities."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import re

from .build import HERE
from .design import read
from .stats import write_csv

INDEX=HERE/"accounts.csv"
FIELDS=("head_sha","merge_commit_sha","merged","merged_at")


def labels(records):
    # Numerical IDs, not display names or commit signatures.
    groups={}
    for url,t in sorted(records.items()):
        i=t.get("account",t.get("user",{}).get("id"))
        assert isinstance(i,int) and i>0 and t["url"]==url and int(url.split("/")[-1])==t["number"]
        label=groups.setdefault(i,len(groups)+1)
        yield dict(url=url,account=label,head_sha=t["head_sha"],api_commit=t["merge_commit_sha"],
                   api_merged=int(t["merged"]),merged_at=t["merged_at"])


def verify(data):
    from .ledger import by,frame
    items=by(data)
    early,_=frame()
    late=by(read(HERE/"review_claims.csv"))
    heads=by(read(HERE/"ci_heads.csv"))
    full={u for u,t in early.items() if "followup" not in t}
    assert len(items)==174 and set(items)==full|set(late)
    assert sum(int(x["api_merged"]) for x in data)==159
    assert [t["url"] for t in data]==sorted(items)
    order=list(dict.fromkeys(int(z["account"]) for z in data))
    assert order==list(range(1,len(order)+1))
    for u,v in items.items():
        assert re.fullmatch(r"https://github\.com/[^/]+/[^/]+/pull/[0-9]+",u)
        for k in ("head_sha","api_commit"):
            assert re.fullmatch(r"[0-9a-f]{40}",v[k])
        assert bool(v["merged_at"])==bool(int(v["api_merged"]))
        if u in heads:
            h=heads[u]
            assert all(v[k]==h[k] for k in ("head_sha","merged_at"))
            assert v["api_commit"]==h["merge_commit_sha"]
        elif u in full:
            h=early[u]["F"]
            assert (v["head_sha"],v["merged_at"],v["api_commit"])==(h["head"],h["merged"],h["after"])
        else:
            assert v["api_merged"]==late[u]["api_merged"]
            if int(v["api_merged"]):
                assert v["api_commit"]==late[u]["new"]
            else:
                assert late[u]["frame"] in ("K","L")
    assert len({items[t["url"]]["account"] for t in late.values() if t["frame"]=="M"})==1
    groups=Counter(int(p["account"]) for p in data)
    return items,groups


def main():
    cli=ArgumentParser()
    cli.add_argument("--records",type=Path,help="URL keyed get_pr_info results")
    cli.add_argument("--previous",type=Path,nargs="+")
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    if args.records:
        source=json.loads(args.records.read_text())
        if args.previous:
            earlier={}
            for file in args.previous:
                earlier.update(json.loads(file.read_text()))
            assert set(earlier)==set(source)
            for u,x in source.items():
                assert all(x[k]==earlier[u][k] for k in FIELDS)
        tagged=list(labels(source))
        if args.write:
            assert args.previous
            write_csv(INDEX,tagged)
        else:
            assert read(INDEX)==[{k:str(v) if v is not None else "" for k,v in p.items()} for p in tagged]
    else:
        assert not args.write and not args.previous
    items,groups=verify(read(INDEX))
    print(len(items),"PRs",len(groups),"accounts",sorted(Counter(groups.values()).items()))


if __name__=="__main__":
    main()
