"""A manual crosswalk from released inputs to merge-time numerical tests.

See TEST_ORIGIN.md. --source checks pinned files and --fetch permits obtaining
upstream Git objects. Analysis itself requires neither repositories nor CUDA.
"""
import argparse
import csv
from collections import defaultdict
from hashlib import sha256
from math import comb
import re
import subprocess

import numpy as np

from .analyze import DEFAULT
from .build import HERE, ENTRIES
from .design import ACTIVE, read
from .policies import first_alarms, uniform_count, FIXED, METRICS
from .quick import QUICK
from .release_record import ROOT, require
from .stats import write_csv


SOURCE = HERE/"test_sources.csv"
KINDS = {"strict": {"tuple"}, "extended": {"tuple", "related"}}
ORDERS = ("linked", "linked_uniform", "original", *FIXED, "uniform")
LIMITS = ("1", "2", "all")


def indices(token):
    if token == "-":
        return []
    out = []
    for item in token.split(","):
        assert re.fullmatch(r"\d+(?:-\d+)?",item)
        parts = item.split("-")
        a, b = int(parts[0]), int(parts[-1])
        assert a <= b
        out.extend(range(a,b+1))
    assert out == sorted(set(out))
    return out


def annotations():
    with (HERE/"test_map.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert {int(r["id"]) for r in rows} == set(ACTIVE)
    assert rows == sorted(rows, key=lambda r: int(r["id"]))
    seen, empty = defaultdict(set), set()
    for r in rows:
        i = int(r["id"])
        assert r["assessment"] and r["file"] and re.fullmatch(r"\d+-\d+", r["lines"])
        assert r["kind"] in ("none", "tuple", "related")
        js = indices(r["cells"])
        assert bool(js) == (r["kind"] != "none")
        assert i not in empty and not seen[i].intersection(js)
        if not js:
            assert not seen[i]
            empty.add(i)
        seen[i].update(js)
    return rows


def source_checks(source=False, record=False, fetch=False):
    """Reproduce cross-links and check full-file bytes. Interpretation is manual."""
    assert not (fetch or record) or source
    if record:
        assert not SOURCE.exists()
    rows = annotations()
    merges = {r["id"]:r for r in read(HERE/"merges.csv")}
    frame = {r["id"]:r["entry"] for r in read(HERE/"frame.csv")}
    quick = {r["id"]:r for r in read(QUICK)}
    verified = [] if record else read(SOURCE)
    if not record:
        assert len(verified)==len(rows)
    result = []
    for n,r in enumerate(rows):
        key = r["id"]
        merge = merges[key]
        rpath = r["file"]
        if rpath == "infra.py":
            repo = "IBM/swe-kernel-bench"
            rev = quick[key]["revision"]
            path = "src/swe_kernel_bench/entries/"+frame[key]+"/infra.py"
        else:
            repo = "/".join(merge["url"].split("/")[3:5])
            rev = merge["merge_commit_sha"]
            path = rpath
        assert re.fullmatch("[0-9a-f]{40}",rev)
        a,b = map(int, r["lines"].split("-"))
        link = f"https://github.com/{repo}/blob/{rev}/{path}#L{a}-L{b}"
        if source:
            if rpath == "infra.py":
                buf = (ENTRIES/frame[key]/"infra.py").read_bytes()
            else:
                require(repo,rev,fetch)
                base = ROOT/repo.split("/")[-1]
                buf = subprocess.check_output(["git","-C",base,"show",rev+":"+path])
            length, digest = len(buf.splitlines()), sha256(buf).hexdigest()
        else:
            length, digest = int(verified[n]["length"]), verified[n]["sha256"]
        assert 0<a<=b<=length, (key, rpath,a,b,length)
        assert re.fullmatch("[0-9a-f]{64}", digest)
        if rpath == "infra.py":
            assert digest == quick[key]["infra"]
        result.append(dict(**r, pr_url=merge["url"], repo=repo,revision=rev,link=link,
                           length=length,sha256=digest))
    if record:
        write_csv(SOURCE,result)
    else:
        assert [{k:str(v) for k,v in row.items()} for row in result] == verified
    return result


def score(cells, candidates, limit, random):
    """Whole-PR truth remains fixed even if a policy can never reach its loss."""
    positions = list(candidates)
    n, k = len(positions), min(limit, len(positions))
    assert len(set(positions))==n and 0<=k<=n
    assert all(not int(r["dev"]) for r in cells.values())
    truth = any(int(r["harmed"]) for r in cells.values())
    alarm = [int(cells[j]["alarm"]) for j in positions]
    label = [int(cells[j]["harmed"]) for j in positions]
    cost = [float(cells[j]["seconds0"]) for j in positions]
    if random:
        z = uniform_count(alarm,label,cost,k)
        # uniform_count has only seen the candidate pool.
        p = z["alarm"]
        z.update(hit=p*truth,miss=(1-p)*truth,false=p*(not truth))
        cover = 1-comb(n-sum(label),k)/comb(n,k)
    else:
        z = first_alarms(np.arange(k)[None,:],alarm,label,cost,"queries",k,truth)
        cover = int(any(label[:k]))
    assert z["located"] <= cover+1e-10 and z["located"] <= z["hit"]+1e-10
    assert abs(z["hit"]+z["miss"]-truth)<1e-10 and z["cases"]<=k+1e-10
    return dict(covered=cover,order="" if random else " ".join(map(str,positions[:k])),**z)


def allocate(p, group, js):
    held = {j:r for j,r in group.items() if not int(r["dev"])}
    n = len(held)
    assert int(p["primary"]) and n == int(p["n_held"]) and n
    assert int(any(int(r["harmed"]) for r in held.values())) == int(p["harm"])
    linked = sorted(js.intersection(held))
    for cap in LIMITS:
        k = len(linked) if cap=="all" else min(int(cap),len(linked))
        for policy in ORDERS:
            if policy.startswith("linked"):
                pool = linked
            elif policy in FIXED:
                pool = sorted(held, key=lambda j:int(held[j][policy]))
                assert [int(held[j][policy]) for j in pool] == list(range(1,n+1))
            else:
                pool = sorted(held)
            random = policy in ("uniform","linked_uniform")
            yield dict(series=p["series"], id=p["id"],pr=p["pr"],url=p["url"],source=p["source"],
                       eligible=n,linked=len(linked),truth=int(p["harm"]),scheduled=k,
                       cap=cap,policy=policy,**score(held,pool,k,random))


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        for pop in (["released", "new"] if r["series"]=="new" else ["released"]):
            for scope,ok in [("all",True),("nonempty",r["linked"]>0),("partial",0<r["linked"]<r["eligible"])]:
                if ok:
                    groups[r["kind"],pop,scope,r["cap"],r["policy"]].append(r)
    for (kind,pop,scope,cap,policy),group in groups.items():
        assert len(group)==len({r["id"] for r in group})
        positive = sum(r["truth"] for r in group)
        yield dict(kind=kind,subset=pop,scope=scope,cap=cap,policy=policy,
                   admitted=len(group),positive=positive,opportunities=sum(r["linked"]>0 for r in group),
                   partial=sum(0<r["linked"]<r["eligible"] for r in group),
                   within_choice=sum(r["scheduled"]<r["linked"] for r in group),
                   **{k:sum(r[k] for r in group) for k in ("eligible","linked","scheduled","covered",*METRICS)})


def main(source=False,record=False,fetch=False,dest=DEFAULT):
    rows = source_checks(source,record,fetch)
    cross = {}
    for r in rows:
        for j in indices(r["cells"]):
            key = (r["id"],j)
            assert key not in cross
            cross[key] = r
    grid = defaultdict(dict)
    for cell in read(dest/"pairs.csv"):
        if cell["study"]=="cohort":
            i, j = cell["id"],int(cell["index"])
            assert j not in grid[i]
            grid[i][j] = cell
    quick = {(r["id"],int(r["index"])) for r in read(QUICK)}
    assert set(cross) | quick <= {(i,j) for i,g in grid.items() for j in g}
    cells, cases, policies = [], [], []
    for p in read(dest/"prs.csv"):
        if p["study"]!="cohort":
            continue
        i = p["id"]
        g = grid[i]
        common = {s:p[s] for s in ("series","id","project","pr","url","source","primary","harm")}
        assert int(p["complete"]) and sorted(g)==list(range(int(p["n"])))
        dev = int(p["dev_index"])
        assert [j for j in g if int(g[j]["dev"])]==[dev]
        for j,r in sorted(g.items()):
            s = cross.get((i,j),{})
            cells.append(dict(**common,index=j,name=r["name"],dev=r["dev"],documented=r["documented"],
                              quick=int((i,j) in quick),alarm=r["alarm"],harmed=r["harmed"],
                              kind=s.get("kind","unknown"),link=s.get("link",""),note=s.get("assessment","")))
        for kind,allow in KINDS.items():
            js = {j for j in g if cross.get((i,j),{}).get("kind") in allow}
            extra = js-{dev}
            cases.append(dict(kind=kind,**common,n=len(g),inside=len(js),dev_inside=int(dev in js),
                              other=len(g)-1,opportunities=len(extra),subset=int(0<len(extra)<len(g)-1),
                              documented=sum(int(g[j]["documented"]) for j in js),
                              quick=sum((i,j) in quick for j in js),
                              positive=sum(int(g[j]["harmed"]) for j in extra),
                              any_confirmed=int(any(int(g[j]["harmed"]) for j in extra)),
                              rows=" ".join(map(str,sorted(extra)))))
            if int(p["primary"]):
                policies.extend(dict(kind=kind,**r) for r in allocate(p,g,js))
    assert len(cases)==len(KINDS)*len(ACTIVE) and len(cells)==sum(len(g) for g in grid.values())
    totals = list(summarize(policies))
    for name, values in [("cells",cells),("prs",cases),("policies",policies),("summary",totals)]:
        write_csv(dest/f"origin_{name}.csv",values)
    for r in totals:
        if r["kind"]=="strict" and r["scope"]=="all" and r["cap"]=="all":
            print(r["subset"],r["policy"],*(round(r[k],3) for k in
                  ("opportunities","positive","scheduled","covered","hit","located","false","seconds")))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source","record","fetch"):
        parser.add_argument("--"+option,action="store_true")
    main(**vars(parser.parse_args()))
