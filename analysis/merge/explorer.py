"""Build an offline A100 decision and case explorer, using only audited CSVs."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = ROOT/"experiments/merge"
TABLES = STUDY/"results/tables"
OUT = ROOT/"work/merge-explorer.html"
FIXED = ["minimum", "maximum", "extremes", "boundary", "path"]
CHANNELS = ["ratio", "lo", "hi", "old_us", "new_us", "delta", "delta_lo"]


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


LATER = {"ggml":9, "ort":20, "aten":8, "lanes":7, "lm":8}


def caption(group, q):
    def select(*keys):
        return " ".join(str(q[k]) for k in keys if q[k] not in ("", "[]"))
    if group=="ggml":
        desc = "×".join(q[k] for k in ("n","m","y","z"))
        return f'{desc} s={q["stride"]} k={q["k"]} {q["dist"]}'
    if group=="ort":
        tail = select("extra","opt","dtype","dist")
        return f'{q["shape"]}→{q["out"]} {tail} +{q["offset"]}'
    if group=="aten":
        dims = f'{q["m"]}×{q["n"]}'
        if q["op"]=="group":
            dims += f'×{q["spatial"]} g={q["groups"]}'
        return dims+" "+select("dtype","layout")
    if group=="lanes":
        return select("shape","params","dtype","layout","values")
    assert group=="lm"
    p=json.loads(q["params"])
    parts=[]
    for k in ("q","prefix"):
        v=p[k]
        if not v:
            continue
        word = str(v[0]) if len(v)==1 else (
            f"{v[0]}×{len(v)}" if len(set(v))==1 else "["+",".join(map(str,v))+"]")
        parts.append(k+"="+word)
    if q["op"] not in ("expert","sample"):
        parts.extend([select("layout"),f'h={p["h"]}/{p["kv"]}'])
        if p["page"]:
            parts.append(f'page={p["page"]}')
        if p["bits"]:
            parts.append(f'INT{p["bits"]}')
        if p["residual"]:
            parts.append("residual")
        if not p["causal"]:
            parts.append("noncausal")
    else:
        parts.append(f'k={p["h"]}')
    parts.append(f'd={p["dim"]}')
    if p["dv"] and p["dv"]!=p["dim"]:
        parts.append(f'dv={p["dv"]}')
    return " ".join(parts)+" "+select("dtype","values")


def extension(folder, group):
    phase="direct" if group=="ggml" else "graph"
    gate="anchor" if group=="ggml" else "dev"
    def load(s):
        for q in rows(folder/(group+"_"+s+".csv")):
            if (q.get("queries","all")=="all" and q.get("phase",phase)==phase and
                    q.get("relation","primary")=="primary"):
                yield q
    entries=defaultdict(list)
    runs={(q["pr"],q["index"],int(q["run"])):q for q in load("runs")}
    refs=STUDY/(group+("_pairs" if group=="lm" else "_revisions")+".csv")
    origin={x["pr"]:x for x in rows(refs)}
    for q in load("cells"):
        if q["core"]=="1":
            entries[q["pr"]].append(q)
    assert len(entries)==LATER[group]
    seen=set()
    for g in load("gates"):
        if g["gate"]!=gate:
            continue
        p=g["pr"]
        assert p not in seen and p.isdecimal()
        seen.add(p)
        records=entries[p]
        anchor,=[q for q in records if q["dev"]=="1"]
        assert len(records)==17
        source=(("body" if int(anchor["public"]) else "repository" if int(anchor["repo"]) else "proxy")
                if group=="ggml" else g["anchor"] if group=="ort" else g["evidence"])
        items=[]
        for q in records:
            i=q["index"]
            valid=int(q["valid"])
            ranks=[int(q[k] or 0) for k in FIXED]
            row=[int(i),caption(group,q),q["stratum"],int(q["dev"]),valid,ranks]
            if valid:
                vals=[[float(runs[p,i,j][k]) for k in CHANNELS] for j in range(3)]
                assert all(all(math.isfinite(t) for t in x) for x in vals)
                assert float(q["ratio0"])==vals[0][0]
                assert bool(int(q["harmed"]))==(min(z[1] for z in vals[1:])>1.20)
                row.extend([vals,float(q["seconds0"]),int(q["exact"]) if q.get("exact") else None,None])
            items.append(row)
        assert len({q[0] for q in items})==len({q[1] for q in items})==17,(group,p,items)
        for j in range(len(FIXED)):
            assert sorted(c[5][j] for c in items if not c[3])==list(range(1,17))
        eligible=bool(int(g.get("eligible",g["complete"])))
        assert not eligible or all(c[4] for c in items)
        assert int(g["primary"])==int(eligible and 1/float(anchor["ratio0"])>=1.1)
        url=origin[p]["url"]
        assert re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+/pull/"+p,url)
        yield dict(uid=group+"-"+p,pr=int(p),project=g["project"],url=url,
                   series=group,operation=origin[p]["op"],source=source,items=items,
                   eligible=eligible,scope="Git · "+("直接计时" if phase=="direct" else "图回放"))
    assert seen==set(entries)


def payload(folder=TABLES):
    changes, cells = rows(folder/"prs.csv"), rows(folder/"pairs.csv")
    native = rows(folder/"native_cells.csv")
    native_times = {(r["id"],r["index"],r["run"]): r for r in rows(folder/"native_measurements.csv")}
    for c in native:
        for k in range(3):
            c["delta_lo"+str(k)] = native_times[c["id"],c["index"],str(k)]["delta_lo"]
    cells.extend(native)
    changes.extend(rows(folder/"native_prs.csv"))
    replica = folder/"replication"
    if (replica/"prs.csv").exists():
        changes.extend(rows(replica/"prs.csv"))
        cells.extend(rows(replica/"pairs.csv"))
    short = {(r["id"], r["index"]): int(r["position"]) for r in rows(STUDY/"quick.csv")}
    members = defaultdict(list)
    for c in cells:
        valid = int(c["valid"])
        entry = [int(c["index"]), c["name"], c["stratum"], int(c["dev"]), valid,
                 [int(c[k]) for k in FIXED]]
        if valid:
            vals = [[float(c[k+str(j)]) for k in CHANNELS] for j in range(3)]
            assert all(all(math.isfinite(v) for v in z) for z in vals)
            assert min(row[1] for row in vals[1:]) > 0
            pos = short.get((c["id"], c["index"])) if c["study"] == "cohort" else None
            entry.extend([vals, float(c["seconds0"]), int(c["exact"]), pos])
        members[c["study"],c["id"]].append(entry)

    origin = defaultdict(dict)
    key = lambda x: (x["id"],x["index"])
    tx = {(*key(x),x["run"]): x for x in rows(folder/"transport_runs.csv")}
    bound = {key(r):r for r in rows(folder/"transport_bounds.csv")}
    for r in rows(folder/"transport_cases.csv"):
        i,j=key(r)
        assert r["stable"]==r["valid"]=="1"
        z=bound[i,j]
        values={k:[[float(tx[i,j,str(a)][k+"_"+f]) for f in
                   ("ratio","lo","hi","old_us","new_us","delta","delta_lo")] for a in range(3)]
                for k in ("task","git")}
        origin["cohort-"+i][j]=dict(**values,after=int(r["after_exact"]),
                                     before=int(r["before_exact"]),
                                     bounds=[float(z["transfer_lo"]),float(z["transfer_hi"])])
    assert len(tx)==213 and len(origin)==6 and sum(map(len,origin.values()))==71
    result = []
    for pr in changes:
        items = members[pr["study"],pr["id"]]
        complete = all(c[4] for c in items)
        assert int(complete) == int(pr["complete"]) and items
        assert re.fullmatch(r"https://github\.com/[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+/pull/\d+", pr["url"])
        dev = [c for c in items if c[3]]
        assert dev
        if complete:
            for k in range(len(FIXED)):
                assert sorted(c[5][k] for c in items if not c[3]) == list(range(1, len(items)-len(dev)+1))
        native_pr = pr["study"] == "native"
        source = ("proxy" if int(pr["proxy"]) else "table") if native_pr else pr["source"]
        name = "native" if pr.get("independent") == "1" else "check" if native_pr else pr["series"]
        result.append(dict(uid=pr["study"]+"-"+pr["id"], pr=int(pr["pr"]), project=pr["project"],
                           url=pr["url"], series=name, scope=pr.get("scope","Git CUDA"),
                           operation=pr["operation"], source=source, items=items,
                           match=origin.get(pr["study"]+"-"+pr["id"])))
        if result[-1]["match"]:
            assert set(map(int,result[-1]["match"]))=={item[0] for item in items}
    assert len(result) == len({x["uid"] for x in result}) == len(members)
    for group in LATER:
        if (folder/(group+"_gates.csv")).exists():
            result.extend(extension(folder,group))
    assert len(result)==len({x["uid"] for x in result})==1+len({x["url"] for x in result})
    return result


RULES = ["alert", "verify", "resume"]
COMPARE = ["found", "open", "repeat_calls", "seconds", "over", "started"]
FRAMES = dict(zip("IJKLM", LATER, strict=True))


def charges(data, folder):
    """Attach exact no-replacement averages. Fixed costs are replayed by the browser."""
    index = {p["url"]:p for p in data if p["series"] in LATER}
    if not (folder/"charge_summary.csv").is_file():
        return
    covered = set()
    for row in rows(folder/"charge_menus.csv"):
        p = index[row["url"]]
        assert p["series"] == FRAMES[row["frame"]]
        covered.add(p["series"])
        i = int(row["index"])
        q, = (t for t in p["items"] if t[0]==i)
        assert q[4] and not q[3] and q[5]==[int(row[k]) for k in FIXED]
        v = q[6]
        assert (v[0][0] > 1.2) == bool(int(row["alarm"]))
        assert all(a[1]>1.2 for a in v[1:]) == bool(int(row["harmed"]))
        assert (v[0][0]>1.2 and v[0][5]>2) == bool(int(row["alarm2"]))
        assert all(a[1]>1.2 and a[6]>2 for a in v[1:]) == bool(int(row["harm2"]))
        cost = [int(row["cost_ns"+str(j)]) for j in range(3)]
        assert cost[0] == round(q[7]*1e9) and all(0<x<2**46 for x in cost)
        assert i not in p.setdefault("ns", {})
        p["ns"][i] = cost
    for r in rows(folder/"charge_decisions.csv"):
        if r["policy"] != "uniform":
            continue
        p = index[r["url"]]
        key = ("a" if r["target"]=="plus2" else "r")+r["unit"][0]+format(float(r["budget"]), "g")
        group = p.setdefault("randomCost", {}).setdefault(key, [None]*len(RULES))
        j = RULES.index(r["rule"])
        assert group[j] is None
        group[j] = [float(r[k]) for k in COMPARE]
    for p in index.values():
        dev, = [t for t in p["items"] if t[3]]
        if p["series"] not in covered:
            continue
        gate = p["eligible"] and 1/dev[6][0][0]>=1.10
        assert gate == ("ns" in p) == ("randomCost" in p)
        if gate:
            assert len(p["ns"]) == 16 and len(p["randomCost"]) == 14
            assert all(all(v) for v in p["randomCost"].values())


def attach_evidence(data,folder):
    """Public artifacts stay fixed when the simulated gate is changed."""
    account={v["url"]:v for v in rows(STUDY/"accounts.csv")}
    a=rows(STUDY/"claims.csv")
    b=rows(STUDY/"review_claims.csv")
    claim={v["url"]:v for v in a+b}
    assert len(a)==122 and len(b)==52 and len(account)==len(claim)==174
    assert account.keys()==claim.keys()
    comparison={}
    if (folder/"review_panels.csv").is_file():
        panels=rows(folder/"review_panels.csv")
        comparison={v["url"]:v for v in panels}
        assert len(panels)==len(comparison)==16
    seen=set()
    for p in data:
        url=p["url"].replace("/rapidsai/cuml/","/NVIDIA/cuml/")
        ref=claim[url]
        member=account[url]
        merged=int(member["api_merged"])
        assert merged==int(ref.get("api_merged",1))
        assert int(ref["pr"])==p["pr"] and re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+/pull/\d+",url)
        landed=member["api_commit"] if merged else ref["new"]
        assert re.fullmatch("[0-9a-f]{40}",landed)
        if "new" in ref:
            assert ref["new"]==landed
        event=dict(url=url,merged=merged,date=member["merged_at"][:10],commit=landed,level=ref["level"],
                   basis=ref["basis"],lines=ref["lines"],note=ref["note"],sha=ref["body_sha"],
                   operator=ref.get("operator",""),account=int(member["account"]))
        assert len(event["sha"])==64
        if url in comparison:
            z=comparison[url]
            event["panel"]={k:z[k] for k in ("inputs","reports","metric","reported_pass","speed0","eligible",
                                            "admitted","repeated","exact","alternatives","held_harmed")}
        p["evidence"]=event
        seen.add(url)
    if len(data)==175:
        assert seen==account.keys()


def attach_models(data,folder):
    """A selected review opens the matching deployment set using the canonical URL."""
    by_url={p["evidence"]["url"]:p for p in data if p["series"]!="check"}
    assert len(by_url)==len(data)-1
    for group,name in (("first","transfer_settings"),("later","later_transfer_cases")):
        if not (folder/(name+".csv")).is_file():
            continue
        cases={}
        for t in rows(folder/(name+".csv")):
            if group=="later" and t["rule"]!="primary":
                continue
            url=t["url"]
            if url not in by_url:
                continue
            p=by_url[url]
            assert p["pr"]==int(t["pr"])
            cases.setdefault(url,[]).append(t)
        for url,grouped in cases.items():
            p=by_url[url]
            assert "deployments" not in p
            valid=[v for v in grouped if v["status"]=="eligible"]
            view="eligible" if valid else grouped[0]["status"]
            p["deployments"]=dict(series=group,selection=view,total=len(grouped),eligible=len(valid))
        if len(data)==175:
            assert len(cases)==(13 if group=="first" else 8)
            assert len(set(by_url[u]["pr"] for u in cases))==len(cases)


def subset_budgets(folder):
    if not (folder/"width_bounds.csv").exists():
        return []
    fields=("method","k","rule")
    def key(v):
        return tuple(v[j] for j in fields)
    bounds={key(v):v for v in rows(folder/"width_bounds.csv")}
    out=[]
    for t in rows(folder/"width_summary.csv"):
        if t["scope"]!="later":
            continue
        assert not int(t["silent_count"]) and int(t["prs"])==39 and (t["rule"]!="mean" or float(t["missed"])<=5)
        r=bounds.pop(key(t))
        assert all(t[h]==r[h] for h in ("other_blocked","blocked","harm"))
        out.append(dict(k=int(t["k"]),method=t["method"],rule=t["rule"],harm=int(t["harm"]),
                        threshold=float(r["threshold"]),upper=float(r["upper"]),
                        **{h:float(t[h]) for h in ("other_blocked","missed","visible","unselected","blocked")}))
    assert len(out)==144 and not bounds
    return out


def build(out=OUT, folder=TABLES):
    data = payload(folder)
    attach_evidence(data,folder)
    attach_models(data,folder)
    charges(data, folder)
    html = (HERE/"explorer.html").read_text()
    obj = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    table=json.dumps(subset_budgets(folder),separators=(",",":"),allow_nan=False)
    html=html.replace("%%widthview%%",(HERE/"width_view.html").read_text()).replace("%%widthdata%%",table)
    css="\n".join((HERE/(k+".css")).read_text() for k in ("explorer","width_view"))
    for field, value in [("style", css),
                         ("script", (HERE/"explorer.js").read_text().replace(
                            "/* cost */", (HERE/"replay.js").read_text()).replace(
                            "/* aggregate */", (HERE/"aggregation.js").read_text()).replace(
                            "/* width */", (HERE/"width_view.js").read_text())),
                         ("rows", obj)]:
        token = "%%"+field+"%%"
        assert html.count(token) == 1
        html = html.replace(token, value)
    assert "%%" not in html
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    print(out, len(data), "comparisons", sum(len(r["items"]) for r in data), "cases", out.stat().st_size, "bytes")


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--out", type=Path, default=OUT)
    build(cli.parse_args().out)
