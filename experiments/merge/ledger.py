"""Join PR-level evidence and outcomes, preserving eligibility in each source cohort.

The textual annotation is a sensitivity analysis. No PR, run, shape, selector or
threshold is chosen based on these labels. No network access is needed to check
the recorded joins or recompute the count tables.
"""
from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re

from .build import HERE, RESULTS
from .design import read
from .stats import write_csv

DEST = RESULTS/"tables"
CODE = {"cohort": "A", "history": "B", "dispatch": "C", "lineage": "D",
        "native": "E", "replication": "F"}
COUNT = dict(zip(CODE.values(), (60, 34, 6, 14, 6, 3)))
BODY = {"op", "model", "both"}
BASIS = {"pair", "normalized", "gain"}


def by(rows, field="url"):
    records = {r[field]: r for r in rows}
    assert len(rows) == len(records)
    return records


def frame():
    """Use canonical GitHub URLs across releases and compare Git identities."""
    table = defaultdict(dict)
    by_id = {}
    included = {r["id"] for r in read(HERE/"history_inputs.csv")}
    for name, code in CODE.items():
        for row in read(HERE/(("merges" if code == "A" else name)+".csv")):
            if code == "B" and row["pr"] not in included:
                continue
            if code == "F" and row["include"] != "1":
                continue
            key = row["url"]
            assert code not in table[key]
            table[key][code] = row
            by_id[code, row["id" if code == "A" else "pr"]] = key
        assert sum(code in x for x in table.values()) == COUNT[code]
    duplicates = {k:sorted(x) for k,x in table.items() if len(x)>1}
    assert duplicates == {"https://github.com/vllm-project/vllm/pull/20331": ["A", "E"]}
    assert len(table) == 122
    for item in read(HERE/"additional.csv"):
        assert item["url"] not in table
        table[item["url"]]["followup"] = item
    assert len(table) == 127
    return dict(table), by_id


def canonical(table, bodies):
    heads = by(read(HERE/"ci_heads.csv"))
    comments = defaultdict(int)
    for c in read(HERE/"discussion.csv"):
        u, anchor = c["review"].split("#")
        assert u in table and u.endswith("/"+c["pr"]) and anchor
        assert c["published"] <= (c["edited"] or c["published"]) < c["merged"]
        assert c["merged"] == (heads[u]["merged_at"] if u in heads else table[u]["followup"]["merged"])
        comments[u] += 1
    labels = by(read(HERE/"claims.csv"))
    scan = by(read(HERE/"binding_scan.csv"))
    assert set(labels) == set(scan) == {k for k,v in table.items() if "followup" not in v}
    assert set(heads) == {k for k,v in table.items() if not set(v)&{"F","followup"}}
    for u, studies in table.items():
        number = u.split("/")[-1]
        old = ""
        if u in heads:
            h = heads[u]
            head, merged, new = h["head_sha"], h["merged_at"], h["merge_commit_sha"]
            assert number == h["number"]
        else:
            other, = studies.values()
            head, merged, new = other["head"], other["merged"], other["after"]
        for code, row in studies.items():
            if code == "A":
                assert (head, merged, new) == (row["head_sha"], row["merged_at"], row["merge_commit_sha"])
            else:
                old = row["before"]
                assert row["pr"] == number and row["after"] == new
                assert re.fullmatch("[a-f0-9]{40}", old) and old != new
        for digest in (new, head):
            assert re.fullmatch("[a-f0-9]{40}", digest)
        assert datetime.fromisoformat(merged).tzinfo
        level = basis = ""
        if u in labels:
            claim = labels[u]
            level, basis = claim["level"], claim["basis"]
            assert number == claim["pr"] and level in BODY|{"display","other","-"}
            assert (level in BODY) == (basis in BASIS) and basis in BASIS|{"-"}
            assert claim["body_sha"] == scan[u]["body_sha"]
            if bodies is not None:
                body = (bodies[u]["body"] or "").replace("\r","")
                assert sha256(body.encode()).hexdigest() == claim["body_sha"], u
                assert int(scan[u]["chars"]) == len(body)
                if claim["lines"] != ".":
                    assert all(0 < int(i) <= len(body.splitlines()) for i in re.split("[,-]",claim["lines"]))
        yield dict(url=u, pr=number, repository="/".join(u.split("/")[3:5]),
                   arms="+".join(studies), extra_role=studies.get("followup",{}).get("role",""),
                   head=head, merged=merged, merge_commit=new, git_parent_tested_in_B_to_F_or_extra=old,
                   level=level, basis=basis, selected_reviews=comments[u])


def evidence(revisions, keys, replica):
    observed = {} if replica else by(read(DEST/"ci_observations.csv"),"pr")
    if replica:
        tests = read(DEST/"replication/prs.csv")
        assert all(p["study"] == "replication" for p in tests)
    else:
        tests = read(DEST/"prs.csv")+read(DEST/"native_prs.csv")
    totals = 0
    for p in tests:
        code = CODE[p["study"]]
        url = keys[code,p["id"]]
        if url != p["url"]:
            assert (code, p["id"]) == ("A","78")
        record = revisions[url]
        assert p["pr"] == record["pr"]
        meta = observed.get(url,{})
        level, basis = record["level"], record["basis"]
        native = code == "E"
        complete = int(p["complete"])
        admitted = int(p["primary"] or 0)
        harmful = int(p["harm"] or 0)*admitted
        n = int(p["n_dev"])+int(p["n_held"]) if native else int(p["n"])
        held_harm = int((p["n_harm"] if native else p["n_harm_held"]) or 0)
        assert not admitted or complete
        if admitted:
            assert bool(harmful) == bool(held_harm)
        source = ("proxy" if int(p["proxy"]) else "grid") if native else p["source"]
        repeat = int(p["repeated" if native else "dev_repeat"] or 0)
        series = ("extra" if int(p["independent"]) else "fidelity") if native else p["series"]
        yield dict(arm=code, series=series, id=p["id"], url=url, pr=p["pr"], operation=p["operation"],
                   level=level, basis=basis, dev_source=source, planned=n, complete=complete,
                   valid=int(p["n_valid"]), admitted=admitted, repeated=repeat*admitted, confirmed=harmful,
                   confirmed_inputs=held_harm*admitted, held=int(p["n_held"])*admitted,
                   confirmed_repeat=repeat*harmful, ci_runs=meta.get("actions",""),
                   ci_success=meta.get("action_success",""), job_match_success=meta.get("name_success",""))
        totals += 1
    assert totals == (3 if replica else 120)


def selections(rows):
    """Orthogonal evidence filters. No extrapolation from selected comments."""
    yield "all", rows
    for name, types in (("numeric",BODY), ("operator_included",{"op","both"}),
                        ("model_only",{"model"}), ("missing_comparator",{"-","other","display"})):
        sub = [r for r in rows if r["level"] in types]
        yield name, sub
        if name == "missing_comparator":
            continue
        paired = [r for r in sub if r["basis"] == "pair"]
        yield name+"_pair", paired
        if all(r["series"]=="new" for r in rows):
            yield name+"_pair_table", [r for r in paired if r["dev_source"]=="table"]
    if all(r["series"]=="new" for r in rows):
        for tag, removed in (("exclude_release_pick",{"7068"}),
                             ("exclude_either_copy",{"6818","7068"}),
                             ("exclude_routing_family",{"6818","7068","4955"}),
                             ("exclude_model_proxies",{"5187","13321","20331","20839","2566"})):
            yield tag, [p for p in rows if p["pr"] not in removed]


def collapse(items):
    for code in dict.fromkeys(p["arm"] for p in items):
        sub = [p for p in items if p["arm"] == code]
        splits = ["new","pilot","short"] if code=="A" else ["extra","fidelity"] if code=="E" else ["all"]
        for sample in splits:
            target = [p for p in sub if sample == "all" or p["series"] == sample]
            for kind, part in selections(target):
                fields = ("complete","admitted","repeated","confirmed","confirmed_repeat","held","confirmed_inputs")
                counted = {k:sum(p[k] for p in part) for k in fields}
                yield dict(arm=code, series=sample, filter=kind, prs=len(part), **counted,
                           confirmed_prs=" ".join(p["pr"] for p in part if p["confirmed"]))


def main(replica=False, bodies=None):
    table, keys = frame()
    revisions = by(list(canonical(table, bodies)))
    evidence_rows = list(evidence(revisions, keys, replica))
    counts = list(collapse(evidence_rows))
    dest = DEST
    if replica:
        dest = DEST/"replication"
        from .robustness import multiple
        cells = []
        for c in read(dest/"pairs.csv"):
            if c["id"] == "1746" and int(c["valid"]):
                cells.append({k:int(v) if k in ("documented","harmed") else float(v) if k in
                              ("ratio0","ratio1","ratio2") else v for k,v in c.items()})
        p, = [r for r in read(dest/"prs.csv") if r["id"]=="1746"]
        rows = [multiple(p,cells)] if int(p["complete"]) else []
        write_csv(dest/"nf4_grid.csv", rows)
    else:
        write_csv(DEST/"changes.csv", list(revisions.values()))
    write_csv(dest/"evidence.csv", evidence_rows)
    write_csv(dest/"evidence_counts.csv", counts)
    for c in counts:
        if c["filter"] in ("all","numeric","numeric_pair","operator_included_pair"):
            print(c["arm"],c["series"],c["filter"],c["prs"],c["admitted"],c["confirmed"],c["confirmed_prs"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bodies", type=Path, help="Optional JSON object keyed by canonical PR URL")
    parser.add_argument("--replica", action="store_true")
    args = parser.parse_args()
    main(args.replica, json.loads(args.bodies.read_text()) if args.bodies else None)
