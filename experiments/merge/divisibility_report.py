"""Divisibility information and fixed-tile performance on Liger #1112."""
from statistics import median

from .build import RESULTS
from .graph_report import ROOT, by
from .group_report import reduce_processes
from .stats import data, pair, write_csv


DIMS = ("cpg","length","width","offset")
ALWAYS = ["old","aa","new","fixed","omit","eight","eight_omit"]
ABLATE = ["x","y","w","xy","xw","yw"]
MATCHES = [("old","aa"), ("old","new"), ("new","fixed"), ("old","fixed"),
           ("fixed","omit"), ("fixed","eight"), ("eight","eight_omit"),
           ("omit","eight_omit")]


def cells(records, short=False):
    assert records[1]["smoke"] == short
    groups = by([r for r in records if "cpg" in r], DIMS)
    assert len(groups) == (3 if short else 64)
    for key, items in groups.items():
        cpg, h, w, d = key
        assert cpg in (2,4,8,16) and w==cpg*h and abs(d)<=32 and w-d==16384
        checks = {i["arm"]:i for i in items if i["kind"]=="check"}
        static = {k:c["launch"] for k,c in checks.items()}
        names = ALWAYS if d else ALWAYS+ABLATE
        assert len(checks)==len(names) and set(names)==set(checks)
        assert static["aa"]==static["old"]
        for k, item in static.items():
            omit = "xyw" if k in ("omit","eight_omit") else k if k in ABLATE else ""
            assert item["block"]==(32768 if k in ("old","new","aa") and d>0 else 16384)
            assert item["warps"]==(8 if k.startswith("eight") else 4)
            expected = "" if w%16 else "".join(i for i in "xyw" if i not in omit)
            assert item["fact"]==expected
        if w%16:
            for a,b in (("fixed","omit"),("eight","eight_omit")):
                assert static[a]["cubin"]==static[b]["cubin"]
        times = [r for r in items if r["kind"]=="time"]
        assert sorted(r["prep"] for r in times)==["evict","repeat"]
        for r in times:
            z = r["samples"]
            assert len(r["order"])==31 and all(sorted(o)==sorted(names) for o in r["order"])
            assert sorted(z)==sorted(names) and all(len(v)==31 for v in z.values())
            for a,b in MATCHES+([("fixed",k) for k in ABLATE] if d==0 else []):
                info, base = static[b], static[a]
                ok = all(checks[k]["passed"] for k in (a,b))
                exact = all(checks[k]["exact"] for k in (a,b))
                meta = ("fact","block","warps","reg","stack","spills","instructions","ldl","stl",
                        "ldg","ldg128","stg","stg128","sass")
                output = dict(**dict(zip(DIMS,key)), run=r["run"], prep=r["prep"],
                              baseline=a, arm=b, valid=int(ok), **pair(z[a],z[b]),
                              cubin=info["cubin"], base_cubin=base["cubin"],
                              **{k:info[k] for k in meta},
                              **{"base_"+k:base[k] for k in meta})
                output["pair_exact_vs_parent"] = int(exact)
                yield output


def contrast(runs):
    value = [r for r in runs if r["baseline"] in ("fixed","eight") and r["arm"] in ("omit","eight_omit")]
    for key, cells in by(value, ("cpg","prep","run","baseline","arm")).items():
        c, prep, j, a, b = key
        center, = [r for r in cells if r["offset"]==0]
        for sign, mode in [(-1,"minus"),(1,"plus")]:
            v = [r for r in cells if r["offset"]*sign>0]
            keep = [r for r in v if r["width"]%16==0]
            rest = [r for r in v if r["width"]%16]
            assert len(keep)==2 and len(rest)==32//c-2
            aligned = median(r["old_us"] for r in keep)
            removed = median(r["new_us"] for r in keep)
            out = dict(cpg=c, prep=prep, run=j, kernel=a, omitted=b, side=mode,
                       valid=int(all(r["valid"] for r in v)), multiples=len(keep), other=len(rest),
                       aligned_us=aligned, removed_us=removed, removal=removed/aligned,
                       center_removal=center["ratio"], center_valid=center["valid"])
            if rest:
                other = median(r["old_us"] for r in rest)
                both = median(r["new_us"] for r in rest)
                same_code = sum(r["base_cubin"]==center["cubin"] for r in rest)
                same_sass = sum(r["base_sass"]==center["sass"] for r in rest)
                out.update(other_us=other, other_removed_us=both, contrast=other/aligned,
                           after_removal=both/removed, matches_center_code=same_code, matches_center_sass=same_sass)
            yield out


def summarize(runs):
    # Preserve the cross-length descriptive comparisons by process. The paired
    # confidence intervals used in the other table stay within an exact input.
    keys = ("cpg","prep","kernel","omitted","side","multiples","other")
    for key, members in by(runs, keys).items():
        assert sorted(r["run"] for r in members)==[0,1,2]
        out = dict(zip(keys,key), valid=min(r["valid"] for r in members),
                   center_valid=min(r["center_valid"] for r in members))
        for name in ("aligned_us","other_us","removed_us","other_removed_us","removal",
                     "center_removal","contrast","after_removal","matches_center_code","matches_center_sass"):
            seq = [r[name] for r in members if name in r]
            if seq:
                out[name] = median(seq)
                out["min_"+name] = min(seq)
                out["max_"+name] = max(seq)
        yield out


def paired_summary(rows):
    # Exactness against parent must hold in all processes, as for validity.
    dims = (*DIMS,"prep","baseline","arm")
    exact = {key:min(v["pair_exact_vs_parent"] for v in seq)
             for key,seq in by(rows,dims).items()}
    for rec in reduce_processes(rows,dims):
        rec["pair_exact_vs_parent"] = exact[tuple(rec[d] for d in dims)]
        yield rec


if __name__=="__main__":
    obs = [r for j in range(3) for r in cells(data(RESULTS/"divisibility"/f"grid-{j}.jsonl.gz"))]
    table = list(paired_summary(obs))
    tested = list(contrast(obs))
    grid = list(summarize(tested))
    write_csv(ROOT/"divisibility_runs.csv",obs)
    write_csv(ROOT/"divisibility.csv",table)
    write_csv(ROOT/"periodic_runs.csv",tested)
    write_csv(ROOT/"periodic.csv",grid)
    assert len(table)==2*(8*64+4*6) and len(grid)==32
    print("Divisibility",len(table),"comparisons",sum(not r["valid"] for r in table),"invalid")
