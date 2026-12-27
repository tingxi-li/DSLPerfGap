"""Separate unit-test equivalence from the extra crossed-implementation experiment."""
from .build import RESULTS
from .graph_report import ROOT,by
from .stats import data,pair,write_csv

KEY = ("b","v","p","phase","distribution","fixed")
COMPARISONS = (("old","new"),("release_old","release_new"),
               ("release_old","old"),("release_new","new"))


def runs(rows):
    for key, records in by(rows,KEY).items():
        measures = [r for r in records if r["kind"]=="time"]
        if not measures:
            continue
        x, = measures
        desc = dict(zip(KEY,key))
        samples = x["samples"]
        checked = [r for r in records if r["kind"]=="check"]
        unit = x["phase"]=="unit"
        tests = [r for r in rows if r["kind"]=="assertion" and
                 all(r[k]==desc[k] for k in ("b","v","p"))]
        assert len(tests)==2
        verdict = {r["arm"]:int(r["passed"]) for r in tests}
        assert sorted(verdict)==["new","old"]
        assert len(checked)==(3 if unit else 50)
        assert len(x["order"])==31
        assert all(sorted(o)==sorted(samples) for o in x["order"])
        assert all(len(v)==31 for v in samples.values())
        aa = pair(samples["old"],samples["aa"])
        calibration = int(1/1.05 <= aa["ratio"] <= 1.05 or abs(aa["delta"]) < 2)
        for baseline,alt in COMPARISONS[:1] if unit else COMPARISONS:
            same = [k for k in checked if k["arm"] in (baseline,alt)]
            assert len(same)==(2 if unit else 20)
            correct = all(c["same"]["passed"] and c["pair"]["passed"] for c in same)
            gate = all(verdict.values()) if unit else True
            change = pair(samples[baseline],samples[alt])
            yield dict(**desc,run=x["run"],baseline=baseline,arm=alt,
                       unit_parent=verdict["old"] if unit else None,
                       unit_merged=verdict["new"] if unit else None,
                       extra_checks=int(correct),valid=int(gate and correct),
                       support_xor=max(c["pair"]["support_xor"] for c in same),
                       tv_max=max(c["pair"]["tv_max"] for c in same),
                       aa_ratio=aa["ratio"],aa_delta=aa["delta"],stable_aa=calibration,
                       **change)


def summary(items):
    fields = (*KEY,"baseline","arm")
    for key,record in by(items,fields).items():
        ordered = sorted(record,key=lambda x:x["run"])
        assert [x["run"] for x in ordered]==[0,1,2]
        y = dict(zip(fields,key))
        unit = y["phase"]=="unit"
        correct = all(x["valid"] for x in ordered)
        checks = ordered[1:]
        lower = min(c["lo"] for c in checks)
        upper = max(c["hi"] for c in checks)
        stable = all(c["stable_aa"] for c in checks)
        y.update(both_assert=int(all(x["unit_parent"] and x["unit_merged"] for x in ordered)) if unit else None,
                 valid=int(correct),stable_aa=int(stable),
                 lower=lower,upper=upper,alert=int(ordered[0]["ratio"]>1.20),
                 harm=int(correct and lower>1.20), harm_aa=int(correct and stable and lower>1.20),
                 gain=int(correct and upper<1/1.10),
                 max_tv=max(r["tv_max"] for r in ordered),worst_xor=max(r["support_xor"] for r in ordered))
        for f in ("ratio","delta","old_us","new_us","lo","hi","aa_ratio"):
            y[f]=(checks[0][f]+checks[1][f])/2
            for j,c in enumerate(ordered):
                y[f+str(j)]=c[f]
        yield y


def validate(rows):
    cfg, = [r for r in rows if r["kind"]=="config"]
    assert not cfg["smoke"]
    assert cfg["base_seed"]==1004109000+100_000_000*cfg["run"]
    assert cfg["test"]=="3e4713703345d01abace9ee84d52d32e8de271b73e93704c8c96d2d9fe49802d"
    assert sum(r["kind"]=="assertion" for r in rows)==2*36
    inputs = [r for r in rows if r["kind"]=="input"]
    assert len(inputs)==80
    for k,g in by(inputs,("distribution","fixed")).items():
        assert len(g)==20
        assert len({x["hash"] for x in g})==(1 if k[1] else 10)
        assert all(r["seed"]==(42 if k[1] else cfg["base_seed"]+r["block"]) for r in g)
        blocks = by(g, ("block",))
        assert set(blocks)=={(j,) for j in range(10)}
        for sub in blocks.values():
            assert sorted(r["phase"] for r in sub)==["direct","graph"]
            assert sub[0]["hash"]==sub[1]["hash"]
    return inputs


def main(root=RESULTS,dest=ROOT):
    measures, inputs = [],[]
    for i in range(3):
        records = data(root/"air_tests"/f"grid-{i}.jsonl.gz")
        inputs.extend(validate(records))
        measures.extend(runs(records))
    for key,items in by(inputs,("distribution","fixed")).items():
        assert len({y["hash"] for y in items})==(1 if key[1] else 30)
    combined = list(summary(measures))
    assert len(combined)==36+4*2*2*2
    for tag,rows in [("runs",measures),("cells",combined)]:
        write_csv(dest/f"air_test_{tag}.csv",rows)
    for (phase,),items in by(combined,("phase",)).items():
        print(phase,len(items),sum(v["valid"] for v in items),sum(v["harm"] for v in items))


if __name__=="__main__":
    main()
