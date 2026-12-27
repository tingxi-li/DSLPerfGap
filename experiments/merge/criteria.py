"""Joint absolute and relative threshold sensitivity within the same input."""
from math import isfinite

from .design import read
from .frontier import LEGACY,ROOT
from .graph_report import by
from .stats import write_csv

RATIOS=(1.10,1.20,1.50,2.)
FLOORS=(None,2,5,10,20)


def cell(row,native):
    def number(field,run):
        original=field+str(run)
        if original in row and row[original] not in ("",None):
            x=float(row[original])
        else:
            assert row["frame"]=="E" and field=="delta_lo"
            raw=native[row["identifier"],str(row["index"]),str(run)]
            assert raw["url"]==row["url"] and float(raw["ratio"])==float(row["ratio"+str(run)])
            x=float(raw[field])
        assert isfinite(x)
        return x
    relative,absolute=[min(number(f,r) for r in (1,2)) for f in ("lo","delta_lo")]
    assert relative>0 and (relative>1.20)==bool(int(row["harmed"]))
    assert (relative>1.20 and absolute>2)==bool(int(row["harm2"]))
    return int(row["index"]),relative,absolute


def effect(points,ratio,minimum):
    assert points and len({j for j,x,d in points})==len(points)
    rates={j for j,x,d in points if x>ratio}
    deltas={j for j,x,d in points if minimum is None or d>minimum}
    passed=rates&deltas
    return dict(loss=int(bool(passed)),cells=len(passed),
                indices=" ".join(map(str,sorted(passed))),
                separate=int(bool(rates) and bool(deltas)),
                excess=int(bool(rates) and bool(deltas) and not passed))


def thresholds(cards,observations,native):
    cases=by(observations,("frame","url"))
    for p in cards:
        if not int(p["admitted"]):
            continue
        label={k:p[k] for k in ("url","frame","repository","pr","repeated","selected")}
        items=cases.pop((p["frame"],p["url"]))
        assert all(i["selected"]==p["selected"] for i in items)
        assert len(items)==int(p["n"])
        points=[cell(t,native) for t in items]
        for ratio in RATIOS:
            for cutoff in FLOORS:
                v=effect(points,ratio,cutoff)
                if ratio==1.20 and cutoff is None:
                    assert v["loss"]==int(p["harm"]) and v["cells"]==int(p["losses"])
                if ratio==1.20 and cutoff==2:
                    assert v["loss"]==int(p["plus2"])
                yield dict(**label,ratio=ratio,minimum=cutoff if cutoff else "none",n=len(points),**v)
    assert not cases


def summarize(items):
    for (rate,limit),rows in by(items,("ratio","minimum")).items():
        assert len(rows)==len({(q["frame"],q["url"]) for q in rows})
        pooled=[t for t in rows if int(t["selected"])]
        assert len(pooled)==len({q["url"] for q in pooled})
        for name in ("inventory","early","review",*sorted({x["frame"] for x in rows})):
            membership=LEGACY if name=="early" else "IJKLM" if name=="review" else name
            source=pooled if name in ("inventory","early","review") else rows
            group=[t for t in source if name=="inventory" or t["frame"] in membership]
            for gate in ("admitted","repeated"):
                eligible=[v for v in group if gate=="admitted" or int(v["repeated"])]
                positive=[v for v in eligible if v["loss"]]
                tallies={k:sum(x[k] for x in eligible) for k in ("n","cells","separate","excess")}
                assert len(positive)==tallies["separate"]-tallies["excess"]
                yield dict(subset=name,gate=gate,ratio=rate,minimum=limit,admitted=len(eligible),
                           harm=len(positive),repositories=len({q["repository"] for q in positive}),**tallies)


def main(dest=ROOT):
    rows=lambda name:read(dest/(name+".csv"))
    cards=rows("frontier_inventory")
    common={q["url"]:q for q in rows("confirmation_cards")}
    for c in cards:
        if int(c["selected"]):
            q=common.pop(c["url"])
            assert all(c[k]==q[k] for k in ("frame","admitted","harm","repeated","losses","plus2"))
    assert not common
    native={(v["id"],v["index"],v["run"]):v for v in rows("native_measurements")}
    items=list(thresholds(cards,rows("confirmation_inputs"),native))
    result=list(summarize(items))
    check={q["subset"]:q for q in rows("frontier_counts")}
    for t in result:
        prior=check[t["subset"]]
        assert t["admitted"]==int(prior[t["gate"]]), (t,prior)
        if t["ratio"]==1.20 and t["minimum"]=="none":
            assert t["harm"]==int(prior["harm" if t["gate"]=="admitted" else "repeated_harm"])
        if t["gate"]=="admitted":
            assert t["n"]==int(prior["queries"])
            if t["ratio"]==1.20 and t["minimum"]==2:
                assert t["harm"]==int(prior["plus2"])
    write_csv(dest/"criteria_prs.csv",items)
    write_csv(dest/"criteria_counts.csv",result)
    print("Threshold ledger",len(items),"individual decisions and",len(result),"counts")


if __name__=="__main__":
    main()
