"""Match K3d request and graph evidence to K3b/c without averaging over repeated texts."""
from .design import read
from .graph_report import ROOT
from .stats import write_csv


def key(t):
    return tuple(t[f] for f in ("dtype","n","q","run","request","doc"))


def matched(left,right):
    assert left["ids"]==right["ids"] and left["token_hash"]==right["token_hash"]
    assert left["digest_model"]==right["model_sha"] and left["digest_source"]==right["eager"]
    return int(left["prefix_hash"]==right["prefix_hash"])


def unique(rows,fields):
    rows=list(rows)
    out={tuple(t[k] for k in fields):t for t in rows}
    assert len(rows)==len(out)
    return out


def main(dest=ROOT):
    def series(group):
        for study in ("score_path","score_fp"):
            for t in read(dest/(study+"_"+group+".csv")):
                if t["model"]=="qwen":
                    yield dict(**t,source=study)
    def tests(inputs,arm):
        return (t for t in inputs if t["arm"]==arm and t.get("phase","full")=="full")
    record=list(series("records"))
    early={key(t):t for t in record}
    assert len(early)==len(record)==26*9
    chk=("index","run","request","doc")
    ref=unique(tests(series("checks"),"default"),("source",*chk))
    now=unique(tests(read(dest/"sdpa_internal_checks.csv"),"stock"),chk)
    seen=unique(tests(series("nodes"),"default"),("source","index","run"))
    pairs=[]
    for z in read(dest/"sdpa_internal_records.csv"):
        other=early.get(key(z))
        if not other:
            assert z["n"]=="1025" and z["q"] in ("2","1024")
            continue
        src=other["source"]
        native=now[tuple(z[k] for k in chk)]
        before=ref[(src,*(other[k] for k in chk))]
        nodes=seen[src,other["index"],z["run"]]
        same=matched(z,other)
        pairs.append({**{k:z[k] for k in (*chk,"dtype","n","q","expand","ids","token_hash","hits")},
                      "source":src,"source_index":other["index"],"source_calls":nodes["softmax"],
                      "prefix_match":same,"output_match":int(native["output"]==before["output"]),
                      "route_match":int(z["hits"]==nodes["softmax"])})
    assert len(pairs)==54
    direct=[z for z in pairs if z["expand"]=="0"]
    assert len(direct)==45
    write_csv(dest/"sdpa_matched.csv",pairs)
    print("Matched",len(pairs),"identical requests",sum(v["prefix_match"] for v in pairs),"prefix matches",
          sum(v["output_match"] for v in direct),"exact direct",sum(v["route_match"] for v in direct),"routes")


if __name__=="__main__":
    main()
