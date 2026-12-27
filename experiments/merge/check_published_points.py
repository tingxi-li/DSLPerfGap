"""Confirm the estimate correction on the three later PRs and the untouched assignments."""
import csv
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
PRIOR=HERE/"provenance"/"published_models_v1"
TABLE=HERE/"results"/"tables"
P={"11053","46170","122970"}


def read(name,folder=TABLE):
    with (folder/(name+".csv")).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def main():
    h=sha256((PRIOR/"published_deployments.csv").read_bytes()).hexdigest()
    assert h=="de0020130ab9307a9343bb0fab5cbc5a6cec938922c46bccf4a22aaef0eb9993"
    assert read("published_models")==read("published_models",PRIOR)
    a={v["setting"]:v for v in read("published_estimates")}
    visits={(v["case"],v["run"]):v for v in read("later_transfer_runs") if
            v["pr"] in P and v["base"]=="old" and v["effect"]=="full"}
    assert len(a)==128 and len(visits)==384
    original=read("published_deployments",PRIOR)
    assert len(original)==552
    differences=[]
    for v,u in zip(original,read("published_deployments"),strict=True):
        assert set(v)==set(u) and all(v[k]==u[k] for k in u if k not in ("ratio","pct"))
        if v["pr"] not in P:
            assert v==u
            continue
        t=a.pop(v["setting"])
        assert all(t[k]==v[k] for k in ("pr","model","setting","status","eligible"))
        r=[float(visits.pop((v["setting"],str(k)))["ratio"]) for k in range(3)]
        assert r==[float(t["ratio"+str(i)]) for i in range(3)]
        if v["eligible"]!="1":
            assert v==u and not t["confirmed"] and not t["change_pp"]
            continue
        assert r[0]==float(v["ratio"]) and mean(r[1:])==float(u["ratio"])==float(t["confirmed"])
        assert isclose(float(u["pct"]),100*(mean(r[1:])-1),abs_tol=1e-12)
        d=float(u["pct"])-float(v["pct"])
        assert isclose(d,float(t["change_pp"]),abs_tol=1e-12) and d!=0
        differences.append(abs(d))
    assert not a and not visits and len(differences)==105
    print("Checked 552 assignments, 105 displayed estimates revised, maximum difference",max(differences),"pp")


if __name__=="__main__":
    main()
