"""Check the historical warp paths separately from the common row-loop controls.

The primary always-wide pair was planned. The all-settings comparison with
the observed two-effect pattern is exploratory. Every interval here was
already included in the original multiplicity budget.
"""
from argparse import ArgumentParser
from pathlib import Path

from .design import WIDTH, read, write
from .effects import GAIN, LOSS
from .records import TABLES, identity


def build(base):
    graph = {(r["case"],r["index"],r["process"],r["arm"]): r for r in read(base/"launches.csv")}
    effects = {(r["case"],r["scope"],r["key"],r["metric"],r["unit"]): r for r in read(base/"effects.csv")}
    labels = {(r["case"],r["scope"],r["index"]): r for r in read(base/"alignment.csv")}
    evidence = [r for r in read(base/"evidence.csv") if r["case"] in WIDTH and r["pair"]=="primary"
                and r["method"]=="joint" and r["absolute"]=="0"]

    def same(a,b):
        return all(a[key]==b[key] for key in ("timer_text","grid_x","grid_y","block_x","block_y","shared"))

    def estimate(key, short, metric, unit, target):
        e = effects[key+(metric,unit)]
        for suffix,field in (("","mean"),("_lo","joint_lo"),("_hi","joint_hi")):
            target[short+suffix] = float(e[field])

    wide = []
    guarded = []
    for p in evidence:
        k,s = p["case"],p["scope"]
        row = dict(**identity(k),scope=s)
        for side in ("a","b"):
            idx = p[side]
            estimate((k,s,idx),side,"always/base","ratio",row)
            estimate((k,s,idx),side+"_delta","always/base","delta_us",row)
            for process in ("1","2"):
                old,new,always,w32 = [graph[k,idx,process,arm] for arm in ("old","new","always","w32")]
                assert "landing" in always["entry"] and "adapted" in w32["entry"]
                assert always["timer_text"]!=w32["timer_text"]
                assert always["sms"]==old["sms"]=="108"
                assert int(old["possible"])==int(old["hits"])==131072
                assert int(always["possible"])==32*131072
                assert int(always["hits"])==(32 if side=="a" else 1)*131072
                assert int(always["blocks"])==(32768 if k=="locus" else 16384)
                assert same(new,always)==(side=="a" or p["stratum"]=="packed")
            row[side+"_same_as_landing"]=int(same(new,always))
            row[side+"_blocks"]=always["blocks"]
            row[side+"_entry_fraction"]=int(always["hits"])/int(always["possible"])
            row[side+"_wide_code"]=always["timer_text"]
            row[side+"_control_code"]=w32["timer_text"]
        estimate((k,s,"primary"),"I","always/base","I",row)
        row.update(b_loss=int(row["b_lo"]>LOSS), large_I=int(row["I_lo"]>LOSS),
                   a_gain=int(row["a_hi"]<GAIN), conjunction=p["always_prediction"], actual=p["reversal"])
        wide.append(row)
    assert len(wide)==10
    assert len({v["b_wide_code"] for v in wide})==5
    for v in read(base/"settings.csv"):
        k,idx,s = v["case"],v["index"],v["scope"]
        if k not in WIDTH:
            continue
        assert v["valid"]=="1"
        q = labels[k,s,idx]
        active = int(q["uses_warp"])
        for process in ("1","2"):
            old,new,always = [graph[k,idx,process,arm] for arm in ("old","new","always")]
            assert same(new,always)==bool(active)
            assert same(new,old)==(not active)
        r = dict(**identity(k),scope=s,index=idx,m=v["m"],length=v["length"],primary=q["primary"],
                 uses_warp=active,dual=q["both"],dual2=q["both2"],historical=q["native"],
                 wide_over_landing=v["always/new"],wide_lo=v["always/new_lo"],wide_hi=v["always/new_hi"],
                 state=v["always/new_state"],wide_over_parent=v["always/base"])
        estimate((k,s,idx),"delta_us","always/new","delta_us",r)
        r["loss2"]=int(r["state"]=="loss" and r["delta_us_lo"]>2)
        guarded.append(r)
    assert len(guarded)==200
    write(base/"wide_paths.csv",wide)
    write(base/"guard_paths.csv",guarded)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=TABLES)
    build(cli.parse_args().out)
