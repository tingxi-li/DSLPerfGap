"""Validate reported examples and denominators against the machine-readable tables."""
import csv
from collections import Counter

from charts import EXPERIMENT, L, G, table


def check(pr, item, filt, step, linked):
    def rows(path):
        with (EXPERIMENT / path).open(newline="") as f:
            return list(csv.DictReader(f))

    def at(k, m, length, scope="evict"):
        return item("settings", case=k, m=m, length=length, scope=scope)

    def numbers(obj, keys, precision, expected):
        assert [round(float(obj[key]), precision) for key in keys.split()] == expected, (keys, expected)

    # The arithmetic in the short explanations should remain tied to the specific paths.
    for k, lo, hi in [("luminal", .857, .915), ("ggml", 1.073, 1.113)]:
        numbers(pr[k], "native_A_lo native_A_hi", 3, [lo, hi])
    numbers(pr["scx"], "native_B native_B_lo native_B_hi", 3, [1, .9, 1.111])
    numbers(pr["goai"], "native_B native_B_lo native_B_hi", 3, [1.017, 1.008, 1.025])
    numbers(pr["locus"], "native_A native_B", 3, [.484, 5.400])
    numbers(pr["ferrum"], "native_A native_B", 3, [.246, 5.889])
    assert all(float(step(k, "narrow", "primary")["joint_hi"]) < .5 for k in L)
    assert [k for k in L if float(step(k, "pack", "primary")["joint_hi"]) < 1/1.10] == ["locus", "scx"]
    assert all(pr[k]["packing"] == "support" for k in L)
    assert [linked("secondary", endpoint) for endpoint in ("loss", "gain")] == ["21/23", "1/40"]
    assert linked("thread", "other") == "17/21"
    for endpoint, expected in [("loss", [93.3, 91.7, 100.]), ("gain", [3.3, 0., 4.2])]:
        rates = [100 * float(item("agreement", scope="evict", absolute=0, endpoint=endpoint,
                                  pattern="both", subset=s)["per_pr"]) for s in ["all"] + ["omit_"+k for k in L]]
        assert [round(v, 1) for v in (rates[0], min(rates[1:]), max(rates[1:]))] == expected

    for k, cost in [("ggml", 6.56), ("scx", 6.75)]:
        numbers(pr[k], "guard_cost", 2, [cost])
    panels = []
    for prep,n in (("evict",0),("immediate",1)):
        activated = filt("wide_paths", scope=prep)
        assert len(activated)==5 and all(float(v["b_lo"])>4.3 and float(v["I_lo"])>1.2 for v in activated)
        assert sum(v["conjunction"]=="support" for v in activated)==3
        skipped = filt("guard_paths",scope=prep,uses_warp=0)
        assert len(skipped)==21 and {v["case"] for v in skipped}=={"scx","ggml"}
        signal = [v for v in skipped if v["dual"]=="1"]
        panels.append({(v["case"],v["index"]) for v in signal})
        assert len(signal)==17 and sum(v["primary"]=="0" for v in signal)==15
        assert all(v["loss2"]==v["dual2"]=="1" and float(v["delta_us_lo"])>21 for v in signal)
        if prep=="evict":
            costs=[float(v["wide_over_landing"]) for v in signal]
            assert [round(x,2) for x in (min(costs),max(costs))]==[1.61,31.17]
        other = [v for v in skipped if v["dual"]=="0"]
        assert all(v["m"]=="4096" and float(v["wide_hi"])>1.20 for v in other)
        assert sum(v["state"]=="loss" for v in other)==n
    assert panels[0]==panels[1]
    assert Counter(v["state"] for v in filt("guard_paths", scope="evict", uses_warp=1))=={"parity":69,"other":10}
    for m, hist, width in [(131072, 1.35, .935), (262144, 1.37, .919)]:
        obj = at("locus", m, 4)
        numbers(obj, "new/base", 2, [hist])
        numbers(obj, "w32/w1", 3, [width])
    numbers(at("ggml", 262144, 32), "new/base w32/w1", 2, [.72, 1.47])
    for l, old, new in [(32, 55.30, 60.42), (33, 43.01, 70.66)]:
        numbers(at("ggml", 131072, l), "old_us new_us", 2, [old, new])
        visits = filt("visits", case="ggml", m=131072, length=l, arm="w32")
        assert len(visits) == 2 and all(float(x["entry"]) == 1 and float(x["fill"]) == l/(32 if l==32 else 64)
                                        for x in visits)

    for k in G:
        assert float(pr[k]["Q_hi"]) < 1/1.1
        numbers(pr[k], "idle_B", 3, [1.000])
        assert 1/1.1 <= float(pr[k]["idle_B_lo"]) and float(pr[k]["idle_B_hi"]) <= 1.10
        for m, arm, n, sm in [(16,"y1",16,16), (16,"idle1",16,16), (16,"y8",128,108),
                              (512,"y1",512,108), (512,"y8",4096,108)]:
            measured = filt("placement", case=k, m=m, length=8, arm=arm)
            assert len(measured) == 2 and all((int(r["useful"]), int(r["sms"])) == (n, sm) for r in measured)
    for k, lower, upper, ids in [("foundry", 1.841, 2.701, [43,44]), ("tona", 1., 1.118, [32,32])]:
        numbers(at(k, 64, 8), "idle1/y1_lo idle1/y1_hi", 3, [lower, upper])
        for arm, expected in [("idle1", ids), ("y1", [64,64])]:
            assert sorted(int(r["sms"]) for r in filt("placement", case=k, m=64, arm=arm)) == expected
    numbers(pr["ort"], "Q Q_lo Q_hi old_BA new_BA", 3, [.757,.700,.831,.286,.509])
    numbers(step("ort", "first_us"), "joint_lo joint_hi", 2, [-3.07,-1.02])
    numbers(step("ort", "further_us"), "joint_lo joint_hi", 2, [1.02,3.07])
    for name, value in [("fixed_work",.103), ("fixed_steps",.302)]:
        numbers(item("evidence", case="ort", pair=name, scope="evict", method="joint", absolute=0),
                "recover_B", 3, [value])

    assert len(rows("source_files.csv")) == 52 and len(rows("screen.csv")) == 22
    assert len(rows("pairs.csv")) == 106 and len(rows("settings.csv")) == 171
    objects = rows("results/build/objects.csv")
    assert len(objects) == 22 and sum(int(x["same"]) for x in objects) == 96
    assert all(x["host"] == x["rebuild_host"] and x["full"] != x["new_full"] for x in objects)
    assert Counter(r["process"] for r in table("runs")) == {str(x): 11 for x in range(4)}
    for r in table("runs"):
        if r["process"] == "3":
            continue
        for prep in ("evict","immediate"):
            for phase in ("begin_", ""):
                assert [r[prep+"_hw_"+phase+key] for key in ("sm","mem","other")] == ["1215","1215","0"]
    drift = [r for r in table("drift") if not 1/1.05 <= float(r["rate"]) <= 1.05]
    assert len(table("drift")) == 1026 and len(drift) == 11
    assert all(abs(abs(float(r["shift"])) - 1.024) < .001 for r in drift)
    assert {r["case"] for r in drift if r["process"] != "0" and r["scope"] == "evict"
            and r["index"] in (pr[r["case"]]["a"],pr[r["case"]]["b"])} == {"ferrum"}
    numbers(item("descriptive_tails"), "registered total", 0, [58840, 68520])
    original = rows("../merge/results/tables/rq2_dimensions.csv")
    r = next(x for x in original if x["scope"] == "all" and x["dimension"] == "any")
    numbers(r, "prs matched sensitive_prs reversal_prs stable_reversal_prs", 0, [125,116,73,6,5])
    old = [x for x in rows("../merge/results/tables/rq2_inventory.csv") if int(x["losses"])>0]
    assert Counter(x["mapping_scope"] for x in old)=={
        "outside_mapping_contracts":16, "repeat_development":1, "tile_development":1}
