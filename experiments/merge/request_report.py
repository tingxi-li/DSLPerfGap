"""Offline prefix curves for #16828. Never combine cumulative observations as trials."""

from .build import RESULTS
from .graph_report import STUDIES, by, confirm, process, request_effect
from .stats import data, write_csv

MODELS = ("tiny", "q3", "smol17", "q25_3")
EAGER = ("tiny", "q25_3")
NAME = "request"
PHASES = ["through"+str(k) for k in (0, 1, 2, 4, 8, 16, 32)]+["decode", "wall"]
STUDIES[NAME] = ("model", "prompt", "mode")


def collect(records, requests, checks):
    meta = records[1]
    assert meta["kind"] == "configuration" and not meta["smoke"] and meta["pr"] == 16828
    docs = [x for x, in meta["documents"]]
    assert len(docs) == len(set(docs)) == 6
    modes = ["matched", "greedy"] + (["eager"] if meta["model"] in EAGER else [])
    rows = [r for r in records if r["kind"] in ("time", "check")]
    grouped = by(rows, ("prompt", "mode", "request"))
    assert set(grouped) == {(l, m, j) for l in (512, 2048) for m in modes for j in range(6)}
    for (length, mode, j), items in grouped.items():
        base = dict(study=NAME, model=meta["model"], run=meta["run"], prompt=length, mode=mode,
                    request=j, document=docs[j])
        scores = {x["arm"]: x for x in items if x["kind"] == "check"}
        timings = {x["phase"]: x for x in items if x["kind"] == "time"}
        assert set(scores) == {"old", "aa", "new"} and set(timings) == set(PHASES)
        assert len(scores)+len(timings) == len(items)
        setup = sum(x["capture_s"]+x["warm_s"] for x in records
                    if x["kind"] == "setup" and x["prompt"] == length)
        assert setup > 0
        for arm, x in scores.items():
            assert x["passed"] == (x["reference"]["ok"] and (arm != "aa" or x["pair"]["exact"]))
            result = dict(**base, arm=arm, valid=int(x["passed"]))
            for key in ("pair", "reference"):
                result.update({key+"_"+k: v for k, v in x[key].items()})
                s = x[key]
                assert s["positions"] == (min(s["first_difference"]+1, 33) if mode == "greedy" else 33)
                assert 0 <= s["same_top1"] <= 33
            checks.append(result)
        old = timings["through0"]
        for stage, x in timings.items():
            assert x["order"] == old["order"] and len(x["order"]) == 7
            assert all(sorted(row) == sorted(scores) for row in x["order"])
            assert set(x["samples"]) == set(scores)
            for arm in ("aa", "new"):
                valid = int(scores["old"]["passed"] and scores[arm]["passed"])
                exact = int(scores[arm]["pair"]["exact"])
                requests.append(dict(**base, phase=stage, arm=arm, valid=valid, exact=exact,
                                     setup_s=setup if mode != "eager" else 0,
                                     wall_s=x["wall_s"], **request_effect(x, arm)))
        for arm in scores:
            curve = [timings[k]["samples"][arm] for k in PHASES]
            for *elapsed, decode, wall in zip(*curve, strict=True):
                assert wall > 0 and all(x < y for x, y in zip(elapsed, elapsed[1:]))
                assert abs(elapsed[-1]-elapsed[0]-decode) < max(2, .00001*elapsed[-1])
    return docs


def curves(table, checks):
    groups = by([x for x in table if x["arm"] == "new"], STUDIES[NAME])
    for key, rows in groups.items():
        cases = {r["phase"]: r for r in rows}
        assert len(cases) == len(PHASES)
        model, length, mode = key
        agreement = [c for c in checks if c["model"] == model and c["prompt"] == length
                     and c["mode"] == mode and c["run"] and c["arm"] == "new"]
        assert len(agreement) == 12
        prompt, decode, total = (cases[k] for k in ("through0", "decode", "through32"))
        stable = all(x["material"] is not None for x in (prompt, total))
        flip = (int(prompt["material"]*total["material"] == -1) if stable else None)
        first_loss = next((int(k.removeprefix("through")) for k in PHASES[:-2]
                           if cases[k]["material"] == 1), None)
        out = dict(model=model, prompt=length, mode=mode, valid=total["valid"],
                   choices=len(agreement)*33,
                   equal_choices=sum(a["pair_same_top1"] for a in agreement),
                   exact_logits=sum(a["pair_exact"] for a in agreement),
                   divergent=sum(a["pair_first_difference"] < 33 for a in agreement),
                   earliest=min(a["pair_first_difference"] for a in agreement),
                   invalid_checks=sum(not c["valid"] for c in agreement),
                   first_material_loss=first_loss, reversal=flip)
        for k in PHASES:
            row = cases[k]
            for metric in ("old_us", "new_us", "ratio", "delta", "material", "worst_aa", "lower", "upper"):
                out[k+"_"+metric] = row[metric]
        out["closure_us"] = total["delta"]-prompt["delta"]-decode["delta"]
        yield out


def report(root=RESULTS, dest=RESULTS/"tables"):
    requests, checks = [], []
    for model in MODELS:
        unique = set()
        for r in range(3):
            raw = data(root/NAME/f"{model}-{r}.jsonl.gz")
            assert raw[1]["run"] == r and raw[1]["model"] == model
            docs = collect(raw, requests, checks)
            assert unique.isdisjoint(docs)
            unique.update(docs)
        path = root/"kv_history"/f"{model}-0.jsonl.gz"
        if path.exists():
            for r in range(3):
                doc, = [x for x in data(root/"kv_history"/f"{model}-{r}.jsonl.gz")
                        if x["kind"] == "documents"]
                assert unique.isdisjoint(d for d, in doc["documents"])
    runs = list(process(requests, NAME))
    table = list(confirm(runs, NAME))
    profiles = list(curves(table, checks))
    assert len(profiles) == 20
    for name, rows in (("effects", requests), ("checks", checks), ("runs", runs),
                       ("curves", table), ("summary", profiles)):
        write_csv(dest/f"request_{name}.csv", rows)
    return profiles


if __name__ == "__main__":
    for rec in report():
        print(rec["model"], rec["prompt"], rec["mode"], rec["valid"],
              *(round(rec[k+"_ratio"], 3) for k in ("through0", "decode", "through32", "wall")))
