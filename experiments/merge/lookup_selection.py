"""Audit one table and one index vector per forward. Companion to DISTRIBUTION.md."""
from itertools import product
from pathlib import Path

from .build import RESULTS
from .design import read
from .stats import data, write_csv

PRS = (1046,4579)
MODELS = {"tiny":[32000,2048], "qwen":[151936,896]}
LENGTHS = (128,512,2048)


def selection(paths):
    source = {int(r["pr"]):r for r in read(Path(__file__).with_name("history.csv"))}
    known, hashes, signatures, seen = {}, {}, {}, set()
    for path in paths:
        raw = data(path)
        h = raw[1]
        pr, model, run = h["pr"], h["model"], h["run"]
        assert pr in PRS and model in MODELS and not h["smoke"] and h["git"] == source[pr]
        assert h["hashes"] == hashes.setdefault(pr,h["hashes"])
        docs = h["documents"]
        assert len(docs) == 6 and all(len(d)==1 for d in docs)
        identity = (docs,h["meta"],h["text"],h["corpus"])
        assert identity == known.setdefault((model,run),identity)
        locations = [q for q in raw if q["kind"]=="trace"]
        assert sorted(q["length"] for q in locations) == list(LENGTHS)
        for t in locations:
            n = t["length"]
            key = (pr,model,run,n)
            assert key not in seen and t["site"] == "model.embed_tokens"
            assert t["shape"] == MODELS[model]
            assert (t["pr"],t["model"],t["run"]) == key[:3]
            seen.add(key)
            candidate = t["new_candidates"]
            assert candidate is (True if pr==4579 else None)
            signature = sorted((q["request"],q["pattern"],q["distinct"],q["peak_count"],
                                q["sumsq"],q["immediate"],q["spread"])
                               for q in raw if q["kind"]=="pattern" and q["length"]==n)
            assert len(signature)==48
            assert signature == signatures.setdefault((model,run,n),signature)
            checks = [q for q in raw if q["kind"]=="check" and q["length"]==n]
            assert len(checks)==6*9*4 and all(q["passed"] for q in checks)
            assert all(q["exact"] and q["finite"] for q in checks if q["phase"]=="full")
            yield dict(pr=pr, model=model, run=run, length=n, site=t["site"],
                       rows=t["shape"][0], width=t["shape"][1], requests=len(docs),
                       checks=len(checks), linearized_candidate=candidate,
                       **h["hashes"])
    assert seen==set(product(PRS,MODELS,range(3),LENGTHS))


if __name__=="__main__":
    observed=list(selection(sorted((RESULTS/"lookup").glob("*.jsonl.gz"))))
    print(len(observed),"traces,",sum(q["checks"] for q in observed),"exact checks")
    write_csv(RESULTS/"tables"/"lookup_selection.csv",observed)
