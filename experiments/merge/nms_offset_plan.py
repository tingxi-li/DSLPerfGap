"""Recorded #8925 switch cases. Derive the inputs only from manifests and raw logs."""
from .build import RESULTS
from .nms_assets import MODELS,verify
from .nms_cap_plan import HIGH,images
from .stats import data

STUDIES=(*MODELS,"cap")
SEED=698700


def plan(label,smoke=False):
    assert label in STUDIES
    model="faster" if label=="cap" else label
    if smoke:
        assert label=="cap"
        yield verify()[1][0],HIGH,{},{}
        return
    sample=images() if label=="cap" else verify()[1][3:]
    index={int(t["slot"]):t for t in sample}
    folder=RESULTS/("nms_cap" if label=="cap" else "nms_models")
    seen=set()
    for r in range(3):
        rows=data(folder/f"{model}-{r}.jsonl.gz")
        blocks=[]
        for t in rows[2:-1]:
            if t["kind"]=="input":
                blocks.append([])
            blocks[-1].append(t)
        for block in blocks:
            a=block[0]
            slot=a["slot"]
            config=a.get("config",a.get("cap"))
            assert a["image"]==index[slot] and block[-1]["kind"]=="end_input"
            assert (slot,config) not in seen
            seen.add((slot,config))
            calls={}
            for t in block:
                if t["kind"]!="site" or not 5000<t["info"]["n"]<=25000:
                    continue
                p=t["phase"]
                assert t["paths"]["gpu5"]["path"]=="loop" and t["paths"]["gpu25"]["path"]=="offset"
                assert p not in calls
                calls[p]=dict(info=t["info"],old=t["paths"]["gpu5"],new=t["paths"]["gpu25"])
            if calls:
                final=[x["checks"]["gpu5"] for x in block if x["kind"]=="check" and x["phase"]=="full"]
                assert len(final)==2
                yield index[slot],config,calls,dict(last=all(t["final"] for t in final),
                                                    exact=all(t["exact"] for t in final),tensor=a["tensor"])
    assert len(seen)==len(index)*(2 if label=="cap" else 3)
