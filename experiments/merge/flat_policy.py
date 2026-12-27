"""K2b. Budgeted selection of distinct observed call signatures."""
import json

import numpy as np

from .flat_check import KEYS
from .graph_report import by
from .policies import COUNTS,first_alarms,uniform_count


def priority(rows):
    n=len(rows)
    f=[z["first"] for z in rows]
    sizes=[z["size"] for z in rows]
    freq=[z["frequency"] for z in rows]
    total=[s*k for s,k in zip(sizes,freq,strict=True)]
    def rank(fn):
        return sorted(range(n),key=lambda j:(fn(j),f[j]))
    early=rank(lambda j:f[j])
    small=rank(lambda j:sizes[j])
    large=rank(lambda j:-sizes[j])
    ends=[]
    for i in range(n):
        order=small if not i%2 else large
        ends.append(next(j for j in order if j not in ends))
    return dict(earliest=early,minimum=small,maximum=large,extremes=ends,
                frequent=rank(lambda j:-freq[j]),volume=rank(lambda j:-total[j]),
                changed=rank(lambda j:(rows[j]["path"]!="two",-total[j])))


def compare(local,models):
    effects={tuple(q[k] for k in KEYS):q for q in models
             if q["phase"]=="full" and q["base"]=="old" and q["arm"]=="new"}
    for key,group in sorted(by(local,(*KEYS,"phase")).items()):
        cells=sorted(group,key=lambda q:q["slot"])
        z=effects[key[:-1]]
        assert [q["slot"] for q in cells]==list(range(z["slots"]))
        slow=z["direction"]=="slower"
        resolved=z["direction"] in ("slower","faster","inside")
        valid=all(v["valid"] for v in cells)
        alarms=[q["alarm"] for q in cells]
        labels=[q["harm"] for q in cells]
        costs=[q["seconds0"] for q in cells]
        truth=int(any(labels))
        for name,order in dict(**priority(cells),uniform=None).items():
            for k in COUNTS:
                if order is None:
                    values=uniform_count(alarms,labels,costs,k)
                else:
                    assert sorted(order)==list(range(len(cells)))
                    values=first_alarms(np.array([order]),alarms,labels,costs,"queries",k)
                alarm=values["alarm"]
                row=dict(zip((*KEYS,"phase"),key))
                yield dict(**row,eligible=int(valid),harm=truth,model_valid=z["valid"],model_flag=int(slow),
                           model_resolved=int(resolved),direction=z["direction"],slots=z["slots"],affected=z["affected"],
                           policy=name,budget=k,prefix=json.dumps(order[:k]) if order else "",
                           model_hit=alarm*slow if resolved else None,
                           model_miss=(1-alarm)*slow if resolved else None,
                           model_false=alarm*(not slow) if resolved else None,
                           **{u:float(v) for u,v in values.items()})


def totals(rows):
    table=[z for z in rows if z["dtype"]=="fp32" and z["layout"] in ("packed","native")]
    for k,group in sorted(by(table,("phase","policy","budget")).items()):
        valid=[v for v in group if v["eligible"]]
        known=[v for v in valid if v["model_resolved"]]
        n=sum(x["harm"] for x in valid)
        nslow=sum(x["model_flag"] for x in known)
        row=dict(zip(("phase","policy","budget"),k))
        row.update(n=len(group),eligible=len(valid),harm=n,resolved=len(known),slower=nslow)
        for c in ("hit","located","miss","false","seconds","cases","unconfirmed"):
            row[c]=sum(z[c] for z in valid)
        for c in ("model_hit","model_miss","model_false"):
            row[c]=sum(z[c] for z in known)
        yield row
