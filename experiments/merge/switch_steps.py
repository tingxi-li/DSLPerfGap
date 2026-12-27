"""Source-level reconstruction of list refills on two fixed 512-thread menus."""
from itertools import product

import numpy as np
from .design import read
from .graph_report import ROOT
from .stats import write_csv
from .tail_order_design import inputs,digest

B=512


def trace(values,k,cap):
    """Simulate the top k selections with distinct winners on different threads.

    Each initial candidate list holds at most min(k,cap) sorted values.
    A depleted thread must revisit its own input stripe if more outputs
    remain. With these inputs even a second best cannot win.
    """
    x=values.reshape(-1,B)
    assert len(x)>k and cap in (1,5) and 1<=k<=9
    depth=min(k,cap)
    best=np.full((depth,B),-np.inf,dtype=x.dtype)
    entering=np.zeros(B,dtype=np.int32)
    for layer in x:
        entering+=layer>best[0]
        best[0]=np.maximum(best[0],layer)
        best.sort(axis=0)
    assert np.array_equal(best,np.sort(x,axis=0)[-depth:])
    head=best[-1].copy()
    winner=[]
    rescans=0
    for j in range(k):
        tid=int(np.argmax(head))
        i=int(np.argmax(x[:,tid]))
        assert tid not in [a%B for a in winner] and x[i,tid]==head[tid]
        winner.append(i*B+tid)
        if j+1<k:
            if cap==1:
                # The next pass accepts only values below the last local winner.
                rescans+=1
                stripe=x[:,tid]
                head[tid]=stripe[stripe<head[tid]].max()
            else:
                head[tid]=best[-2,tid]
    assert rescans==(k-1 if cap==1 else 0)
    return np.array([winner],dtype=np.int64),dict(initial=values.size,admissions=int(entering.sum()),
              per_min=int(entering.min()),per_max=int(entering.max()),rescans=rescans,extra=rescans*len(x))


def main(root=ROOT):
    observed={(int(t["n"]),int(t["k"]),int(t["run"])):t for t in read(root/"topk_switch_checks.csv")}
    out=[]
    for n,r in product((131072,262144),range(3)):
        a=inputs(1,n,r+40)
        for order in ("rise","fall"):
            x=a[order]
            h=digest(x)
            for k,cap in product(range(1,10),(1,5)):
                t=observed[n,k,r]
                assert t["valid"]=="1" and h==t[order] and t["chosen"]=="b512c1"
                ix,z=trace(x,k,cap)
                assert digest(ix)==t["expected"] and digest(x[:,ix[0]].copy())==t["scores"]
                assert np.all(ix>=n-256) and len(set(ix[0]%B))==k
                out.append(dict(n=n,k=k,order=order,capacity=cap,run=r,**z))
    assert len(out)==216
    write_csv(root/"topk_switch_steps.csv",out)


if __name__=="__main__":
    main()
