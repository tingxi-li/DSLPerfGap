"""Exact sorted-prefix cutoff, conditional on the logged binary32 probabilities."""
import numpy as np
from math import isfinite

SCALE=1<<52
STEPS=(-4,-2,-1,0,1,2,4)
ULP=1<<28   # at 0.8, 2**-24 times 2**52
BASE=int(float(np.float32(.8))*SCALE)


def threshold(offset):
    assert offset in STEPS
    value=(BASE+offset*ULP)/SCALE
    assert value==float(np.float32(value))
    return value


def trace(values):
    """A strictly sufficient prefix plus at least one element of the next group."""
    a=np.asarray(values)
    assert a.ndim==1 and a.dtype==np.float32 and a.size
    target=BASE+max(STEPS)*ULP
    # Locate a candidate cutoff in double, then prove it sufficient with integers.
    # The tail can contain zero or tiny values. Do not include it in this sum.
    guess=128
    while True:
        n=min(guess,a.size)
        z=a[:n].astype(np.float64)
        assert np.isfinite(z).all() and 0<=z[-1]<=z[0]<=1 and (z[1:]<=z[:-1]).all()
        # This is a hint only. The integer tests below supersede the estimate.
        pos=int(z.cumsum().searchsorted(target/SCALE))
        if pos<n:
            end=int((z>=z[pos]).sum())
            if end<n or n==a.size:
                scaled=z[:end]*SCALE
                exact=scaled.astype(np.int64)
                assert (scaled==exact).all() and (exact>0).all()
                mass=exact.cumsum()
                assert mass[0]>0 and (mass[1:]>mass[:-1]).all() and mass[-1]<=2*SCALE
                assert mass[-1]>=target
                return exact,mass
        if n==a.size:
            raise ValueError("insufficient probability mass")
        guess*=2


def cutoff(z,target):
    values,mass=z
    pos=int(mass.searchsorted(target))
    val=int(values[pos])
    assert val>0
    end=int((values>=val).sum())
    first=int((values>val).sum())
    assert end>pos>=first
    row=dict(limit=int(target),units=val,prior=int(mass[first-1]) if first else 0,
             equal=end-first,previous=first,bound=int(mass[end-1]),count=end)
    validate(row)
    return row


def validate(row):
    assert row["prior"]<row["limit"]<=row["bound"]<=2*SCALE
    assert row["bound"]==row["prior"]+row["equal"]*row["units"]
    assert row["previous"]+row["equal"]==row["count"]
    assert row["previous"]>=0 and row["units"]>0 and row["equal"]>0
    assert row["prior"]>=row["previous"]*row["units"]


def plan(values):
    z=trace(values)
    q=cutoff(z,(4*SCALE+4)//5)
    return q,{i:cutoff(z,BASE+i*ULP) for i in STEPS}
