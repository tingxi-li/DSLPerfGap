"""A CPU check of the two DynamicLayer updates. Requires the pinned GPU build's Python packages."""
from functools import partial
from unittest.mock import patch

import torch
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from . import score_path
from .score_memory import destinations
from .score_path_design import FULL


class Probe:
    def __init__(self):
        self.q=dict(model="q3",dtype="fp32",layers=3,n=8017,prefix=8000,q=17,kv=2,width=4)
        self.legacy=tuple(tuple(torch.randn(1,2,8000,4) for _ in range(2)) for _ in range(3))
        self.suffix=tuple(tuple(torch.randn(1,2,17,4) for _ in range(2)) for _ in range(3))

    def full(self,arm):
        cache=DynamicCache.from_legacy_cache(self.legacy)
        for i,(k,v) in enumerate(self.suffix):
            key,value=cache.update(k,v,i)
            assert torch.equal(key,torch.cat([self.legacy[i][0],k],-2))
            assert torch.equal(value,torch.cat([self.legacy[i][1],v],-2))
        return key[..., -1, :]+value[..., -1, :]+FULL.index(arm)


def exercise(fn):
    with patch.object(torch.cuda,"is_current_stream_capturing",return_value=False):
        for _ in range(2):
            fn()
    with patch.object(torch.cuda,"is_current_stream_capturing",return_value=True):
        out=fn()
    captured=DynamicLayer.update
    def repeat():
        with patch.object(DynamicLayer,"update",captured), patch.object(torch.cuda,"is_current_stream_capturing",return_value=False):
            out.copy_(fn())
    return repeat,out,{}


def main():
    torch.manual_seed(20261225)
    probe=Probe()
    expected={arm:probe.full(arm) for arm in FULL}
    with patch.object(score_path,"capture",exercise),destinations(probe.q):
        for arm in FULL:
            replay,out,meta=score_path.capture(partial(probe.full,arm))
            assert meta["cache_audit"]["bindings"]==3
            out.zero_()
            replay()
            assert torch.equal(out,expected[arm])
    print("Verified prefix and append data for",len(FULL),"arms on CPU")


if __name__=="__main__":
    main()
