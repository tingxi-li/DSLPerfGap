"""Checks shared between capture guard and offline verification of static limits."""
import re
from .residency_design import ARMS,SM


def check_device(info):
    assert info["sm"]==SM and info["registers"]==65536 and info["max_threads"]==2048
    assert info["max_blocks"]>=4 and info["shared"]>0


def validate(c,description,nodes,d,lookup):
    assert 1<d and nodes.keys()==description.keys()==ARMS.keys()
    for a,(tag,step) in ARMS.items():
        src="landed" if tag=="new" else "prior"
        binary=lookup[src,c["dtype"],2,0]
        expected=0 if step is None else d+step
        threads=1024 if tag=="old" else 512
        active=2 if threads==1024 else 3 if tag=="new" or step==1 else 4
        t=description[a]
        assert t["dynamic"]==expected and t["threads"]==threads and t["active"]==active
        assert t["registers"]==int(binary["registers"])==(40 if tag=="new" else 32)
        assert t["static_shared"]>=0 and t["max_dynamic"]>=d+1
        assert t["max_threads"]==(512 if tag=="new" else 1024)
        assert t["identical"] and len(t["sizes"])==10 and re.fullmatch("[a-f0-9]{64}",t["args"])
        seq=nodes[a]
        assert len(seq)==1+c["ordered"]
        assert all(z["status"]==0 and z["grid"]==[c["m"],1,1] for z in seq)
        pick,=[z for z in seq if z["kernel"]==binary["name"]]
        assert pick["block"]==[threads,1,1] and pick["shared"]==expected
        if c["ordered"]:
            rank,=[z for z in seq if z["kernel"]==lookup[src,c["dtype"],2,32]["name"]]
            assert rank["block"]==[16,1,1] and rank["shared"]==0
    for field in ("static_shared","preference"):
        assert len({v[field] for v in description.values()})==1
