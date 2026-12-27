"""R. Two minimal interventions on the merged source, in a 2 × 2 layout."""
from argparse import ArgumentParser
from importlib.util import module_from_spec,spec_from_file_location

from .build import HERE,CACHE
from .design import read
from .dispatch_trace_design import PR
from .lm_extract import LEDGER,load,material
from .lm_frame import digest
from .stats import write_csv

VARIANTS=("no_sort","narrow","both")
INDEX=HERE/"dispatch_trace_variants.csv"
DIR=CACHE/"dispatch_trace"


def modify(src,arm):
    assert arm in VARIANTS
    assert src.count("tl.sort(packed)")==src.count("min(num_experts, 256)")==1
    if arm in ("narrow","both"):
        src=src.replace("min(num_experts, 256)","min(num_experts, 256, max(N, 32))")
    if arm in ("no_sort","both"):
        src=src.replace("tl.sort(packed)","packed")
    compile(src,"candidate","exec")
    return src


def check():
    rows=read(INDEX)
    assert [q["arm"] for q in rows]==list(VARIANTS)
    base,=[v for v in read(LEDGER) if int(v["pr"])==PR and v["side"]=="new"]
    assert len({v["sha256"] for v in rows})==len(rows)
    for q in rows:
        assert q["base"]==base["module"] and q["sha256"]!=base["module"]
        assert int(q["sort"])==(q["arm"]=="narrow")
        assert int(q["reduced"])==(q["arm"]!="no_sort")
    return rows


def prepare(record):
    src=material(PR,"new")["kernel.py"]
    base=digest(src)
    rows=[]
    DIR.mkdir(parents=True,exist_ok=True)
    for arm in VARIANTS:
        dst=modify(src.decode(),arm)
        (DIR/(arm+".py")).write_text(dst)
        rows.append(dict(arm=arm,base=base,sha256=digest(dst.encode()),sort=int(arm=="narrow"),
                         reduced=int(arm!="no_sort")))
    if record:
        write_csv(INDEX,rows)
    assert check()==[{k:str(z) for k,z in t.items()} for t in rows]
    print("Prepared",len(rows),"counterfactuals")


def bind():
    ops={}
    manifest={}
    for side in ("old","new"):
        manifest[side],_,ops[side]=load(PR,side)
    ops["aa"]=ops["old"]
    for v in check():
        arm=v["arm"]
        path=DIR/(arm+".py")
        assert digest(path.read_bytes())==v["sha256"]
        spec=spec_from_file_location("study_route_"+arm,path)
        module=module_from_spec(spec)
        spec.loader.exec_module(module)
        ops[arm]=module._get_sorted_idx
    return manifest,ops


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--record",action="store_true")
    prepare(p.parse_args().record)
