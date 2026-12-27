"""Verify an independent reduction and the public numerical regression input."""
from argparse import ArgumentParser
import ast
import subprocess
from .bags_source import INC,REPO,TIP,URL,blob,digest,git
from .build import HERE
from .design import read
from .stats import write_csv

PR=6998
PARENT="0fd92ca52f8fa693240e6589c4c51df3022949fa"
LANDING="70ac1b621531e89c6292c48e71da81a21fbeaacc"
HEAD="7101066a90a4f506863ecda929400fd66e60b0a7"
SOURCE="fbgemm_gpu/src/sparse_ops/sparse_segment_sum_csr.cu"
COMMON="fbgemm_gpu/src/sparse_ops/common.cuh"
TEST="fbgemm_gpu/test/sparse/misc_ops_test.py"
ORIGIN=HERE/"segments_sources.csv"
DIFF=INC+"/fbgemm_gpu/utils/masked_select_jagged_1d_ignoring_contract_violations.h"
ROWS=(300000,0,7,1,0,123457,2000)
BATCH=3


def fetch():
    assert git("config","--get","remote.origin.url").decode().strip().removesuffix(".git")==URL
    subprocess.run(["git","-C",str(REPO),"fetch","--no-tags","--depth=1","--filter=blob:none",
                    "origin","+refs/pull/6998/head:refs/remotes/pull/6998"],check=True)


def source():
    chain=git("rev-list","--first-parent",TIP).decode().splitlines()
    assert chain[chain.index(LANDING)+1]==PARENT
    assert git("rev-parse","pull/6998").decode().strip()==HEAD
    assert git("show","-s","--format=%P",LANDING).decode().strip()==PARENT
    body=git("show","-s","--format=%B",LANDING).decode()
    assert body.splitlines()[0].endswith("(#6998)") and URL+"/pull/6998" in body
    assert "1.06 to 0.14 ms" in body
    for path in (SOURCE,TEST):
        assert blob(PARENT,path)!=blob(LANDING,path)==blob(HEAD,path)
    assert blob(PARENT,COMMON)==blob(LANDING,COMMON)==blob(HEAD,COMMON)
    assert blob(PARENT,INC)==blob(LANDING,INC)
    assert git("diff","--name-only",HEAD,LANDING,"--",INC).decode().splitlines()==[DIFF]
    test=git("show",LANDING+":"+TEST).decode()
    fn,=[x for x in ast.walk(ast.parse(test)) if isinstance(x,ast.FunctionDef) and x.name=="test_segment_sum_csr_integer"]
    assign={x.targets[0].id:x.value for x in fn.body if isinstance(x,ast.Assign)}
    assert tuple(ast.literal_eval(assign["segment_rows"]))==ROWS and ast.literal_eval(assign["batch_size"])==BATCH
    definition=ast.get_source_segment(test,fn)
    for s in ("torch.manual_seed(0)","(torch.int32, torch.int64)","torch.randint(-1000, 1000,","to(torch.int32)"):
        assert s in definition
    for side,ref in (("old",PARENT),("new",LANDING),("pr",HEAD)):
        yield dict(pr=PR,url=URL+"/pull/6998",side=side,revision=ref,tip=TIP,parent=PARENT,first_parent=LANDING,
                   file=SOURCE,source=blob(ref,SOURCE),sha256=digest(git("show",ref+":"+SOURCE)),
                   headers=blob(ref,INC),common=blob(ref,COMMON),test=blob(ref,TEST),
                   oracle="" if side=="old" else digest(definition),body=digest(body))


def verify(save=False):
    v=list(source())
    if save:
        assert not ORIGIN.exists()
        write_csv(ORIGIN,v)
    assert [{k:str(x) for k,x in t.items()} for t in v]==read(ORIGIN)
    print("Verified",PR,LANDING)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--fetch",action="store_true")
    cli.add_argument("--save",action="store_true")
    opt=cli.parse_args()
    if opt.fetch:
        fetch()
    verify(opt.save)
