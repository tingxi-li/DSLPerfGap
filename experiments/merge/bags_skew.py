"""Verify the synthetic lengths against the later #7042 utility, outside CUDA timing."""
import ast
from .bags_source import TIP,blob,digest,git
from .bags_design import verify,lengths
from .build import HERE
from .design import read
from .stats import write_csv

LANDING="a779aa40cdc980bfece91fa9b5945bb95217bda6"
HEAD="05257228399e0a11b55e3abd0ca650faafbdb366"
PATH="fbgemm_gpu/bench/tbe/tbe_utils_benchmark.py"
FILE="4f249f34784cbce12af2b4535a499add0475ef3b"
PROOF=HERE/"bags_upstream.csv"


def upstream():
    import torch
    assert LANDING in git("rev-list","--first-parent",TIP).decode().splitlines()
    assert "7042" in git("show","-s","--format=%B",LANDING).decode()
    assert blob(LANDING,PATH)==blob(HEAD,PATH)==FILE
    code=git("show",LANDING+":"+PATH).decode()
    fn,=[n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name=="skew_offsets"]
    assert not fn.decorator_list
    body=ast.get_source_segment(code,fn)
    scope={"torch":torch}
    exec(compile(body,PATH,"exec"),scope)
    return scope[fn.name],digest(body)


def compare(save=False):
    import torch
    torch.set_num_threads(2)
    func,sha=upstream()
    proof=[]
    for t in verify()[0]:
        if not t["shape"] or t["policy"]!=f'q{t["spacing"]}g1':
            continue
        assert t["tables"]==1
        dtype=torch.int64 if t["bits"]==64 else torch.int32
        b=t["batch"]
        off=torch.arange(b+1,dtype=dtype)*t["length"]
        v=func(off,[b],t["spacing"])
        assert v[0]==0 and v[-1]==t["used"] and v.dtype==dtype and len(v)==b+1
        assert torch.equal(v.diff().long(),torch.from_numpy(lengths(t,0)))
        proof.append(dict(pr=t["pr"],index=t["index"],factor=t["spacing"],bits=t["bits"],reference=7042,
                          landing=LANDING,head=HEAD,path=PATH,blob=FILE,function=sha,
                          offsets=digest(v.numpy().tobytes())))
    assert len(proof)==78
    if save:
        assert not PROOF.exists()
        write_csv(PROOF,proof)
    assert read(PROOF)==[{k:str(v) for k,v in x.items()} for x in proof]
    print("Matched offset arrays",len(proof))


if __name__=="__main__":
    from argparse import ArgumentParser
    cli=ArgumentParser()
    cli.add_argument("--save",action="store_true")
    compare(cli.parse_args().save)
