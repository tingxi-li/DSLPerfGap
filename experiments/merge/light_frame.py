"""LightLLM source ledger. All Git inputs are immutable object names."""
import ast
from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import re
from subprocess import check_output, run, DEVNULL
from textwrap import dedent, indent

HERE=Path(__file__).resolve().parent
URL="https://github.com/ModelTC/LightLLM"
TIP="defeccc729d5870bdfaaec45c236e053714cee5e"
BASE="659440acfb9bbb0bd8f30b885e85ab01fc8b764b"
START=1793491200  # 2026-11-01 00:00 UTC
TITLE=re.compile(r"^perf\((sample|sampling|mtp|dspark|decode|moe)\)",re.I)
FRAME=(1675,1676,1769,1846,1853,1854)
EXCLUSIONS={
    1702:"Local aggregate without mapped sizes",
    1709:"Hopper DeepGEMM FP8 support and no per-size pair",
    1759:"Expert parallel SM budget without mapped measurements",
    1855:"Isolated scatter alternatives omit parent index remap and full score scan",
    1859:"Hopper FP8 path with no matching A100 expert consumer",
    1973:"Off by default and ranges without per-shape pairs",
}
KERNEL="lightllm/common/basemodel/triton_kernel/"
BIAS=KERNEL+"local_vocab_topk.py"
MTP=KERNEL+"mtp_utils.py"
ROUTE=KERNEL+"fused_moe/grouped_topk.py"
PARAM=KERNEL+"gen_decode_params.py"
POST="lightllm/models/qwen3_dspark/layer_infer/post_layer_infer.py"
BACKEND="lightllm/server/router/model_infer/"
PRE="import torch\nimport triton\nimport triton.language as tl\nfrom types import SimpleNamespace as NS\n"
ROUTING=("_compare_and_swap","_bitonic_merge","argsort","grouped_topk_kernel","triton_grouped_topk")
# The selected top-level functions are copied including the original decorators.
# For Python call sites, bind the enclosing scope and use the assignment or
# return expressions at these fixed lines. No kernel AST changes are permitted.
OLD={
    1675:((POST,(114,115,116)),),
    1676:((BACKEND+"mode_backend/generic_post_process.py",(98,101,102,103)),),
    1769:((BACKEND+"mtp_speculative/proposers/dspark.py",(82,94,98,100,112,121,126,131,136)),),
    1846:((ROUTE,ROUTING),),
    1853:((KERNEL+"gen_prefill_params.py",("_gen_cumsum_pad0_kernel","gen_cumsum_pad0_tensor")),
          (PARAM,("gen_decode_params",))),
    1854:((POST,(37,)),(POST.replace("/qwen3_","/deepseek_v4_"),(24,28,29,30))),
}
NEW={
    1675:((BIAS,("_vocab_bias_max_partial","_vocab_bias_max_finish","local_vocab_bias_max")),),
    1676:((BIAS,("_maximum_propagating_nan","_greedy_vocab_partial","_greedy_vocab_finish",
                  "local_vocab_greedy_logprob")),),
    1769:((MTP,("_build_dspark_draft_rows_kernel","build_dspark_draft_rows")),),
    1846:((ROUTE,(*ROUTING,"single_group_topk_kernel")),),
    1853:((PARAM,("gen_decode_params","_gen_decode_params_kernel")),),
    1854:((MTP,("_pack_dspark_confidence_features_kernel","pack_dspark_confidence_features")),),
}
SYMBOL={1675:"local_vocab_bias_max",1676:"local_vocab_greedy_logprob",1769:"build_dspark_draft_rows",
        1846:"triton_grouped_topk",1853:"gen_decode_params",1854:"pack_dspark_confidence_features"}
INDEX=HERE/"light_changes.csv"
LEDGER=HERE/"light_frame.csv"
MANIFEST=HERE/"light_sources.csv"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify(path,rows,freeze):
    rows=[{k:str(v) for k,v in row.items()} for row in rows]
    if freeze:
        with path.open("x",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    assert rows==read(path),path


def digest(s):
    return sha256(s.encode()).hexdigest()


def repo():
    return Path(os.environ["MERGE_DATA"])/"lightllm"


def git(*args):
    return check_output(["git","-C",str(repo()),*args]).decode()


def changes():
    rows=read(INDEX)
    assert len(rows)==12
    return {int(x["pr"]):x for x in rows}


def frame():
    data=changes()
    history=[s.split("\t",3) for s in git("log","--first-parent","--format=%ct%x09%H%x09%P%x09%s",TIP).splitlines()]
    span=[s for s in history if int(s[0])>=START]
    scope=[s for s in span if s[3].lower().startswith("perf(")]
    assert (len(span),len(scope))==(132,47)
    visited=set()
    for at,commit,parents,title in reversed(scope):
        pr=int(re.search(r"\(#(\d+)\)$",title)[1])
        decision="other title"
        why=""
        if TITLE.search(title):
            visited.add(pr)
            assert data[pr]["merge"]==commit and data[pr]["url"]==URL+f"/pull/{pr}"
            if pr in FRAME:
                decision="approximate" if pr==1846 else "paired"
            else:
                decision="out"
                why=EXCLUSIONS[pr]
        yield dict(pr=pr,merge=commit,parent=parents.split()[0],epoch=at,scope=title.split(")",1)[0][5:],
                   decision=decision,reason=why,url=f"{URL}/pull/{pr}")
    assert visited==set(data)==set(FRAME)|set(EXCLUSIONS)


def extract(src,tags):
    tree=ast.parse(src)
    text=src.splitlines()
    for tag in tags:
        if isinstance(tag,str):
            x,=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==tag]
            start=min([y.lineno for y in x.decorator_list]+[x.lineno])
        else:
            x,=[n for n in ast.walk(tree) if isinstance(n,(ast.Assign,ast.Return)) and n.lineno==tag]
            start=x.lineno
        block=dedent("\n".join(text[start-1:x.end_lineno]))
        assert ast.dump(ast.parse(block).body[0])==ast.dump(x)
        yield tag,start,x.end_lineno,block


def wrapper(pr,s):
    if pr==1675:
        assert s[0]=="local_base_logits = local_logits[:, step_idx :: self.block_size_].permute(1, 0).float()"
        # Both arms start at the view. Leave the allocation and upcast on the old side.
        s[0]="local_base_logits = base_logits.float()"
        return ("def before(base_logits,local_markov_bias):\n"+
                indent("\n".join(s+["return local_max_values, local_max_indexes"]),"    "))
    if pr==1676:
        return "def before(logits):\n"+indent("\n".join(s),"    ")
    if pr==1769:
        return ("def before(b_req_mtp_start_loc,accept_len,target_next_token_ids,target_model_input,"
                "block_size,draft_model,req_num):\n    draft_input = NS()\n"+
                indent("\n".join(s),"    ")+
                "\n    return (block_input_ids,draft_input.b_req_idx,draft_input.b_seq_len,"
                "draft_input.b_position_delta,draft_input.b_shared_seq_len,draft_input.b_shared_radix_node_id)")
    assert pr==1854
    assert s[-1]=="logits = layer_weight.confidence_head_weight_.mm(features.flatten(0, -2).float())"
    return ("class Head:\n    def _markov_prev_embeddings(self,token_ids,layer_weight):\n"+
            indent(s[0],"        ")+
            "\n    def prepare(self,block_hidden,anchor_token_ids,sampled_tokens,layer_weight):\n"+
            indent("\n".join(s[1:-1]+["return features.flatten(0, -2).float()"]),"        ")+
            "\nbefore = Head().prepare")


def source(pr,side):
    record=changes()[pr]
    old=side=="old"
    rev=git("rev-parse",record["merge"]+("^1" if old else "")).strip()
    delta=BASE if old and pr in (1853,1854) else "" if old else record["tip"]
    meta=[]
    chunks=[]
    for path,tags in (OLD if old else NEW)[pr]:
        src=git("show",rev+":"+path)
        if delta:
            other=git("show",delta+":"+path)
            match="file" if other==src else "selection"
            if match=="selection":
                assert pr==1676 and not old
                assert [x[-1] for x in extract(other,tags)]==[x[-1] for x in extract(src,tags)]
        for name,a,b,chunk in extract(src,tags):
            chunks.append(chunk)
            meta.append(dict(pr=pr,side=side,sha=rev,path=path,file_sha256=digest(src),
                             name=name,start=a,end=b,selection_sha256=digest(chunk),
                             crosscheck=delta,equal=match if delta else "",
                             link=f"{URL}/blob/{rev}/{path}#L{a}-L{b}"))
    pre=PRE
    if pr==1846:
        pre+="from triton.language.standard import _log2, sum, zeros_like\n"
    if old and pr not in (1846,1853):
        chunks=[wrapper(pr,chunks)]
    else:
        chunks.append(("before" if old else "after")+" = "+SYMBOL[pr])
    code=pre+"\n\n"+"\n\n\n".join(chunks)+"\n"
    compile(code,"light_extraction","exec")
    for row in meta:
        row.update(binding_sha256=digest(code))
    return code,meta


def bindings(pr):
    """Regenerate and compare the exact binding before loading from a private cache."""
    from .build import CACHE
    base=CACHE/"lightllm"
    base.mkdir(parents=True,exist_ok=True)
    ledger=[t for t in read(MANIFEST) if int(t["pr"])==pr]
    functions=[]
    for side,fun in (("old","before"),("new","after")):
        code,rows=source(pr,side)
        assert [{k:str(v) for k,v in r.items()} for r in rows]==[t for t in ledger if t["side"]==side]
        name=f"merge_light_{pr}_{side}_{digest(code)}"
        file=base/(name+".py")
        if not file.exists():
            file.write_text(code)
        assert file.read_text()==code
        spec=importlib.util.spec_from_file_location(name,file)
        m=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        functions.append(getattr(m,fun))
    return tuple(functions),ledger


def fetch():
    remote=URL+".git"
    if not repo().exists():
        run(["git","clone","--filter=blob:none","--no-checkout",remote,repo()],check=True)
    cmd=["git","-C",repo()]
    def present(rev):
        return run(cmd+["cat-file","-e",rev+"^{commit}"],stderr=DEVNULL).returncode==0
    for rev in (TIP,BASE):
        if not present(rev):
            run(cmd+["fetch","--no-tags","--filter=blob:none",remote,rev],check=True)
    for p in FRAME:
        tip=changes()[p]["tip"]
        if not present(tip):
            run(cmd+["fetch","--no-tags","--filter=blob:none",remote,f"refs/pull/{p}/head"],check=True)
        assert present(tip),tip


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--freeze",action="store_true")
    cli.add_argument("--load",action="store_true")
    cli.add_argument("--fetch",action="store_true")
    arg=cli.parse_args()
    if arg.fetch:
        fetch()
    ledger=list(frame())
    raw=[r for p in FRAME for side in ("old","new") for r in source(p,side)[1]]
    verify(LEDGER,ledger,arg.freeze)
    verify(MANIFEST,raw,arg.freeze)
    print("Scope",Counter(x["decision"] for x in ledger),"source regions",len(raw))
    if arg.load:
        for p in FRAME:
            print(p,[x.__name__ for x in bindings(p)[0]])


if __name__=="__main__":
    main()
