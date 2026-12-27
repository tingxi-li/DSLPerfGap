"""Five merged performance changes to a single detection primitive.

The public benchmark inputs, pre-merge evidence, installation environment
and old/new source locations are kept distinct.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess

from .build import HERE
from .design import read
from .native_build import GIT
from .stats import write_csv

PROJECT = "pytorch/vision"
TREE = GIT/"vision-history"
HEAD = "4174d08e42fb04453a373a1208bb086913347adf"
PRS = (1704, 3426, 4990, 8766, 8925)
SLUG = {1704:"mask", 3426:"per_class", 4990:"raise_5k", 8766:"device", 8925:"raise_25k"}
CUTS = {3426:(None, 1000), 4990:(1000, 5000), 8766:(5000,5000), 8925:(5000,25000)}
KERNEL = {1704:("divide", "skip_mul"), 3426:("early",)*2,
          4990:("host",)*2, 8766:("host","device"), 8925:("device",)*2}
WRAPPER = {1704:("legacy",)*2, 3426:("initial","early"), 4990:("start","five"),
           8766:("review",)*2, 8925:("review","last")}
TARGETS = ("nms", "batched_nms", "_batched_nms_coordinate_trick", "_batched_nms_vanilla")


def digest(body):
    return hashlib.sha256(body.encode() if isinstance(body,str) else body).hexdigest()


def git(*args):
    return subprocess.check_output(["git","-C",TREE,*args],text=True)


def code_path(p):
    return "torchvision/csrc/"+("cuda/nms_cuda.cu" if p == 1704 else "ops/cuda/nms_kernel.cu")


def locations(p):
    loc = code_path(p)
    return dict(src=loc, helper=loc.rsplit("/",1)[0]+"/cuda_helpers.h",
                boxes="torchvision/ops/boxes.py", utils="torchvision/utils.py")


def extract(body, names):
    tree = ast.parse(body)
    parts = [v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name in names]
    return {v.name:ast.get_source_segment(body,v) for v in parts}


def manifest(upstream):
    for p, entry in zip(PRS, upstream["records"], strict=True):
        assert entry["number"] == p and entry["url"] == f"https://github.com/{PROJECT}/pull/{p}"
        new = entry["merge_commit_sha"]
        old = git("rev-parse", new+"^1").strip()
        assert git("merge-base", "--is-ancestor", new, HEAD) == ""
        assert git("show","-s","--format=%s",new).strip().endswith(f"(#{p})")
        row = dict(pr=p, case=SLUG[p], url=entry["url"], merged=entry["merged_at"],
                   old=old, new=new, api_base=entry["base_sha"], api_head=entry["head_sha"],
                   body_sha=digest(entry["body"].replace("\r","")))
        if p == 8766:
            item = upstream["reported"]
        elif p in (3426,4990):
            item = upstream["old"]
        else:
            item = entry
        row.update(evidence=item["url"], evidence_sha=digest(item["body"].replace("\r","")))
        for label, path in locations(p).items():
            row[label]=path
            for k,rev in zip(("old","new"),(old,new)):
                row[k+"_"+label] = git("rev-parse", f"{rev}:{path}").strip()
        yield row


def published(upstream):
    body = upstream["reported"]["body"].replace("\r","")
    assert "iou_threshold=.7" in body and "NUM_EXP = 30" in body
    numbers = re.findall(r"num_boxes = (\d+) med = ([0-9.]+)ms \+- ([0-9.]+)",body)
    assert len(numbers)==10
    for side, block in (("host",numbers[:5]),("device",numbers[5:])):
        assert [int(t[0]) for t in block] == [10,100,1000,10000,100000]
        for n,ms,spread in block:
            yield dict(pr=8766,n=n,classes=0,arm=side,median_ms=ms,spread_ms=spread)
    body = upstream["records"][-1]["body"].replace("\r","")
    assert "iou_threshold=.7" in body and "NUM_EXP = 30" in body
    groups = re.split(r"WITH NUM_CLASSES = (\d+)",body)
    assert len(groups)==5
    for c,section in zip(groups[1::2],groups[2::2],strict=True):
        numbers = re.findall(r"num_boxes = (\d+) med = ([0-9.]+)ms \+- ([0-9.]+)",section)
        assert len(numbers)==16
        for j,(n,ms,spread) in enumerate(numbers):
            yield dict(pr=8925,n=n,classes=c,arm=("offset","loop")[j%2],median_ms=ms,spread_ms=spread)


def verify():
    revisions = {int(q["pr"]):q for q in read(HERE/"nms_revisions.csv")}
    assert tuple(revisions)==PRS
    kernel, wrapper = {}, {}
    for p,r in revisions.items():
        for j,v in enumerate(("old","new")):
            for k in ("src","helper","boxes","utils"):
                assert re.fullmatch("[0-9a-f]{40}",r[v+"_"+k])
            buffers=(r[v+"_src"], r[v+"_helper"])
            assert kernel.setdefault(KERNEL[p][j], buffers) == buffers
            if p in WRAPPER:
                files = (r[v+"_boxes"], r[v+"_utils"] if p==4990 else "")
                assert wrapper.setdefault(WRAPPER[p][j], files) == files
        assert (r["new_src"] != r["old_src"]) == (p in (1704,8766))
        assert (r["old_boxes"] != r["new_boxes"]) == (p in (3426,4990,8925))
    assert len(set(kernel.values()))==len(kernel)==5
    assert len(set(wrapper.values()))==len(wrapper)==7
    assert revisions[1704]["api_base"] != revisions[1704]["old"]
    labels = read(HERE/"nms_public.csv")
    assert len(labels)==42 and all(float(r["median_ms"]) > 0 for r in labels)
    return revisions


def file(r, side, label):
    key = r[side]+":"+r[label]
    assert git("rev-parse",key).strip()==r[side+"_"+label]
    return git("show",key)


def bindings():
    """Read each distinct set of Python entry points and each native pair once."""
    kernels, wrappers = {}, {}
    for p,r in verify().items():
        for j,side in enumerate(("old","new")):
            k=KERNEL[p][j]
            if k not in kernels:
                kernels[k] = (file(r,side,"src"),file(r,side,"helper"))
            if p not in WRAPPER:
                continue
            h=WRAPPER[p][j]
            if h in wrappers:
                continue
            code=extract(file(r,side,"boxes"),TARGETS)
            assert tuple(code)==TARGETS[:2 if h in ("legacy","initial") else 4]
            assert code["nms"].count("torch.ops.torchvision.nms(")==1
            if p==4990:
                code.update(extract(file(r,side,"utils"),("_log_api_usage_once",)))
            wrappers[h]=code
    for f in ("review","last"):
        for key in (TARGETS[0],*TARGETS[2:]):
            assert wrappers[f][key]==wrappers["last"][key]
    return kernels,wrappers


def setup():
    if not TREE.exists():
        subprocess.run(["git","clone","--no-checkout","--filter=blob:none","https://github.com/"+PROJECT+".git",
                        str(TREE)],check=True)
    if subprocess.run(["git","-C",TREE,"cat-file","-e",HEAD+"^{commit}"]).returncode:
        subprocess.run(["git","-C",TREE,"fetch","origin",HEAD],check=True)
    for r in verify().values():
        assert git("rev-parse",r["new"]+"^").strip()==r["old"]
    kernels,wrappers=bindings()
    print("verified",list(kernels),list(wrappers),flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--metadata",type=Path,help="Local archival API responses")
    arg=cli.parse_args()
    if arg.metadata:
        source=json.loads(arg.metadata.read_text())
        write_csv(HERE/"nms_revisions.csv",list(manifest(source)))
        write_csv(HERE/"nms_public.csv",list(published(source)))
    setup()
