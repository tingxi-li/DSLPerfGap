"""Prespecified search on two new code bases, before reading timings."""
import argparse
import os
from pathlib import Path
import re
import subprocess

from .build import HERE
from .stats import write_csv

DATA = Path(os.getenv("MERGE_DATA", "/tmp/merge_study"))
REPOS = {
    "bnb": ("bitsandbytes", "bitsandbytes-foundation/bitsandbytes",
            "43bbf8bdef94f0120dba1a7180fd4baa9e077f04"),
    "fla": ("flash-linear-attention", "fla-org/flash-linear-attention",
            "c898686004183bd44ee31e6f0cd02cea4a109c20"),
}
FILES = {
    "bnb": r"csrc/(?:kernels\.cu|ops\.cu|gemm_4bit[^/]*\.cu[h]?)$",
    "fla": r"fla/modules/norm/(?:fused_norm_gate|l2norm|layernorm|layernorm_gated|layernorm_quant)\.py$",
}
PERF = r"perf|optimi|speed|improv|faster|accelerat|latency|throughput|regress"
MERGED = r"(?:\(#|Merge pull request #)(\d+)"


def git(repo, *args):
    return subprocess.check_output(["git", "-C", DATA/REPOS[repo][0], *args], text=True)


def rows():
    for repo, (_, slug, tip) in REPOS.items():
        for path in git(repo, "ls-tree", "--name-only", "-r", tip).splitlines():
            if not re.fullmatch(FILES[repo], path):
                continue
            changes = git(repo, "log", "--first-parent", "--follow", "--format=%H%x09%cI%x09%s",
                          tip, "--", path).splitlines()
            for row in changes:
                sha, time, title = row.split("\t", 2)
                pr = re.search(MERGED, title)
                if title.startswith("Merge pull request #"):
                    body = git(repo, "show", "--no-patch", "--format=%b", sha).strip().splitlines()
                    if body:
                        title += " " + body[0]
                number = int(pr[1]) if pr else None
                yield dict(repo=repo, tip=tip, file=path, merge=sha, time=time, title=title, pr=number,
                           url=f"https://github.com/{slug}/pull/{number}" if pr else "",
                           match=int(bool(number and re.search(PERF, title, re.I))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=HERE/"replication_frame.csv")
    args = p.parse_args()
    audit = list(rows())
    write_csv(args.out,audit)
    selected = {(r["repo"],r["pr"]):r["title"] for r in audit if r["match"]}
    print(len(audit),"rows",len(selected),"candidates")
    for k,v in sorted(selected.items()):
        print(*k,v)
