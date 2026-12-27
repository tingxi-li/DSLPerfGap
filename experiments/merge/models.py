"""Pinned, public pretrained weights accessed only through local snapshots."""
from collections import defaultdict
from pathlib import Path
import subprocess

from experiments.pilot.assets import DATA, digest
from .design import HERE, read


def resources():
    groups = defaultdict(list)
    for r in read(HERE/"resources.csv"):
        groups[r["id"]].append(r)
    return groups


def directory(key):
    return DATA / "merge_models" / key


def verify(key):
    for r in resources()[key]:
        path = directory(key)/r["file"]
        assert path.stat().st_size == int(r["size"]) and digest(path) == r["sha256"], path
    return resources()[key]


def download(key):
    folder = directory(key)
    folder.mkdir(exist_ok=True, parents=True)
    for r in resources()[key]:
        path = folder/r["file"]
        if not path.exists():
            tmp = path.with_suffix(".part")
            url = "https://huggingface.co/{repo}/resolve/{revision}/{file}".format(**r)
            subprocess.run(["curl", "-fsSL", "--retry", "4", "--connect-timeout", "15",
                            url, "-o", tmp], check=True)
            assert tmp.stat().st_size == int(r["size"]) and digest(tmp) == r["sha256"]
            tmp.replace(path)
    print(key, len(verify(key)), "verified", flush=True)


if __name__ == "__main__":
    import sys
    for key in sys.argv[1:] or resources():
        download(key)
