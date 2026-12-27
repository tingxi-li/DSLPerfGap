"""Download and verify public W8A8 model files without loading model code."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

from .build import HERE
from .design import read
from .models import directory
from .moe_assets import get, digest
from .stats import write_csv

MANIFEST = HERE / "w8_weights.csv"
KEYS = {
    "w8l1": "RedHatAI/Llama-3.2-1B-Instruct-quantized.w8a8",
    "w8q15": "RedHatAI/Qwen2.5-1.5B-Instruct-quantized.w8a8",
    "w8l8": "RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8",
}


def snapshot(data):
    for key, repo in KEYS.items():
        meta = json.loads((data/(repo.split("/")[-1]+".json")).read_text())
        assert meta["id"] == repo and not meta["gated"] and not meta["private"]
        for file in meta["siblings"]:
            name = file["rfilename"]
            if "/" in name or not (name.endswith((".json", ".safetensors")) or
                                   name in ("LICENSE", "README.md", "merges.txt", "USE_POLICY.md")):
                continue
            yield dict(id=key, repo=repo, revision=meta["sha"], file=name, size=file["size"],
                       oid=file["blobId"], sha256=file.get("lfs", {}).get("sha256", ""))


def verify(key):
    rows = [r for r in read(MANIFEST) if r["id"] == key]
    for row in rows:
        path = directory(key)/row["file"]
        assert row["repo"] == KEYS[key]
        assert path.stat().st_size == int(row["size"]) and digest(path) == row["sha256"]
    assert len(rows) >= 5 and len({r["revision"] for r in rows}) == 1
    return rows


if __name__ == "__main__":
    tasks = list(snapshot(Path(sys.argv[1]))) if sys.argv[1:] else read(MANIFEST)
    with ThreadPoolExecutor(max_workers=3) as pool:
        downloaded = list(pool.map(get,tasks))
    if sys.argv[1:]:
        write_csv(MANIFEST,downloaded)
