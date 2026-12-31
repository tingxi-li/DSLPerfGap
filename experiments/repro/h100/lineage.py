"""Recover the pinned PR sources and recompile the CPU-only lineage controls."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from experiments.merge.build import HERE, RESULTS
from experiments.merge.design import read
from experiments.merge.prepare import ROOT
from progress import RUN, REPO

DATA = Path(os.environ["MERGE_DATA"])
CLONES = RUN / "lineage"
URLS = dict(flowgpu="Oneflow-Inc/oneflow", paddlegpu="PaddlePaddle/Paddle",
            onnxruntime="microsoft/onnxruntime", pytorch="pytorch/pytorch")
URLS["llama.cpp"] = "ggml-org/llama.cpp"


def prepare():
    objects = {k: set() for k in URLS}
    for x in read(HERE / "fw_lineage_sources.csv"):
        objects[{"of": "flowgpu", "pd": "paddlegpu"}[x["project"]]].add(x["revision"])
    for x in read(HERE / "later_lineage_sources.csv"):
        if x["frame"] == "I":
            objects["llama.cpp"].add(x["revision"])
        if x["pr"] in {"7592", "13641", "151917"}:
            objects[{"J": "onnxruntime", "L": "pytorch"}[x["frame"]]].update(json.loads(x["files"]).values())
    for name, wanted in objects.items():
        assert wanted and all(re.fullmatch("[a-f0-9]{40}", k) for k in wanted)
        repo = CLONES / name
        # Fetch into independent Git databases. Keep all measurement clones untouched.
        if not repo.exists():
            shutil.copytree(DATA / name / ".git", repo / ".git")
        git = ["git", "-C", str(repo)]
        url = "https://github.com/" + URLS[name] + ".git"
        assert subprocess.check_output(git + ["remote", "get-url", "origin"], text=True).strip() == url
        cmd = git + ["cat-file", "--batch-check"]
        def check():
            listing = subprocess.check_output(cmd, input="".join(k+"\n" for k in sorted(wanted)), text=True)
            return dict(line.split()[:2] for line in listing.splitlines())
        missing = sorted(k for k, v in check().items() if v == "missing")
        print(name, len(wanted), "pinned objects,", len(missing), "missing", flush=True)
        if missing:
            subprocess.run(git + ["fetch", "--no-tags", "--no-write-fetch-head", url, *missing], check=True)
        kind = "blob" if name in ("pytorch", "onnxruntime") else "commit"
        assert check() == dict.fromkeys(wanted, kind)


def collect(panel):
    from experiments.merge import framework_frame, fw_lineage, ggml_build
    from experiments.merge import later_lineage_ggml as ggml, later_lineage_text as text
    dest = CLONES / ("records-" + panel)
    dest.mkdir(exist_ok=True)
    assert not any(dest.iterdir()), dest
    if panel == "framework":
        # Only Git reads use the extra objects. Keep toolchain include paths
        # identical to those in the original measured build commands.
        framework_frame.REPOS = {k: (url, str(CLONES / folder), rev)
                                 for k, (url, folder, rev) in framework_frame.REPOS.items()}
        fw_lineage.collect(dest)
        assert (dest / fw_lineage.INPUT).read_bytes() == (HERE / fw_lineage.INPUT).read_bytes()
        fw_lineage.compare(dest)
    if panel == "ggml":
        ggml_build.SOURCE = CLONES / "llama.cpp"
        ggml.collect(dest)
        ggml.verify_text(dest)
    if panel == "bindings":
        text.collect(CLONES, dest)
        text.padded(CLONES, dest)
        text.verify_objects(dest)
        text.verify_pad(dest)
    for path in sorted(dest.glob("*.csv")):
        os.link(path, RESULTS / path.name)


if __name__ == "__main__":
    if not __debug__ or ROOT != RUN / "source" or ROOT == REPO or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("Use the CPU-only H100 environment")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "framework", "bindings", "ggml"))
    command = parser.parse_args().command
    if command == "prepare":
        prepare()
    else:
        collect(command)
