"""Repackage the recorded RQ2 supplement with an embedded file manifest."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT/"work"/"rq2-transfer.zip"
BASE = """# When GPU Kernel Optimizations Regress

## RQ2 · Which explanations transfer across implementations?

Start with the [16-page supplement in Chinese](work/rq2-transfer.pdf),
the [English account](analysis/rq2_transfer_en.md) or the
[offline explorer](work/rq2-transfer.html). The [linked report](analysis/rq2_transfer_zh.md)
takes you directly to the CSVs and scripts. The [original A100 study](work/a100-findings.pdf)
sets the context for all three research questions.

From this directory verify the extracted files with
`sha256sum -c FILES.sha256`. Use the [reproduction guide](experiments/transfer/README.md)
to recreate the tables. Python 3.12 with NumPy 1.26.4 is enough to run
`python -m experiments.transfer.verify`. The independent numerical check
`python -I -S experiments/transfer/crosscheck.py` uses only the standard library.

All 44 new run logs are included. The 174-change study contributes
a historical comparison index and contextual tables. Its full data and
references within the earlier protocols remain available in the
[original repository](https://github.com/tingxi-li/DSLPerfGap/tree/81ab879).
This supplement contains neither third-party checkouts nor executable GPU
libraries. Rebuilding uses the upstream Git revisions and source hashes in
the included manifests.
"""
SHARED = """
experiments/pilot/PROTOCOL.md experiments/pilot/assets.py experiments/pilot/common.py
experiments/pilot/results/environment.txt
experiments/merge/__init__.py experiments/merge/driver_graph.py experiments/merge/locked.sh
experiments/merge/MAPPING.md experiments/merge/BAGS.md experiments/merge/SEGMENTS.md
experiments/merge/LANES.md experiments/merge/ROLLBACK.md
experiments/merge/results/tables/change_index.csv experiments/merge/results/tables/rq2_dimensions.csv
experiments/merge/results/tables/mapping_primary.csv experiments/merge/results/tables/rq2_inventory.csv
analysis/merge/book.py analysis/merge/figures.py analysis/merge/print.css
analysis/merge/typeset.py analysis/merge/view-requirements.txt
analysis/rq2_transfer_en.md analysis/rq2_transfer_zh.md
work/a100-findings.pdf work/rq2-transfer.pdf work/rq2-transfer.html
work/transfer-controls.pdf work/transfer-evidence.pdf work/transfer-grid.pdf work/transfer-lanes.pdf
work/transfer-native.pdf work/transfer-scale.pdf
""".split()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def files():
    members = set(SHARED)
    name = "FILES.sha256"
    if (ROOT/name).exists() and not (ROOT/".git").exists():
        members.update(s[66:] for s in (ROOT/name).read_text().splitlines() if s[66:]!="README.md")
    else:
        listed = subprocess.check_output(
            ["git","ls-files","-z","--","experiments/transfer","analysis/transfer"], cwd=ROOT)
        members.update(s for s in listed.decode().split("\0") if s)
    assert sum(s.endswith(".jsonl.gz") for s in members)==44
    assert sum(s.startswith("experiments/transfer/results/tables/") for s in members)==21
    assert "experiments/transfer/bundle.py" in members
    result = {"README.md": BASE.encode()}
    for path in sorted(members):
        file = ROOT/path
        assert file.is_file() and not file.is_symlink() and file.resolve().is_relative_to(ROOT)
        assert file.suffix in (".md",".txt",".py",".pdf",".html",".css",".svg",".csv",".gz",".sha256",".sh")
        result[path] = file.read_bytes()
    for path, data in result.items():
        if not path.endswith(".md") or path.startswith(("experiments/pilot/", "experiments/merge/")):
            continue
        for link in re.findall(r"\]\(([^)]+)\)", data.decode()):
            if link.startswith(("#","https://")):
                continue
            expected = (ROOT/path).parent.joinpath(link.split("#")[0]).resolve().relative_to(ROOT).as_posix()
            assert expected in members or any(s.startswith(expected+"/") for s in members), (path,link)
    result[name] = "".join(f"{digest(result[p])}  {p}\n" for p in sorted(result)).encode()
    return result


def bundle(out):
    content = files()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as d:
        src=Path(d)/"output.zip"
        with ZipFile(src,"w") as z:
            for path, data in content.items():
                info = ZipInfo(path, (2026,12,27,0,0,0))
                info.create_system = 3
                info.external_attr = (0o100755 if path.endswith(".sh") else 0o100644)<<16
                z.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
        with ZipFile(src) as z:
            assert z.namelist() == list(content) and z.testzip() is None
            for path, data in content.items():
                assert z.read(path) == data
        src.replace(out)
    print(f"{len(content)} members, {out.stat().st_size} bytes")
    print(digest(out.read_bytes()), "  ", out.relative_to(ROOT) if out.is_relative_to(ROOT) else out, sep="")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=OUTPUT)
    args=cli.parse_args()
    if args.out.suffix!=".zip":
        cli.error("Output must be a zip file")
    bundle(args.out.resolve())
