"""Export the Ada replication and its A100 references for offline CPU analysis."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from experiments.merge.prepare import ROOT, sources

from .primary import HERE, read
from .verify import RESULTS, checksums, digest

OUTPUT = ROOT / "work/ada-675.zip"
GUIDE = """# 从 A100 到 RTX 6000 Ada

[打开离线交互图](work/ada-675.html) · [阅读 PDF](work/ada-675.pdf) · [逐表核查](experiments/ada/REPORT.md)

本地导出包含两台设备的原始记录、计时与分析程序、实验计划、排除记录和构建清单。先阅读
[复核说明](experiments/ada/README.md)。在解压后的目录中，可用 Python 3.12.3 核查主结果。

~~~bash
sha256sum --quiet -c FILES.sha256
python3.12 -S -m experiments.ada.verify
python3.12 -S analysis/ada/check_explorer.py
python3.12 -S analysis/ada/report.py --check
~~~

完整重算需要 Git 的 apply 子命令和 [CPU 依赖](experiments/merge/audit-requirements.txt)。
安装后，可离线执行 `python -m experiments.ada.verify --full --jobs 4`。
需要重建环境和重新计时时，请从 Git 工作区操作。此包未包含模型权重、外部仓库和编译缓存。

[A100 主研究](work/a100-findings.pdf) · [A100 RQ2](work/rq2-transfer.pdf)
"""


def members():
    """Keep staging directories, model assets and unrelated workspace files out of the export."""
    checksums(RESULTS)
    listed = subprocess.check_output(["git", "ls-files", "-z", "--", "experiments/merge", "experiments/transfer"],
                                     cwd=ROOT).decode().split("\0")
    paths = {ROOT / name for name in listed if name}
    paths.update(p for p in sources() if p.is_relative_to(ROOT / "experiments/pilot"))
    paths.add(ROOT / "experiments/merge/test_audit.py")
    for folder, suffixes in ((HERE, {".md", ".sh", ".py", ".patch", ".sha256"}),
                             (ROOT / "analysis/ada", {".py", ".html", ".css", ".js"})):
        paths.update(p for p in folder.iterdir() if p.suffix in suffixes)
    paths.update((ROOT / "analysis/ada/figures").glob("*.svg"))
    paths.update(ROOT / "work" / name for name in (
        "ada-675.pdf", "ada-675.html", "a100-findings.pdf", "rq2-transfer.pdf",
        "merge-a100.zip.sha256", "rq2-transfer.zip.sha256"))
    paths.add(RESULTS / "sha256.csv")
    paths.update(RESULTS / r["file"] for r in read(RESULTS / "sha256.csv"))
    assert sum(p.suffix == ".csv" and p.is_relative_to(ROOT / "experiments/merge/results/tables")
               for p in paths) == 1179
    for path in sorted(paths):
        assert path.is_file() and path.resolve() == path
        name = path.relative_to(ROOT).as_posix()
        assert not set("\n\r\\") & set(name)
        yield name, path


def put(z, name, data):
    item = ZipInfo(name, (2026, 12, 28, 0, 0, 0))
    item.create_system = 3
    item.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
    codec = ZIP_STORED if name.endswith((".gz", ".zip", ".pdf")) else ZIP_DEFLATED
    z.writestr(item, data, compress_type=codec, compresslevel=6)
    return sha256(data).hexdigest()


def bundle(out):
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        file = Path(tmp) / "replication.zip"
        with ZipFile(file, "w") as z:
            hashes = {"README.md": put(z, "README.md", GUIDE.encode())}
            for name, path in members():
                assert name not in hashes
                hashes[name] = put(z, name, path.read_bytes())
            body = "".join(f"{h}  {p}\n" for p, h in sorted(hashes.items()))
            hashes["FILES.sha256"] = put(z, "FILES.sha256", body.encode())
        with ZipFile(file) as z:
            assert z.namelist() == list(hashes)
            for name, expected in hashes.items():
                assert sha256(z.read(name)).hexdigest() == expected, name
        file.replace(out)
    print(f"{len(hashes)} members, {out.stat().st_size} bytes")
    print(digest(out), out.relative_to(ROOT) if out.is_relative_to(ROOT) else out, sep="  ")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUTPUT)
    args = cli.parse_args()
    target = args.out.resolve()
    if not __debug__ or target.suffix != ".zip" or target.is_relative_to(ROOT / "experiments"):
        cli.error("Enable assertions and choose a .zip file outside experiments/")
    bundle(target)
