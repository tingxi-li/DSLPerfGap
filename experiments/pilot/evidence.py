"""Bundle generated source, without binaries, installed dependencies or weights."""
import argparse
import csv
import gzip
import hashlib
from io import BytesIO
from pathlib import Path
import tarfile

from .assets import DATA, digest
from .report import RESULTS


def entries(folder):
    for name in ("codegen_old", "codegen_new", "layout_old", "layout_new", "releases",
                 "scoring_old", "scoring_new", "edges"):
        with (folder / (name + ".csv")).open() as f:
            for r in csv.DictReader(f):
                if name == "releases":
                    base = Path("versions") / r["version"]
                elif name == "edges":
                    base = Path("edges") / r["version"]
                elif name.startswith("scoring"):
                    base = Path("scoring") / name.split("_")[1]
                else:
                    base = Path("codegen") / name.split("_")[1]
                yield (base / f"{r['case']}_{r['sm']}.cu").as_posix(), r["cuda_sha"]


def archive(folder):
    dest = folder / "generated_cuda.tar.gz"
    with dest.open("wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as out:
            for path, sha in sorted(entries(folder)):
                src = DATA / path
                assert digest(src) == sha
                info = tarfile.TarInfo(path)
                info.size = src.stat().st_size
                out.addfile(info, BytesIO(src.read_bytes()))


def check(folder):
    expected = dict(entries(folder))
    with tarfile.open(folder / "generated_cuda.tar.gz", mode="r:gz") as data:
        assert set(data.getnames()) == expected.keys()
        for item in data:
            text = data.extractfile(item).read()
            assert hashlib.sha256(text).hexdigest() == expected[item.name]
    print("Verified", len(expected), "generated CUDA files")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=RESULTS)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if not args.verify:
        archive(args.out)
    check(args.out)
