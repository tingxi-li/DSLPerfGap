"""Materialize the original source trees from exact first-parent edges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import tarfile

from .design import HERE, read
from .build import CACHE

REPO = Path(os.environ.get("MERGE_DATA", CACHE.parent)) / "FlagGems"
END = "49c2abff9d579b2cc5ef2c1c9bdad34caab06b0d"
GIT_URL = "https://github.com/flagos-ai/FlagGems.git"


def history():
    return {int(row["pr"]): row for row in read(HERE / "history.csv") if row["module"]}


def tree(sha):
    return CACHE / "tree" / sha / "src/flag_gems"


def git(*args):
    return subprocess.check_output(["git", "-C", REPO, *args], text=True).strip()


def snapshot(sha):
    dest = tree(sha).parents[1]
    if (dest / "READY").is_file():
        return
    dest.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen(["git", "-C", REPO, "archive", sha, "--", "src/flag_gems"],
                          stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
            archive.extractall(dest, filter="data")
        if proc.wait():
            raise RuntimeError(sha)
    (dest / "READY").write_text(sha + "\n")


def prepare(selected, workers):
    if not REPO.exists():
        subprocess.run(["git", "clone", "--no-checkout", "--no-tags", "--single-branch",
                        GIT_URL, REPO], check=True)
    revisions = set()
    chain = set(git("rev-list", "--first-parent", END).splitlines())
    for pr, row in history().items():
        if selected and pr not in selected:
            continue
        assert row["after"] in chain
        assert git("rev-parse", row["after"]+"^1") == row["before"]
        assert f"(#{pr})" in git("show", "-s", "--format=%s", row["after"])
        revisions.update([row["before"], row["after"]])
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(snapshot, sorted(revisions)))
    print("Prepared source trees:", len(revisions))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--only", nargs="+", type=int)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    prepare(args.only, args.workers)
