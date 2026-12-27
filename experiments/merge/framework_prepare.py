"""Check or initialize just the immutable source inputs for the additional 40 PRs.

A source directory that already exists is never checked out, fetched into or reset.
Run without --fetch for a local check, including the complete first-parent screen.
"""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

from .framework_frame import DATA, REPOS, rebuild, candidates
from .framework_build import INCLUDE, check_dep

BRANCHES = {"of": "master", "pd": "develop"}
EIGEN = "https://gitlab.com/libeigen/eigen.git"


def prepare(fetch=False):
    if fetch:
        DATA.mkdir(parents=True, exist_ok=True)
    for project, (repo, folder, pin) in REPOS.items():
        root = DATA/folder
        if fetch and not root.exists():
            subprocess.run(["git", "clone", "--single-branch", "--branch", BRANCHES[project],
                            "--no-tags", "--no-checkout", f"https://github.com/{repo}.git", root], check=True)
        subprocess.run(["git", "-C", root, "cat-file", "-e", pin+"^{commit}"], check=True)
        print(project, repo, pin, flush=True)
    for name, pin in INCLUDE.items():
        root = DATA / Path(name).parts[0]
        if fetch and not root.exists():
            url = EIGEN if name == "eigen" else "https://github.com/NVIDIA/cutlass.git"
            subprocess.run(["git", "init", "--quiet", root], check=True)
            subprocess.run(["git", "-C", root, "fetch", "--no-tags", "--depth=1", url, pin], check=True)
            subprocess.run(["git", "-C", root, "checkout", "--detach", pin], check=True)
        assert (DATA/name).is_dir(), name
        print(check_dep("-I"+str(DATA/name)), flush=True)
    rebuild(None, list(candidates()), False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Fetch missing source repositories")
    prepare(parser.parse_args().fetch)
