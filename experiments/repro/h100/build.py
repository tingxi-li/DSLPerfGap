"""CPU build steps for the isolated H100 measurement copy."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from experiments.merge.prepare import BUILDS, FRAMEWORK_TARGETS, ROOT, check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modules", nargs="+", choices=(*BUILDS[1:], "round_listing", "mapping_build"))
    args = parser.parse_args()
    run = Path(os.environ["STUDY_RUN"]).resolve()
    if (ROOT != run / "source" or ROOT == Path(__file__).resolve().parents[3]
            or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
            or os.environ.get("TORCH_CUDA_ARCH_LIST") != "9.0"):
        raise ValueError("Use the CPU environment of the separate H100 copy")
    check()
    logs = run / "logs" / "build"
    logs.mkdir(exist_ok=True, parents=True)
    errors = []
    for name in args.modules:
        commands = [FRAMEWORK_TARGETS.get(name, (name,))]
        if name == "soft_round_build":
            commands.append(("round_listing", "--capture"))
        if name == "round_listing":
            commands = [("round_listing", "--capture")]
        stamp = time.time_ns()
        log = logs / f"{name}.{stamp}.log"
        print("BEGIN", name, log.name, flush=True)
        with log.open("x") as f:
            for mod, *opts in commands:
                command = [sys.executable, "-u", "-m", "experiments.merge." + mod, *opts]
                result = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
                if result.returncode:
                    errors.append(name)
                    break
        print("END", name, result.returncode, round((time.time_ns() - stamp) / 1e9, 1), flush=True)
    if errors:
        raise SystemExit("Failed builds: " + " ".join(errors))


if __name__ == "__main__":
    main()
