"""Join static evidence with measured predicates and paired controls, CPU only."""
from hashlib import sha256
from statistics import median
import re

from .build import RESULTS
from .design import read
from .graph_report import ROOT, by
from .stats import data, pair, write_csv


def guards(root=RESULTS):
    default, = read(root/"host_default.csv")
    assert default["requested"] == "Release" and int(default["minimal_ndebug"])
    binaries = {r["arm"]: r for r in read(root/"host_binaries.csv")}
    assert set(binaries) == {"task", "release", "probe"}
    assert len({r["sass"] for r in binaries.values()}) == 1
    assert int(binaries["task"]["functions"]) > 0
    assert binaries["probe"]["translation_unit"] == binaries["release"]["translation_unit"]
    builds = {r["file"]: r["digest"] for r in read(root/"control_builds.csv")}
    for key, binary in binaries.items():
        assert int(binary["ndebug"]) == int(key == "release")
        if key != "task":
            assert builds[binary["file"]] == binary["digest"]
    tests = read(root/"host_guards.csv")
    assert len(tests) == 12 and len({r["guard"] for r in tests}) == 2
    out = {}
    for r in tests:
        key = r["source"], int(r["ndebug"]), r["env"]
        assert key not in out and int(r["capture"]) == 0
        seen = -1 if key[0] == "git" or key[2] == "unset" else int(key[2])
        assert int(r["helper_reads"]) == seen
        enabled = int(r["direct"])
        assert enabled == (seen if seen >= 0 else 1-key[1])
        out[key] = enabled
    return out


def worker(case, run, switches, root=RESULTS):
    records = data(root/"controls"/f"{case}-{run}.jsonl.gz")
    assert not records[1]["smoke"] and records[1]["run"] == run
    assert records[1]["controls"] == sha256((root/"control_builds.csv").read_bytes()).hexdigest()
    observed, = [x for x in records if x["kind"] == "sync"]
    env = observed["env"] or "unset"
    assert env == ("unset" if case == "routing" else "0")
    for k, enabled in enumerate(("probe", "release")):
        assert switches["task", k, env] == int(observed["predicate"][enabled])
    checks = {(x["index"], x["phase"], x["arm"]): x for x in records if x["kind"] == "check"}
    assert len(checks) == 12*5*2
    made = set()
    for r in records:
        if r["kind"] != "time":
            continue
        i, phase, prep = r["index"], r["phase"], r["prep"]
        assert (i, phase, prep) not in made
        made.add((i, phase, prep))
        _, e, k = map(int, re.match(r"t(\d+)_e(\d+)_k(\d+)_", r["name"]).groups())
        z = r["samples"]
        assert set(z) == {"old", "aa", "probe", "release", "new"}
        assert len(r["order"]) == 31 and all(sorted(o) == sorted(z) for o in r["order"])
        assert all(len(v) == 31 for v in z.values())
        for a, b in (("old","new"), ("old","probe"), ("old","release"), ("probe","release"),
                     ("new","probe"), ("old","aa")):
            tests = [checks[i, phase, arm] for arm in (a, b)]
            yield dict(case=case, env=env, run=run, index=i, name=r["name"], phase=phase, prep=prep,
                       baseline=a, arm=b, within_shape_limit=int(e <= 128 and k <= 8),
                       task_sync=int(phase == "direct" and switches["task", 0, env]),
                       git_debug_predicate=int(phase == "direct" and switches["git", 0, env]),
                       git_release_predicate=int(phase == "direct" and switches["git", 1, env]),
                       valid=int(all(c["passed"] for c in tests)), exact=int(all(c["exact"] for c in tests)),
                       **pair(z[a], z[b]))
    assert len(made) == 12*3


def aggregate(rows):
    keys = ("case","env","index","name","phase","prep","baseline","arm","task_sync",
            "git_debug_predicate","git_release_predicate","within_shape_limit")
    for name, trials in by(rows, keys).items():
        assert sorted(r["run"] for r in trials) == [0,1,2]
        held = [r for r in trials if r["run"]]
        out = dict(zip(keys, name))
        good = all(r["valid"] for r in held)
        out.update(valid=min(r["valid"] for r in trials), exact=min(r["exact"] for r in trials),
                   lower=min(r["lo"] for r in held), upper=max(r["hi"] for r in held))
        out.update(harmed=int(good and out["lower"]>1.20), gain=int(good and out["upper"]<1/1.1))
        out.update({k:median(r[k] for r in trials) for k in ("old_us","new_us","delta","ratio")})
        out.update({f'ratio{x["run"]}':x["ratio"] for x in trials})
        yield out


if __name__ == "__main__":
    state = guards()
    runs = [r for c in ("routing", "routing0") for j in range(3) for r in worker(c, j, state)]
    write_csv(ROOT/"host_runs.csv", runs)
    table = list(aggregate(runs))
    write_csv(ROOT/"host_summary.csv", table)
    print("Host controls", len(table), "contrasts,", sum(not r["valid"] for r in table), "invalid")
