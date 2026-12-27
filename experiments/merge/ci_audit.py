"""Keep PR metadata and the observable Actions evidence distinct from our gate."""
import argparse
import csv
import json
from pathlib import Path
import re

from .build import HERE, RESULTS
from .design import read
from .fg_design import SKIP
from .stats import write_csv

TEST = re.compile(r"^(unit-test|PR Test( Extra)?|NVIDIA GPU|PR #)",re.I)
NAME = re.compile(r"bench|performance|perf[. :/_-]|regress",re.I)


def prepare(file):
    raw = json.loads(file.read_text())
    jobs, workflows, items = [], [], []
    for v in raw:
        base = v["url"].split("/pull/")[0]+"/actions/runs/"
        items.append({k:v[k] for k in ("url","number","merged_at","head_sha","merge_commit_sha")})
        for run in v["runs"]:
            url = base+str(run["id"])
            pull = TEST.search(run["name"]) and run["conclusion"] in ("success","failure")
            assert bool(pull) == ("jobs" in run)
            workflows.append(dict(pr=v["url"], run_id=run["id"], name=run["name"],
                                  status=run["status"], conclusion=run["conclusion"],
                                  url=url, jobs_viewed=len(run.get("jobs",[])) if pull else None))
            for x in run.get("jobs",[]):
                if not NAME.search(x["name"]):
                    continue
                jobs.append(dict(pr=v["url"], run_id=run["id"], name=x["name"],
                                 conclusion=x["conclusion"], url=url+"/job/"+str(x["id"])))
    for name, rows in [("heads",items),("workflows",workflows),("matching_jobs",jobs)]:
        write_csv(HERE/("ci_"+name+".csv"), rows)


def report(dest=RESULTS/"tables"):
    inputs = {}
    for arm in ("merges","history","dispatch","lineage","native"):
        for x in read(HERE/(arm+".csv")):
            if arm == "history" and int(x["pr"]) in SKIP:
                continue
            target = x["merge_commit_sha" if arm=="merges" else "after"]
            assert inputs.setdefault(x["url"],target) == target
    heads = read(HERE/"ci_heads.csv")
    workflows = read(HERE/"ci_workflows.csv")
    jobs = read(HERE/"ci_matching_jobs.csv")
    assert len(heads) == len(inputs) == 119 and {x["url"] for x in heads} == inputs.keys()
    assert set(x["pr"] for x in workflows+jobs).issubset(inputs)
    summary = []
    for x in heads:
        assert x["merge_commit_sha"] == inputs[x["url"]]
        w,j = [[z for z in source if z["pr"]==x["url"]] for source in (workflows,jobs)]
        summary.append(dict(pr=x["url"], head=x["head_sha"], merged=x["merged_at"],
                            actions=len(w), action_success=sum(z["conclusion"]=="success" for z in w),
                            runs_sampled=sum(z["jobs_viewed"]!="" for z in w),
                            jobs_sampled=sum(int(z["jobs_viewed"] or 0) for z in w),
                            name_matches=len(j), name_success=sum(z["conclusion"]=="success" for z in j)))
    write_csv(dest/"ci_observations.csv",summary)
    for k in list(summary[0])[3:]:
        print(k,"items",sum(x[k] for x in summary),"PRs",sum(x[k]>0 for x in summary))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source",type=Path)
    p.add_argument("--dest", type=Path,default=RESULTS/"tables")
    a=p.parse_args()
    if a.source:
        prepare(a.source)
    report(a.dest)
