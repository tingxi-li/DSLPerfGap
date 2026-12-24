"""Attention workload interventions and held-out cached forward measurements."""
import argparse
from pathlib import Path
from statistics import median

from .report import RESULTS, read, save, stats, ratio


def attention(folder):
    for run in (0, 1):
        path = folder / f"paged{run}.jsonl.gz"
        if not path.exists():
            continue
        checks = {}
        for r in read(path):
            if r["kind"] not in ("time", "check"):
                continue
            key = tuple(r["totals"]), r["heads"], tuple(r["lengths"])
            if r["kind"] == "check":
                checks[key] = r
                continue
            check = checks[key]
            x, y = (r["samples"][a] for a in ("source", "target"))
            assert len(x) == len(y) == 31
            med, lo, hi = ratio(y, x)
            yield dict(run=run, totals="/".join(map(str, r["totals"])), heads=r["heads"],
                       queries="/".join(map(str, r["lengths"])), prep=r["prep"],
                       source_us=median(x), target_us=median(y), relative=med, lo=lo, hi=hi,
                       passed=check["passed"], max_abs=check["max_abs_error"],
                       source_l2=check["source"]["rel_l2"], target_l2=check["target"]["rel_l2"])


def decode(folder):
    for run in (0, 1):
        path = folder / f"decode{run}.jsonl.gz"
        if not path.exists():
            continue
        rows = read(path)
        assert not rows[1]["smoke"]
        ids = rows[1]["docs"]
        for length in (512, 2048):
            for chunk in (1, 128):
                for phase, prep in (("op", "repeat"), ("op", "evict"), ("write", "repeat"), ("full", None)):
                    group = [r for r in rows if r.get("length") == length and r["chunk"] == chunk
                             and r.get("phase") == phase]
                    times = [r for r in group if r["kind"] == "time" and r["prep"] == prep]
                    assert [r["request"] for r in times] == ids
                    values = stats(times)
                    aa = ratio(values["aa"], values["source"]) if phase == "full" else (None,)*3
                    for arm, x in values.items():
                        checks = [r for r in group if r["kind"] == "check" and r["arm"] == arm]
                        if phase != "write":
                            assert [r["request"] for r in checks] == ids
                        med, lo, hi = ratio(x, values["source"])
                        result = dict(run=run, length=length, chunk=chunk, phase=phase, prep=prep,
                                      arm=arm, us=median(x), source_us=median(values["source"]),
                                      relative=med, lo=lo, hi=hi, aa=aa[0], aa_lo=aa[1], aa_hi=aa[2],
                                      requests=len(times))
                        if checks:
                            result.update(passed=sum(r["passed"] for r in checks),
                                          max_abs=max(r["max_abs"] for r in checks),
                                          rel_l2=max(r["rel_l2"] for r in checks),
                                          vs_source=max(r["vs_source"] for r in checks),
                                          strict=sum(r["strict"] for r in checks))
                        if phase == "full":
                            stable = aa[1] >= .99 and aa[2] <= 1.01
                            result.update(same_class=sum(r["top1"] for r in checks),
                                          stable_aa=stable,
                                          regression=bool(stable and lo > 1.01 and result["passed"] == len(ids)))
                        yield result


def tables(root):
    for fn in (attention, decode):
        rows = list(fn(root))
        if rows:
            save(root / ("paged.csv" if fn is attention else "decode.csv"), rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=RESULTS)
    tables(cli.parse_args().out)
