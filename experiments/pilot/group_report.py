"""Recompute workload, coverage and full-network effects for the GroupNorm case."""
import argparse
from pathlib import Path
from statistics import median

from .report import RESULTS, read, save, ratio, stats
from .vision_assets import indices


def operator(folder):
    for run in (0, 1):
        file = folder / f"group{run}.jsonl.gz"
        if not file.exists():
            continue
        data = read(file)
        assert not data[1]["smoke"]
        checks = {}
        for r in data:
            if r["kind"] == "check":
                checks[r["seed"], r["arm"]] = r
            if r["kind"] != "time":
                continue
            values = r["samples"]
            for arm, times in values.items():
                check = checks[r["seed"], arm]
                assert len(check["exact"]) == 3
                # The upstream checker deliberately rejects a tensor compared
                # to itself. The source arm supplies that reference.
                self_check = arm == "source"
                if self_check:
                    assert not check["passed"] and "shares memory" in check["error"]
                    assert all(check["exact"])
                point, lo, hi = ratio(times, values["source"])
                alt, alt_lo, alt_hi = ratio(times, values["target"])
                yield dict(run=run, **{k: r[k] for k in ("batch", "channels", "groups", "length",
                                                           "elements", "prep")}, arm=arm,
                           us=median(times), vs_source=point, lo=lo, hi=hi,
                           vs_target=alt, target_lo=alt_lo, target_hi=alt_hi,
                           **{k: check[k] for k in ("block", "warps", "registers", "spills", "shared",
                                                   "max_abs_error", "cubin")},
                           local_bytes_per_thread=4*check["spills"], self_check=self_check,
                           passed_raw=check["passed"], passed=None if self_check else check["passed"],
                           exact=all(check["exact"]))


def vision(folder):
    for run in (0, 1):
        file = folder / f"vision{run}.jsonl.gz"
        if not file.exists():
            continue
        data = read(file)
        assert not data[1]["smoke"] and data[1]["ids"] == indices(run)
        ids = [b[0] for b in data[1]["ids"]]
        for record in (x for x in data if x["kind"] == "geometry"):
            b, px = record["batch"], record["pixels"]
            sites = record["sites"]
            fields = dict(run=run, batch=b, pixels=px, span=sites[0]["elements"],
                          guard_target=sum(s["dispatch"] == "target" for s in sites))
            group = [r for r in data if r.get("batch") == b and r["pixels"] == px]
            for phase in ("random", "real", "stem", "full"):
                records = [r for r in group if r.get("phase") == phase]
                for prep in (("evict", "repeat") if phase in ("random", "real") else (None,)):
                    times = [r for r in records if r["kind"] == "time" and r["prep"] == prep]
                    assert [r["request"] for r in times] == ids
                    assert all(len(r["order"]) == (9 if phase == "full" else 21) for r in times)
                    values = stats(times)
                    for arm, y in values.items():
                        checks = [r for r in records if r["kind"] == "check" and r["arm"] == arm]
                        assert [r["request"] for r in checks] == ids
                        name = checks[0]["reference"]
                        other = name + "_aa" if name != "stock" else name
                        med, lo, hi = ratio(y, values[name])
                        aa, al, ah = ratio(values[other], values[name])
                        alt, ol, oh = ratio(y, values["stock"])
                        passed = sum(r["passed"] for r in checks)
                        yield dict(**fields, phase=phase, prep=prep, arm=arm, ref=name,
                                   us=median(y), ref_us=median(values[name]), stock_us=median(values["stock"]),
                                   ratio=med, lo=lo, hi=hi, aa=aa, aa_lo=al, aa_hi=ah,
                                   vs_stock=alt, stock_lo=ol, stock_hi=oh,
                                   requests=len(ids), passed=passed, exact=sum(c["pair_exact"] for c in checks),
                                   max_rel_l2=max(r["rel_l2"] for r in checks),
                                   same_class=sum(r["same_class"] for r in checks) if phase == "full" else None,
                                   stable_aa=al >= .99 and ah <= 1.01 if name != "stock" else None,
                                   regression=bool(lo > 1.01 and al >= .99 and ah <= 1.01
                                                   and passed == len(ids)) if phase == "full" else None)


def tables(root):
    for data, target in [(operator, "group_norm"), (vision, "vision")]:
        rows = list(data(root))
        if rows:
            save(root / (target + ".csv"), rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=RESULTS)
    tables(cli.parse_args().out)
