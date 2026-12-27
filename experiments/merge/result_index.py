"""A joined primary record. Keep invalid rows visible, preserve missing values."""
from collections import Counter
import json

from .build import HERE, RESULTS
from .charge_report import fresh
from .design import read
from .frontier import LEGACY, PRIMARY, ROOT, TARGETS
from .graph_report import by
from .ledger import CODE
from .match import PLANS, encoded
from .simultaneous import EARLY
from .stats import write_csv


MEASURES = ("old_us", "new_us", "ratio", "lo", "hi", "delta", "delta_lo")


def one_to_one(entries, fields):
    entries = list(entries)
    out = {tuple(t[k] for k in fields): t for t in entries}
    assert len(entries) == len(out), fields
    return out


def record(dest):
    """Re-use the original dev/held assignments, including gate panels in E."""
    early = {}
    for study, stem in PLANS.items():
        frame = CODE[study]
        for v in read(HERE/(stem+".csv")):
            key = frame, v["id"], v["index"]
            params = json.loads(v["params"])
            params.pop("name", None)
            assert key not in early
            early[key] = dict(parameters=encoded(params), plan=stem+".csv")
    native = one_to_one(read(dest/"native_measurements.csv"), ("id", "index", "run"))
    for stem in ("pairs", "native_cells", "replication/pairs"):
        for e in read(dest/(stem+".csv")):
            f = CODE[e["study"]]
            key = f, e["id"], e["index"]
            tag = early.pop(key)
            times = {}
            if int(e["valid"]):
                for run in "012":
                    for field in MEASURES:
                        if f == "E":
                            x = native[*key[1:], run][field]
                            if field+run in e:
                                assert x == e[field+run]
                        else:
                            x = e[field+run]
                        times[field+run] = x
            yield dict(frame=f, identifier=e["id"], index=e["index"], dev=e["dev"],
                       stratum=e["stratum"], name=e["name"], phase="original", **tag, **times)
    assert not early
    late = {}
    for f in TARGETS:
        for row in fresh("runs", f, dest):
            key = f, row["pr"], row["index"], row["run"]
            assert key not in late
            late[key] = row
    for p in read(dest/"review_coordinates_inputs.csv"):
        f, i, j = p["frame"], p["pr"], p["index"]
        assert p["phase"] == PRIMARY[f]
        times = {}
        if int(p["eligible"]):
            for run in "012":
                source = late[f, i, j, run]
                assert int(source["valid"])
                for k in MEASURES:
                    if k+run in p:
                        assert float(p[k+run]) == float(source[k])
                    times[k+run] = source[k]
        plan = TARGETS[f] + ("_inputs.csv" if f == "I" else "_grid.csv")
        yield dict(frame=f, identifier=i, index=j, dev=p["dev"], name="", plan=plan,
                   phase=p["phase"], stratum=p["stratum"], parameters=p["parameters"], **times)


def path(f, i, run):
    directory = EARLY[f] if f in LEGACY else TARGETS[f]
    label = "ort" if f == "J" else i
    return f"{directory}/{label}-{run}.jsonl.gz"


def workload(dest, root):
    inventory = one_to_one(read(dest/"frontier_inventory.csv"), ("frame", "identifier"))
    key = ("frame", "identifier", "index")
    alerts = one_to_one(read(dest/"confirmation_inputs.csv"), key)
    stricter = one_to_one(read(dest/"simultaneous_inputs.csv"), key)
    plans = one_to_one(record(dest), key)
    assert len(plans) == 2367 and sum(int(z["dev"]) for z in plans.values()) == 197
    for (f, i), t in inventory.items():
        group = sorted((k for k in plans if k[:2] == (f, i)), key=lambda k: int(k[-1]))
        assert group
        for u in group:
            q = plans.pop(u)
            original = {a:t[a] for a in ("frame", "identifier", "url", "pr", "op", "selected",
                                         "eligible", "admitted", "state", "repeated")}
            row = dict(**original, **{a:q[a] for a in ("index", "dev", "phase", "stratum", "parameters", "name", "plan")})
            held = not int(q["dev"]) and int(t["admitted"])
            row.update(in_denominator=int(held and int(t["selected"])))
            if held:
                e, s = alerts.pop(u), stricter.pop(u)
                assert t["url"] == e["url"] == s["url"]
                assert t["selected"] == e["selected"] == s["selected"]
                for field in MEASURES:
                    for run in "012":
                        a = field+run
                        if e.get(a):
                            assert float(q[a]) == float(e[a])
                        assert float(q[a]) == float(s[a])
                assert e["harmed"] == s["primary"]
                row.update(alarm=e["alarm"], confirmed=e["harmed"], plus2=e["harm2"], joint=s["joint"],
                           joint2=s["joint2"], first_rank=e["relative_ratio_rank"])
            if int(t["eligible"]):
                row.update({a+run:q[a+run] for run in "012" for a in MEASURES})
            for run in "012":
                rel = path(f, i, run)
                if not (root/rel).is_file():
                    assert not int(t["eligible"]), rel
                    rel = ""
                row["log"+run] = rel
            yield row
    assert not plans and not alerts and not stricter


def changes(items, dest):
    groups = by([v for v in items if int(v["selected"])], ("url",))
    evidence = one_to_one(read(HERE/"claims.csv") + read(HERE/"review_claims.csv"), ("url",))
    panels = one_to_one(read(dest/"review_panels.csv"), ("url",))
    sources = one_to_one(read(dest/"transport_prs.csv"), ("id",))
    assert len(groups) == len(evidence) == 174 and len(panels) == 16 and len(sources) == 6
    for card in read(dest/"confirmation_cards.csv"):
        key = (card["url"],)
        values = groups.pop(key)
        claim = evidence.pop(key)
        labels = {k:card[k] for k in ("frame", "identifier", "pr", "url", "repository", "op", "mode",
                                      "series", "review_basis", "eligible", "admitted", "state", "repeated")}
        assert all(all(t[k] == labels[k] for k in ("frame", "identifier", "pr", "url", "eligible",
                                                "admitted", "state", "repeated")) for t in values)
        labels.update(speed0=card["speed0"] if int(card["eligible"]) else "",
                      held=card["n"], confirmed=card["harm"], alarms=card["alarms"],
                      losses=card["losses"], plus2=card["plus2"])
        dev = [v for v in values if int(v["dev"])]
        test = [v for v in values if v["in_denominator"]]
        assert dev and len(test) == int(card["n"] or 0)
        if test:
            for source, dest_field in (("alarm", "alarms"), ("confirmed", "losses")):
                assert sum(int(v[source]) for v in test) == int(card[dest_field])
            for k in ("joint", "joint2"):
                labels[k] = max(int(t[k]) for t in test)
            alarm = [t for t in test if t["first_rank"] == "1"]
            assert len(alarm) == int(int(card["alarms"]) > 0)
            if alarm:
                trigger, = alarm
                assert trigger["index"] == card["alert_index"]
                assert trigger["confirmed"] == card["alert_harmed"]
                labels.update(alert_index=trigger["index"], alert_parameters=trigger["parameters"],
                              alert_confirmed=trigger["confirmed"], alert_joint=trigger["joint"])
                for run in "012":
                    for k in ("ratio", "delta"):
                        labels["alert_"+k+run] = trigger[k+run]
        labels.update(dev_indices=encoded([int(v["index"]) for v in dev]),
                      dev_parameters=encoded([json.loads(v["parameters"]) for v in dev]),
                      source_level=claim["level"], source_basis=claim["basis"], source_lines=claim["lines"],
                      source_note=claim["note"], account=card["account"], api_merged=card["api_merged"],
                      revision=card["landed"])
        if key in panels:
            panel = panels.pop(key)
            labels.update({"public_"+k:panel[k] for k in ("inputs", "reported_pass", "admitted",
                                                        "alternatives", "confirmed")})
        if labels["frame"] == "A" and card["harm"] == "1":
            check = sources.pop((card["identifier"],))
            assert check["pr"] == labels["pr"] and check["signals"] == card["losses"]
            labels.update(git_old=check["old"], git_new=check["new"], git_passed=check["git_admit"],
                          git_restored=check["selected_git_loss"], git_joint=check["joint_path"])
        yield labels
    assert not groups and not evidence and not sources and not panels


def verify(prs, cells, dest):
    assert len(set(t["url"] for t in prs)) == len(prs) == 174
    primary = [t for t in cells if t["in_denominator"]]
    for src, col in (("frontier_counts", "primary"), ("simultaneous_counts", "joint"),
                     ("simultaneous_counts", "joint2")):
        check, = [t for t in read(dest/(src+".csv"))
                  if t["subset"] == "inventory" and t.get("rule", col) == col]
        label = "confirmed" if col == "primary" else col
        hits = [q for q in primary if int(q[label])]
        assert len(primary) == int(check["queries" if col == "primary" else "n"])
        assert len(hits) == int(check["inputs" if col == "primary" else "cells"])
        assert {q["url"] for q in hits} == {p["url"] for p in prs if int(p.get(label) or 0)}
        assert len({q["url"] for q in hits}) == int(check["harm"])
    assert sum(t["dev"] == "0" for t in cells) == 2170
    assert Counter(p["state"] for p in prs) == dict(confirmed=18, no_confirmation=107,
                                                  below_gate=39, ineligible=10)


def main(root=RESULTS, dest=ROOT):
    cells = list(workload(dest, root))
    prs = list(changes(cells, dest))
    verify(prs, cells, dest)
    for name, rows in (("change_index", prs), ("workload_index", cells)):
        write_csv(dest/(name+".csv"), rows)
        print(name, len(rows))


if __name__ == "__main__":
    main()
