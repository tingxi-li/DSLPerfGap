"""Pair public panels, one-argument changes, interventions and mixture forecasts.

Each row keeps its natural unit. All latency columns used for cross-device
comparisons are ratios or percentages relative to that device's controls.
"""
from collections import Counter
from math import ceil, floor, isfinite
from .primary import BASE, BOARD, PREVIOUS, read, write

SIDES = ("a100_", BOARD)


def keyed(folder, name, fields, *, primary=False):
    rows = read(folder / (name + ".csv"))
    if primary:
        rows = [r for r in rows if r["primary"] == "1"]
    result = {tuple(r[k] for k in fields): r for r in rows}
    assert len(rows) == len(result) > 0, name
    return result


def public_panels(folder):
    """Record each device's own gate while tracking the fixed 17 downstream histories."""
    frozen = []
    for src in (PREVIOUS, folder):
        aug = keyed(src, "augment_panels", ("url",))
        models = keyed(src, "published_models", ("url",))
        edits = keyed(src, "neighbors_panels", ("pr",), primary=True)
        assert len(aug) == len(models) == len(edits) == 17 and aug.keys() == models.keys()
        assert sum(int(t["selected"]) for t in models.values()) == 8
        frozen.append((aug, models, edits))
    assert frozen[0][0].keys() == frozen[1][0].keys()
    for sample, name, n in (("later", "review_panels", 16), ("framework", "fw_published_panels", 11)):
        first = sample == "later"
        size, upstream, local, both, held = (("inputs", "reported_pass", "admitted", "both", "held_harmed")
                                            if first else ("examples", "shown_pass", "guarded", "paired", "hits"))
        left, right = (keyed(source, name, ("url",)) for source in (PREVIOUS, folder))
        assert left.keys() == right.keys() and len(left) == n
        for (url,), a in left.items():
            b = right[url,]
            assert all(a[k] == b[k] for k in ("pr", upstream, size))
            include = a[both] == "1"
            out = dict(sample=sample, pr=a["pr"], url=url, reported_pass=a[upstream],
                       public_inputs=a[size], frozen_panel=int(include))
            for prefix, raw, tables in zip(SIDES, (a, b), frozen, strict=True):
                assert raw[local] in ("0", "1")
                decision = str(int(raw[upstream] == raw[local] == "1")) if raw[upstream] else ""
                assert raw[both] == decision
                out.update({prefix + k: raw[c] for k, c in (("local", local), ("both", both),
                                                             ("speed", "speed0"), ("held_losses", held))})
                if not include:
                    continue
                aug, models, edits = tables
                p = aug.pop((url,))
                m = models.pop((url,))
                e = edits.pop((raw["pr"],))
                assert p["sample"] == m["sample"] == e["sample"] == sample
                assert p["panel"] == m["public"] == e["public"] == a[size]
                assert p["pr"] == m["pr"] == e["pr"] == a["pr"]
                assert p["phase"] == m["phase"] == e["phase"]
                assert p["speed0"] == raw["speed0"] == m["speed"]
                assert p["losses"] == m["loss_inputs"] == raw[held]
                assert int(p["harm"]) == int(m["loss_pr"]) == (int(raw[held]) > 0)
                assert p.get("ada_pass", "1") == m.get("ada_pass", "1") == decision
                if prefix == "a100_":
                    assert m["selected"] == p["harm"]
                    out.update(phase=p["phase"], edited_inputs=e["additional"], model_panel=m["selected"],
                               models=m["models"], configurations=m["settings"])
                else:
                    assert (p["phase"], e["additional"], m["selected"], m["models"], m["settings"]) == (
                        out["phase"], out["edited_inputs"], out["model_panel"], out["models"], out["configurations"])
                for k in ("replay", "repeat", "loss", "joint_loss", "all_reversal", "unit_reversal"):
                    out[prefix + "edits_" + k] = e[k]
                for k in ("eligible", "gain", "loss", "bounded", "unresolved", "unstable", "invalid"):
                    out[prefix + "models_" + k] = m[k]
                out[prefix + "augmented_mean_always_pass"] = p["always"]
            yield out
    assert all(not t for group in frozen for t in group)


def paired(folder, source, identity, values, count):
    fields = identity.split()
    before, after = (keyed(root, source, fields) for root in (PREVIOUS, folder))
    assert before.keys() == after.keys() and len(before) == count, source
    for key, a in before.items():
        row = dict(zip(fields, key, strict=True))
        for prefix, original in zip(SIDES, (a, after[key]), strict=True):
            row.update({prefix + name: original[name] for name in values.split()})
        yield row


def edges(folder):
    """A reversal is oriented gain-to-loss by the original reader. Restore key order first."""
    def canonical(source):
        out = {}
        for r in read(source / "rq2_edges.csv"):
            a, b = sorted(("a", "b"), key=lambda s: int(r[s]))
            key = tuple(r[k] for k in ("method", "frame", "pr", "mode", "coordinate", a, b))
            assert key not in out and r[a] != r[b]
            labels = r["label_" + a], r["label_" + b]
            assert r["status"] in ("flip", "excluded", "open")
            assert (r["status"] == "flip") == (set(labels) == {"gain", "loss"})
            values = (r["start"], r["end"]) if a == "a" else (r["end"], r["start"])
            out[key] = values, dict(status=r["status"], left=labels[0], right=labels[1],
                                     left_ratio=r[a + "_ratio"], right_ratio=r[b + "_ratio"])
        return out
    left, right = canonical(PREVIOUS), canonical(folder)
    assert Counter(k[0] for k in left) == {"ordinary": 103, "joint": 103}
    for key in sorted(left.keys() | right.keys()):
        present = [x[key][0] for x in (left, right) if key in x]
        assert len(set(present)) == 1, key
        row = dict(zip(("method", "frame", "pr", "mode", "coordinate", "i", "j"), key, strict=True))
        row.update(start=present[0][0], end=present[0][1], comparable=int(len(present) == 2))
        for name, data in zip(SIDES, (left, right), strict=True):
            if key in data:
                for field, value in data[key][1].items():
                    row[name + field] = value
            else:
                row[name + "status"] = "absent"
        yield row


def mixtures(folder, dest):
    """Test the original A100 bracket without picking new endpoints on Ada."""
    programs, switches = [], []
    for study, n in (("mix", 3), ("mix_decode", 1)):
        forecasts = keyed(BASE.parent, study + "_forecasts", ("model", "endpoint"))
        assert len(forecasts) == 2 * n
        effects = paired(folder, study + "_effects", "model pr k style contrast",
                         "valid stable sign material prior_pct low high pct", n * 81)
        spread = {(t["model"], int(t["k"])): t for t in effects
                  if t["contrast"] == "new" and t["style"] == "spread"}
        assert len(spread) == 9 * n
        crossings = list(paired(folder, study + "_crossings", "model pr criterion",
                                "p below above at_lower at_upper confirmed clean", 2 * n))
        for model, endpoint in forecasts:
            if endpoint != "0":
                continue
            a, b = (forecasts[model, k] for k in ("0", "1"))
            d, e = float(a["delta"]), float(b["delta"])
            assert a["axis"] == b["axis"] and a["pr"] == b["pr"] and d < 0 < e
            p = -d / (e - d)
            lo, hi = floor(8 * p), ceil(8 * p)
            base = dict(study=study, pr=a["pr"], model=model, axis=a["axis"], first=a["value"],
                        last=b["value"], predicted_fraction=p, below=lo, above=hi)
            for k in range(9):
                expected = 100 * ((8 - k) * d + k * e) / ((8 - k) * float(a["old_us"]) + k * float(b["old_us"]))
                item = dict(**base, k=k, forecast_pct=expected)
                r = spread[model, k]
                assert r["pr"] == a["pr"]
                for s in SIDES:
                    assert float(r[s + "prior_pct"]) == expected
                    ok = r[s + "valid"] == r[s + "stable"] == "1"
                    for field in ("valid", "stable", "sign", "material", "pct", "low", "high"):
                        item[s + field] = "" if not ok and field in ("pct", "low", "high") else r[s + field]
                    assert ok == (r[s + "sign"] not in ("invalid", "unstable"))
                programs.append(item)
            for r in (q for q in crossings if q["model"] == model):
                criterion = r["criterion"]
                row = dict(**base, criterion=criterion)
                for s in SIDES:
                    assert float(r[s + "p"]) == p and (int(r[s + "below"]), int(r[s + "above"])) == (lo, hi)
                    x, y = (spread[model, k][s + criterion] for k in (lo, hi))
                    assert (x, y) == (r[s + "at_lower"], r[s + "at_upper"])
                    assert int(r[s + "confirmed"]) == int(x == "lower" and y == "higher")
                    row.update({s + k: r[s + k] for k in ("at_lower", "at_upper", "confirmed", "clean")})
                switches.append(row)
    assert len(programs) == 36 and len(switches) == 8
    write(dest / "mixture_programs.csv", programs)
    write(dest / "mixture_predictions.csv", switches)


def compare(folder, dest):
    mixtures(folder, dest)
    panels = list(public_panels(folder))
    assert sum(t["frozen_panel"] for t in panels) == 17
    assert sum(int(t.get("edited_inputs", 0)) for t in panels) == 2284
    assert sum(int(t.get("configurations") or 0) for t in panels) == 552
    write(dest / "public_panels.csv", panels)
    deployments = paired(folder, "published_deployments", "pr table model setting", "eligible status ratio", 552)
    for_pr = Counter()
    rows = list(deployments)
    for r in rows:
        for side in SIDES:
            v = r[side + "ratio"]
            if r[side + "eligible"] == "1":
                assert isfinite(float(v)) and float(v) > 0
            else:
                assert not v and r[side + "status"] in ("invalid", "unstable")
            for_pr[side, r["pr"], r[side + "status"]] += 1
    for r in panels:
        if r.get("model_panel") == "1":
            for side in SIDES:
                for label in ("gain", "loss", "bounded", "unresolved", "unstable", "invalid"):
                    assert int(r[side + "models_" + label]) == for_pr[side, r["pr"], label]
    write(dest / "public_models.csv", rows)
    write(dest / "single_axis.csv", edges(folder))
    write(dest / "mapping_changes.csv", paired(folder, "mapping_predictions",
          "pr pair a b axis a_m a_l b_m b_l role method scope",
          "native_a native_b native_I native_I_lo native_I_hi native_I_pred reversal direction_pred "
          "I I_lo I_hi I_pred Q Q_lo Q_hi Q_pred target result idle_alone", 216))

