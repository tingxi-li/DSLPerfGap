"""Join independently computed Ada observations to immutable A100 keys."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.merge import check_device_keys as keys
from .primary import BASE, BOARD, HERE, PREVIOUS, read, write

# These finished studies have A100 measurements and complete serializers.
# Keep the regenerated templates distinct from the nine files actually frozen.
DERIVED = ("coat", "bags", "segments")
PANEL_NAMES = tuple(s for s in keys.SNAPSHOT if s not in ("kernels", "review")) + DERIVED
LABELS = dict(models="both", later_models="full", sequences="material",
              framework="label", neighbors="label", light="label", greedy="label",
              kernels="raw_label", review="raw_label", **dict.fromkeys(DERIVED, "label"))
# Keep the measurement units separate. A table row may be a contrast or a path.
EXPECTED_PRIMARY = dict(framework=900, neighbors=2455, light=408, greedy=30,
                        coat=20, bags=438, segments=459)


def locations(name, dest):
    file = f"device_{name}.csv"
    if name in DERIVED:
        return dest / "additional/a100" / file, dest / "additional" / file
    return PREVIOUS / file, dest / file


def projected(name, folder):
    """Use the original serializers for plans, checksums, labels and phase choices."""
    from experiments.merge import device_model, device_panels, device_review, devices
    if name == "kernels":
        return [*devices.grid(folder), *devices.grid(folder, True)]
    if name == "review":
        return device_review.grid(folder, read(folder / "frontier_inventory.csv"))
    if name == "models":
        return devices.models(folder)
    if name == "later_models":
        return device_model.later(folder)
    if name == "sequences":
        return device_model.sequences(folder)
    early, late = device_panels.source()
    if name in DERIVED:
        from experiments.merge import device_extra
        return getattr(device_extra, name)(folder, {**early, **late})
    func, meta = {
        "framework": (device_panels.fw, early),
        "neighbors": (device_panels.nearby, early),
        "light": (device_panels.light, late),
        "greedy": (device_panels.greedy, late),
    }[name]
    return func(folder, meta)


def join(name, folder, dest, *, self_test=False):
    if folder.resolve().is_relative_to(BASE.resolve()) != self_test:
        raise ValueError("A100 projections may be used only to test the serializers")
    if dest.resolve().is_relative_to(BASE.resolve()):
        raise ValueError("Use a separate output folder")
    source, path = locations(name, dest)
    if name in DERIVED:
        write(source, projected(name, PREVIOUS))
    file = path.name
    header, reference = keys.template(source, keys.LEDGER[name])
    writable = keys.fields_for(header, "a100")
    metadata = [k for k in header if not k.startswith(("a100_", "gh200_", BOARD))]
    observations = {}
    for q in projected(name, folder):
        key = q["fingerprint"]
        assert key not in observations and key in reference, (name, key)
        ref = reference[key]
        for k in metadata:
            assert str(q.get(k, "")) == ref[k], (name, k, q.get(k), ref[k])
        assert not set(q) - set(header)
        assert all(not v for k, v in q.items() if k.startswith((BOARD, "gh200_")))
        result = ref.copy()
        for field in writable:
            v = q["a100_" + field]
            result[BOARD + field] = "" if v is None else str(v)
            if self_test:
                assert ref["a100_" + field] == result[BOARD + field], (key, field)
        observations[key] = result
    assert observations.keys() == reference.keys(), file
    write(path, (observations[key] for key in reference))
    counts = keys.aligned(header, reference, path, BOARD[:-1])
    assert not counts["missing"]
    print(file, "serializer self-test" if self_test else "Ada", dict(counts))
    return counts


def label(name, row, prefix):
    if name == "later_models" and row[prefix + "status"] != "eligible":
        return row[prefix + "status"]
    return row[prefix + LABELS[name]]


def summarize(folder, dest):
    summaries, transitions = [], []
    for name in keys.SNAPSHOT + DERIVED:
        source, path = locations(name, folder)
        ref = keys.template(source, keys.LEDGER[name])
        counts = keys.aligned(*ref, path, BOARD[:-1])
        assert counts["missing"] == 0
        all_rows = read(path)
        scopes = {"all": all_rows}
        if name in EXPECTED_PRIMARY:
            scopes["primary"] = [r for r in all_rows if r["primary"] == "1"]
            assert len(scopes["primary"]) == EXPECTED_PRIMARY[name]
        for scope, rows in scopes.items():
            both = [r for r in rows if r["a100_valid"] == r[BOARD + "valid"] == "1"]
            out = dict(table=name, scope=scope, template="derived" if name in DERIVED else "frozen", rows=len(rows),
                       a100_valid=sum(q["a100_valid"] == "1" for q in rows),
                       ada_valid=sum(q[BOARD + "valid"] == "1" for q in rows),
                       both_valid=len(both), field=LABELS[name])
            summaries.append(out)
            pairs = Counter((label(name, r, "a100_"), label(name, r, BOARD)) for r in rows)
            assert all(a and b for a, b in pairs)
            for (a, b), n in sorted(pairs.items()):
                transitions.append(dict(table=name, scope=scope, a100=a, rtx6000_ada=b, count=n))
    for template_kind, size in (("frozen", 11430), ("derived", 12853)):
        assert sum(t["rows"] for t in summaries if t["scope"] == "all" and t["template"] == template_kind) == size
    write(dest / "board_coverage.csv", summaries)
    write(dest / "board_transitions.csv", transitions)


def confirm_primary(folder, dest):
    """Require agreement with the independent reanalysis of raw paired blocks."""
    with TemporaryDirectory() as temp:
        for name in ("kernels", "review"):
            join(name, folder, Path(temp))
            f = f"device_{name}.csv"
            assert read(Path(temp) / f) == read(dest / f), f


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--reports", type=Path, default=HERE / "results/reports")
    cli.add_argument("--out", type=Path, default=HERE / "results/tables")
    cli.add_argument("--only", choices=PANEL_NAMES, nargs="+")
    cli.add_argument("--self-test", action="store_true", help="Round-trip the A100 reference in temporary files")
    args = cli.parse_args()
    if not __debug__ or args.out.resolve().is_relative_to(BASE.resolve()):
        cli.error("Enable assertions and leave the A100 archive unmodified")
    if args.self_test:
        with TemporaryDirectory() as temp:
            for name in args.only or keys.SNAPSHOT + DERIVED:
                join(name, PREVIOUS, Path(temp), self_test=True)
    else:
        for name in args.only or PANEL_NAMES:
            join(name, args.reports, args.out)
        if not args.only:
            confirm_primary(args.reports, args.out)
            summarize(args.out, args.out)
