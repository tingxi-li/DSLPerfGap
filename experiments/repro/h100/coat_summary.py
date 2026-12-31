"""Export the 20 primary CoaT comparisons using the two archived reports."""
import csv
from pathlib import Path
from statistics import mean
import sys


EXPERIMENTS = Path(__file__).resolve().parents[2]
H100 = EXPERIMENTS / "results/NVIDIA_H100_PCIe/merge"


def primary(root):
    with (root / "results/tables/coat_models.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream)
                if (r["phase"], r["layout"], r["contrast"]) == ("model", "together", "new")]
    result = {f'{r["model"]}.{r["batch"]}.{r["dtype"]}.-1.together.new': r for r in rows}
    if len(rows) != len(result) or len(result) != 20:
        raise ValueError(f"Expected 20 distinct primary settings in {root}")
    return result


def comparisons():
    cards = {"a100": primary(EXPERIMENTS / "merge"), "h100_pcie": primary(H100)}
    with (H100 / "device/device_coat.csv").open() as stream:
        pairs = [p for p in csv.DictReader(stream) if p["primary"] == "1"]
    if len(pairs) != 20 or any(rows.keys() != {p["index"] for p in pairs} for rows in cards.values()):
        raise ValueError("Inconsistent primary settings across devices")
    for pair in pairs:
        key = pair["index"]
        info = cards["a100"][key]
        out = {field: info[field] for field in ("model", "batch", "dtype")}
        for card, records in cards.items():
            row = records[key]
            if any(row[f] != pair[f"{card}_{f}"] for f in ("valid", "stable", "label", "ratio1", "ratio2")):
                raise ValueError(f"Cross-device record differs for {key} on {card}")
            if mean(float(row[f]) for f in ("ratio1", "ratio2")) != float(row["ratio"]):
                raise ValueError(f"Confirmation estimates differ for {key} on {card}")
            out[card + "_label"] = row["label"]
            for field, name in (("ratio", "change"), ("lo", "lower"), ("hi", "upper")):
                out[f"{card}_{name}_pct"] = f'{100*(float(row[field])-1):.6f}'
            for field in ("old_us", "new_us"):
                out[f"{card}_{field}"] = row[field]
        out["fingerprint"] = pair["fingerprint"]
        yield out


if __name__ == "__main__":
    rows = list(comparisons())
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
