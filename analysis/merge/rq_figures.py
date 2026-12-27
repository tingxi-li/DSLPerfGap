"""Paper figures from the archived confirmation data and registered contrasts."""
from argparse import ArgumentParser
from collections import defaultdict
from math import log2
from pathlib import Path

from book import FIGURES, ROOT, rows, one
from figures import Canvas, INK, GREY, TEAL, RUST, BLUE, LINE, GBG, RBG

NAMES = {
    "6818": "TRT-LLM", "2752": "FlashInfer", "1112": "Liger", "13321": "vLLM", "16828": "vLLM",
    "20331": "vLLM", "952": "FlagGems", "12859": "FlagGems", "28713": "llama.cpp", "4012": "ORT",
    "4989": "ORT", "11053": "ORT", "46170": "PyTorch", "122970": "PyTorch", "144679": "PyTorch",
    "43354": "PyTorch", "151917": "PyTorch", "4529": "LMDeploy",
}
SYMBOLS = dict(gain=(TEAL, "circle"), loss=(RUST, "diamond"), not_loss=("#8093a0", "square"),
               unresolved=(BLUE, "cross"))
REV = "Held workloads for the 18 changes with confirmed reversals"
MAP = "Changing work assignment at two endpoints per implementation"
H_REV, H_MAP = 626, 478


def plot_points(c, y, positions):
    # Keep a fixed visual weight across rows. Dense clusters can overlap.
    lanes, marks = [0] * 5, []
    for x, label in sorted(positions):
        j = next((k for k, prev in enumerate(lanes) if x - prev > 5.3),
                 min(range(5), key=lanes.__getitem__))
        lanes[j] = x
        marks.append((label, x, y + (0, -1, 1, -2, 2)[j] * 5.15))
    for label, x, yy in sorted(marks, key=lambda t: ("not_loss","gain","unresolved","loss").index(t[0])):
        color, shape = SYMBOLS[label]
        c.point(x, yy, color, 3.35 if label == "loss" else 2.4, shape)


def reversals():
    data = [v for v in rows("rq1_profiles") if int(v["losses"])]
    points = defaultdict(list)
    for t in rows("rq1_points"):
        points[t["url"]].append(t)
    assert len(data) == 18 and {v["pr"] for v in data} == set(NAMES)
    c = Canvas("rq-reversals", REV, H_REV)
    x = lambda ratio: 185 + 365 * (log2(float(ratio)) + 5.2) / 11.6
    c.text(4, 19, "Change", 13, INK, 700)
    c.end(169, 19, "n", 13, GREY, 700)
    c.mid(365, 19, "New / parent time per input   ·   log scale", 14, INK, 700)
    for loc, s in ((608, "GM"), (673, "Max"), (770, "Δ at max (µs)")):
        c.end(loc, 19, s, 13, GREY, 700)
    c.line(4, 29, 772, 29, INK, 1.2)
    top, bot = 33, 538
    c.rect(184, top, x(1/1.10)-184, bot-top, GBG)
    c.rect(x(1.2), top, 551-x(1.2), bot-top, RBG)
    ticks = [1/32, 1/8, .5, 1, 2, 8, 32, 64]
    c.xaxis(x, ticks, top, bot, baseline=1, labels=["1/32", "1/8", "½", "1", "2", "8", "32", "64"], size=13)
    c.line(x(1.2), top, x(1.2), bot, RUST, 1, "2 3")
    c.line(x(1/1.1), top, x(1/1.1), bot, TEAL, .9, "2 3")
    for j, t in enumerate(data):
        y = 47 + j * 28
        k = t["pr"]
        g = points[t["url"]]
        assert len(g) == int(t["held"])
        if j:
            c.line(4, y-14, 772, y-14, INK if j == 8 else "#dce3e8", 1 if j == 8 else .65)
        c.text(4, y+4.5, f"{NAMES[k]} #{k}", 13.1, INK, 700)
        if int(t["screen_mean_pass"]):
            c.mid(139, y+6, "*", 18, RUST, 700)
        c.end(169, y+4.5, len(g), 13, GREY)
        coords = [(x(p["ratio"]), p["label"]) for p in g]
        assert all(184 < p[0] < 551 for p in coords)
        c.line(min(coords)[0], y, max(coords)[0], y, "#95aab1", .9)
        plot_points(c, y, coords)
        c.end(608, y+4.5, f'{float(t["confirmation_mean"]):.2f}', 13, INK)
        c.end(673, y+4.5, f'{float(t["confirmation_worst"]):.2f}', 13, RUST, 700)
        c.end(770, y+4.5, f'+{float(t["worst_delta_us"]):.2f}', 13, INK)
    c.line(4, bot, 772, bot, INK)
    for loc, label, desc in ((11,"gain","Gain"), (91,"loss","Loss"), (167,"not_loss","Loss ruled out"),
                             (309,"unresolved","Unresolved")):
        color, shape = SYMBOLS[label]
        c.point(loc, 576, color, 4, shape)
        c.text(loc + 11, 580, desc, 13, INK, 600)
    c.end(770, 580, "* Passed the screening mean despite a loss", 13, RUST, 600)
    c.text(4, 602, "Dots show confirmation estimates and can overlap. GM is their geometric mean. Δ is the time change at the largest ratio.", 13, GREY)
    c.text(4, 620, "Labels use interval bounds in both confirmations. Dashed lines mark 1/1.10 and 1.20. Each change uses its own baseline.", 13, GREY)
    return FIGURES / (c.finish() + ".svg")


def mapping():
    c = Canvas("rq-mechanisms", MAP, H_MAP)
    x = lambda v: 174 + (log2(float(v)) + 4) * 74
    c.text(4, 18, "Controlled time ratio at A and B", 16, INK, 700)
    for xx, lab, col, shape in [(331, "A", BLUE, "square"), (378, "B", TEAL, "circle")]:
        c.point(xx, 13, col, 4, shape)
        c.text(xx+10, 18, lab, 14, col, 700)
    for xx, k in [(562,"ΔA (µs)"), (660,"ΔB (µs)"), (766,"Q")]:
        c.end(xx, 18, k, 13, INK, 700)
    for panel, (title, caption, group) in enumerate((
        ("L   ·   Assign 4 instead of 32 threads per list",
         "131,072 lists. A has 32 items per list. B has one. All 512 blocks do useful work.",
         [("43354","Repeat"), ("6835","Bounds check")]),
        ("G   ·   Use 32 instead of 2 working blocks per task",
         "Fixed total payload. A has 256 tasks with 32 steps. B has 4 with 2,048 steps.",
         [("11053","Tile"), ("6998","Segment sum")]))):
        top = 35 + panel * 187
        c.rect(2, top, 772, 47, "#eaf1f5")
        c.text(9, top+17, title, 14, INK, 700)
        c.text(9, top+36, caption, 13, GREY)
        c.xaxis(x, [1/16, 1/8, .25, .5, 1], top+51, top+147, baseline=1,
                labels=["1/16","1/8","1/4","1/2","1"], size=13)
        c.line(x(1/1.1), top+51, x(1/1.1), top+147, GREY, .8, "3 3")
        for j, (p, label) in enumerate(group):
            y = top+75+48*j
            v = one("mapping_primary", pr=p, scope="evict", method="joint")
            assert v["result"] == "support" and v["target"] == "verified"
            c.text(5, y-2, label, 14, INK, 700)
            c.text(5, y+14, f"#{p}  ·  " + ("source" if not j else "transfer"), 12, GREY)
            if j:
                c.line(3, y-24, 773, y-24, LINE, .7)
            c.line(x(v["a_ratio"]), y-6, x(v["b_ratio"]), y+6, LINE, 1.1)
            for pos, mark, color, shift in (("a", "square", BLUE, -6), ("b", "circle", TEAL, 6)):
                lo, hi, point = [x(v[pos + "_" + k]) for k in ("lo","hi","ratio")]
                assert 150 < lo <= point <= hi < 506
                c.line(lo, y+shift, hi, y+shift, color, 2.3)
                for end in (lo,hi):
                    c.line(end, y+shift-3, end, y+shift+3, color, 1.3)
                c.point(point, y+shift, color, 3.9, mark)
                delta = float(v[pos + "_delta"])
                c.end(562 if pos == "a" else 660, y+4, f"{delta:+.2f}".replace("-", "−"), 14,
                      RUST if delta > 0 else INK, 600)
            c.end(766, y+4, f'{float(v["Q"]):.3f}', 14, TEAL, 700)
    c.line(3, 403, 773, 403, INK, 1)
    c.text(4, 423, "Lower ratios mean a faster intervention. The dashed line marks 1/1.10. Whiskers show simultaneous bounds.", 13, GREY)
    c.text(4, 444, "Q compares the intervention ratio at B with that at A within each timing block. Δ is the paired time change.", 13, GREY)
    c.text(4, 465, "The controlled variants share one binary per operator. The historical PR comparisons are separate.", 13, GREY)
    return FIGURES / (c.finish() + ".svg")


def write(dest):
    from paper_figure import render
    render(dest / "rq-reversals.pdf", reversals, H_REV, REV, REV, ["#11053", "#144679", "GM", "Unresolved"])
    render(dest / "rq-mechanisms.pdf", mapping, H_MAP, MAP, MAP,
           ["#43354", "#6835", "#11053", "#6998", "transfer"], min_paths=42)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "work")
    write(parser.parse_args().out)
