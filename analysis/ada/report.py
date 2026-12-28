"""Render experiments/ada/REPORT.md on A4 with vector figures from the released tables."""
from argparse import ArgumentParser
from collections import Counter
from html import escape
import json
from math import log2
from pathlib import Path
import re

if __package__:
    from .explore import HERE, RESULTS, ROOT, SIDES, read
else:
    from explore import HERE, RESULTS, ROOT, SIDES, read

LABELS = {"gain": "加速", "other": "未定", "loss": "回退"}
RUST, TEAL, INK, SLATE = "#bc4925", "#08736a", "#112c43", "#475f75"
COLORS = dict(gain=TEAL, other="#71869b", loss=RUST)
SOURCE = RESULTS.parent / "REPORT.md"


def label(x, y, value, size=13, color=INK, weight=500, anchor="start"):
    return (f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{escape(str(value))}</text>')


def rect(x, y, width, height, color="#e8edf1"):
    return f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{color}"/>'


def svg(height, elements):
    return (f'<svg viewBox="0 0 680 {height}" xmlns="http://www.w3.org/2000/svg" '
            f'font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">\n'
            + "\n".join([rect(0, 0, 680, height, "#fff"), *elements]) + '\n</svg>\n')


def overview(counts):
    out = []
    scale = 13.6
    for j, (side, title) in enumerate([(0, "A100 的回退"), (1, "Ada 的回退")]):
        y = 13 + j * 73
        total = sum(n for k, n in counts.items() if k[side] == "loss")
        out.extend([label(9, y + 17, title, 14), label(9, y + 45, f"{total} 条", 18, INK, 750)])
        x = 138
        for state in ("loss", "other", "gain"):
            k = ("loss", state) if side == 0 else (state, "loss")
            if counts[k] == 0:
                continue
            width = counts[k] * scale
            name = "两边均回退" if state == "loss" else ("Ada " if side == 0 else "A100 ") + LABELS[state]
            out.extend([rect(x, y, width - 2, 28, COLORS[state]),
                        label(x + width / 2, y + 20, counts[k], 16, "white", 700, "middle"),
                        label(x + width / 2, y + 47, name, 12, SLATE, 500, "middle")])
            x += width
    return svg(146, out)


def scatter(rows, counts):
    # In this window the four reversals and most of the original pairs can
    # be read together. The matrix always includes the entire population.
    left, top, w = 46, 23, 273
    out = [label(5, 13, "Ada　新版 / 旧版", 12, SLATE), rect(left, top, w, w, "#f5f8fa")]
    for i in range(8):
        offset = i * w / 7
        x, y = left + offset, top + w - offset
        tick = "1/" + str(2 ** (4 - i)) if i < 4 else str(2 ** (i - 4))
        color = "#97a9b6" if i == 4 else "#dfe6ec"
        out.extend([rect(x, top, 1, w, color), rect(left, y, w, 1, color),
                    label(x, top + w + 18, tick, 11, SLATE, 500, "middle"),
                    label(left - 9, y + 4, tick, 11, SLATE, 500, "end")])
    out.extend([f'<path d="M{left} {top+w}l{w} -{w}" stroke="#728493" stroke-dasharray="4 4"/>',
                label(left + w, top + w + 37, "A100　新版 / 旧版", 12, SLATE, 500, "end")])
    shown = 0
    for r in sorted(rows, key=lambda row: (row["a100_raw_label"] == "loss" or
                                          row["rtx6000_ada_raw_label"] == "loss",
                                          row["a100_raw_label"] == "loss" and
                                          row["rtx6000_ada_raw_label"] == "gain")):
        p, q = (log2(float(r[s + "ratio1"])) for s in SIDES)
        if min(p, q) < -4 or max(p, q) > 3:
            continue
        a, b = (r[s + "raw_label"] for s in SIDES)
        x = left + w * (p + 4) / 7
        y = top + w * (3 - q) / 7
        if (a, b) == ("loss", "gain"):
            out.append(f'<path d="M{x:.2f} {y-5:.2f}l5 5-5 5-5-5Z" fill="{TEAL}" stroke="white"/>')
        else:
            loss = "loss" in (a, b)
            color, radius, opacity = (RUST, 2.5, .78) if loss else (SLATE, 1.85, .25)
            out.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}" opacity="{opacity}"/>')
        shown += 1

    # Direct labels and row and column totals for the transition matrix.
    out.extend([label(365, 21, "全部输入的三类判定", 16, INK, 700),
                label(365, 45, "行是 A100 的判定，列是 Ada 的判定", 12, SLATE)])
    for j, (a, name) in enumerate(LABELS.items()):
        y = 81 + 35 * j
        out.extend([label(365, y + 21, name, 13, SLATE),
                    label(446 + j * 59, 71, name, 13, SLATE, 500, "middle")])
        for i, b in enumerate(LABELS):
            x = 418 + i * 59
            reverse = (a, b) == ("loss", "gain")
            color = TEAL if reverse else "#e5edef" if b == a else "#f4f7f9"
            out.extend([rect(x, y, 56, 32, color),
                        label(x + 28, y + 21, counts[a, b], 14, "white" if reverse else INK, 600, "middle")])
        out.append(label(637, y + 21, sum(counts[a, b] for b in LABELS), 13, SLATE, 500, "middle"))
        out.append(label(446 + j * 59, 208, sum(counts[b, a] for b in LABELS), 13, SLATE, 500, "middle"))
    out.extend([label(637, 71, "合计", 13, SLATE, 500, "middle"),
                label(365, 208, "合计", 13, SLATE), label(637, 208, f"{len(rows):,}", 13, INK, 700, "middle"),
                rect(365, 224, 303, 1), label(365, 249, "◆   A100 回退，Ada 加速", 13, TEAL, 700),
                label(365, 272, "●   其余至少一方回退的输入", 13, RUST, 700),
                label(365, 295, "●   两边都没有确认回退", 13, SLATE),
                label(365, 320, f"对数坐标显示 {shown:,} 条，另有 {len(rows)-shown} 条超出图示范围。", 12, SLATE)])
    return svg(341, out)


def alarms(rows):
    """Use the actual input pairs. Each cut screens the same held-out rows."""
    checks = {(r["screen"], r["rule"]): r for r in read(RESULTS / "tables/screening_summary.csv")
              if (r["cohort"], r["unit"], r["panel"], r["validation"]) == ("frozen", "input", "all", "ada")}
    confirmed = {i for i, row in enumerate(rows) if row[SIDES[1] + "raw_label"] == "loss"}
    out = [label(10, 19, "预警线", 13, SLATE), label(83, 19, "首轮设备", 13, SLATE),
           label(174, 19, f"漏掉的回退输入  /  {len(confirmed)}", 13, INK, 650),
           label(402, 19, "报警后未确认回退的输入", 13, INK, 650)]
    for j, cut in enumerate((1.10, 1.15, 1.20, 1.25)):
        y = 31 + j * 50
        out.append(rect(0, y - 3, 680, 49, "#eaf4f0" if cut == 1.20 else "#f7f9fb" if j % 2 else "white"))
        out.append(label(10, y + 26, f">{cut:.2f}", 14, INK, 650))
        for side, (name, prefix, text, color) in enumerate(zip(("a100", "ada"), SIDES,
                                                               ("A100", "Ada"), ("#445e78", TEAL))):
            top = y + side * 21
            warnings = {i for i, row in enumerate(rows) if float(row[prefix + "ratio0"]) > cut}
            r = checks[name, f"item_{cut:.2f}"]
            values = (len(confirmed - warnings), len(warnings - confirmed))
            assert values == (int(r["missed"]), int(r["blocked_other"]))
            out.append(label(83, top + 15, text, 13, color, 600))
            for x, value in zip((174, 402), values):
                out.extend([rect(x, top + 4, value * 4.8, 12, color),
                            label(x + value * 4.8 + 6, top + 15, value, 13, color, 650)])
    return svg(231, out)


def prefixes(rows):
    """The full held-out bshd length sweep for one sequence and one query."""
    selected = {r["index"]: r for r in rows if r["frame"] == "M" and r["pr"] == "3510"}
    lengths = {}
    other = None
    for item in read(RESULTS / "tables/ada_workloads.csv"):
        if (item["frame"], item["pr"], item["dev"]) != ("M", "3510", "0"):
            continue
        params = json.loads(item["parameters"])
        if params["q"] != [1]:
            continue
        length, = params.pop("prefix")
        if other is None:
            other = params
        assert other == params and length not in lengths
        lengths[length] = selected[item["index"]]
    assert sorted(lengths) == [15, 62, 63, 64, 254, 255, 256, 2047, 8191]
    out = [label(0, 21, "前缀长度", 14), label(0, 66, "A100", 16, INK, 700),
           label(0, 127, "Ada", 16, INK, 700)]
    for i, (length, row) in enumerate(sorted(lengths.items())):
        x = 78 + 67 * i
        out.append(label(x + 31, 21, f"{length:,}", 14, INK, 600, "middle"))
        for j, side in enumerate(SIDES):
            y = 32 + j * 61
            ratio = sum(float(row[side + "ratio" + s]) for s in ("1", "2")) / 2
            state = row[side + "raw_label"]
            fill = {"gain": "#dcf1ed", "loss": "#ffe6d9", "other": "#edf1f5"}[state]
            out.extend([rect(x, y, 63, 56, fill),
                        label(x + 31, y + 23, f"{ratio:.3f}", 15, INK, 700, "middle"),
                        label(x + 31, y + 44, LABELS[state], 13, SLATE if state == "other" else COLORS[state],
                              600, "middle")])
    return svg(151, out)


def mixtures():
    """Separate axes for the four eight-request programs. Omit invalid points."""
    data = read(RESULTS / "tables/mixture_programs.csv")
    titles = [("resnet", "ResNet-50 GN · 批量 1 → 16", -25, 5),
              ("tiny", "TinyLlama · 查询长度 2 → 1", -10, 45),
              ("qwen", "Qwen2.5 · top-p  0.8 → 1", -50, 20),
              ("q3", "Qwen3 · 总长度 4,096 → 65", -12, 4)]
    def circle(x, y):
        return f'<circle cx="{x}" cy="{y:.2f}" r="3.9" stroke="{RUST}" stroke-width="2" fill="white"/>'
    def dot(x, y):
        return rect(x - 3.5, round(y - 3.5, 2), 7, 7, TEAL)
    out = [label(2, 15, "耗时变化（%）", 13, INK, 700), circle(176, 10), label(187, 15, "A100"),
           dot(268, 10), label(279, 15, "Ada"), rect(354, 9, 26, 2, SLATE), label(387, 15, "原预测"),
           rect(479, 3, 23, 14, "#ffedbb"), label(510, 15, "预测过零的相邻两点")]
    for j, (model, title, low, high) in enumerate(titles):
        x, y = 45 + 350 * (j % 2), 64 + (j // 2) * 148
        values = sorted((q for q in data if q["model"] == model), key=lambda q: int(q["k"]))
        assert [int(q["k"]) for q in values] == list(range(9))
        def ordinate(val):
            assert low <= val <= high
            return round(y + (high - val) * 84 / (high - low), 2)
        out.extend([label(x - 43, y - 16, title, 14, INK, 690),
                    rect(x + 33 * int(values[0]["below"]) - 9, y - 5, 51, 94, "#ffedbb")])
        for tick in (low, 0, high):
            at = ordinate(tick)
            out.extend([rect(x - 6, at, 277, 1, "#9caeb6" if not tick else "#dee5e9"),
                        label(x - 14, at + 4, tick, 12, SLATE, 500, "end")])
        prior = " ".join(f'{x+33*k},{ordinate(float(q["forecast_pct"]))}' for k, q in enumerate(values))
        out.append(f'<polyline points="{prior}" fill="none" stroke="{SLATE}" stroke-width="1.6"/>')
        for k, q in enumerate(values):
            center = x + 33 * k
            out.append(label(center, y + 105, k, 12, SLATE, 500, "middle"))
            for offset, side, marker in zip((-3, 3), SIDES, (circle, dot), strict=True):
                if q[side + "pct"]:
                    out.append(marker(center + offset, ordinate(float(q[side + "pct"]))))
    return svg(323, out)


def suffix():
    cases = sorted((r for r in read(RESULTS / "tables/unused_suffix.csv")
                    if r["switch"] == "1" and r["phase"] == "write"), key=lambda r: int(r["source"]))
    assert len(cases) == 39
    def y(v):
        return 173 - (v - .5) * 81
    def dot(cx, cy):
        return f'<circle cx="{cx}" cy="{cy}" r="3.8" fill="{TEAL}" />'
    out = [label(2, 17, "耗时比", 13), dot(90, 12), label(100, 17, "A100"),
           rect(152, 8, 8, 8, RUST), label(166, 17, "Ada"),
           label(381, 17, "64 位索引", 14, INK, 700, "end"), label(577, 17, "32 位索引", 14, INK, 700, "middle")]
    for j in range(13):
        group = cases[3 * j:3 * j + 3]
        x = 46 + j * 48
        bits, length = group[0]["bits"], group[0]["length"]
        assert all((r["bits"], r["length"]) == (bits, length) for r in group)
        assert bits == ("64" if j < 9 else "32")
        out.append(rect(x, 26, 47, 150, "#ffedbb" if j == 2 else ("#f2f6f8" if j % 2 == 0 else "#fafbfc")))
        out.append(label(x + 23, 193, length, 13, INK, 700 if j == 2 else 500, "middle"))
    out.extend([label(2, 193, "行长", 13), rect(477, 26, 2, 150, "#96a8b3")])
    for tick in (.5, 1, 1.5, 2):
        out.extend([label(35, y(tick) + 4, f"{tick:.1f}", 12, SLATE, 500, "end"),
                    rect(45, y(tick), 625, 1, "#8399a5" if tick == 1 else "#dce6ec")])
    for i, r in enumerate(cases):
        x = 54 + 16 * i
        vals = [float(r[k + "direct_ratio"]) for k in SIDES]
        assert all(.5 <= t <= 2.3 for t in vals)
        a, b = map(y, vals)
        out.extend([f'<path d="M{x-2} {a}L{x+2} {b}" fill="none" stroke="#9eb1bb" stroke-width="1.2"/>',
                    dot(x - 2, a), rect(x - 1.5, b - 3.5, 7, 7, RUST)])
    return svg(199, out)


def paddle():
    data = read(RESULTS / "tables/paddle_topk.csv")
    cases = {(r["phase"], int(r["n"]), int(r["k"])): r for r in data}
    assert len(cases) == len(data) == 96
    keys = (*range(1, 10), 25, 32, 64)
    out = [label(4, 19, "重放前", 14), label(164, 19, "宽度", 14, INK, 500, "end")]
    for j, k in enumerate(keys):
        out.append(label(198 + 41 * j, 19, f"k={k}", 13, SLATE, 500, "middle"))
    kinds = {("0", "0"): ("", "#eef2f5"), ("1", "0"): ("A100", "#525d93"),
             ("0", "1"): ("Ada", RUST), ("1", "1"): ("两卡", TEAL)}
    for section, (mode, title) in enumerate((("cold", "另写数据"), ("repeat", "立即复用"))):
        top = 30 + section * 123
        out.extend([rect(1, top, 89, 110, "#ecf3f5"), label(45, top + 60, title, 15, INK, 700, "middle")])
        for i, n in enumerate((8192, 32768, 131072, 262144)):
            y = top + 28 * i
            out.append(label(164, y + 18, f"{n:,}", 14, INK, 550, "end"))
            for j, k in enumerate(keys):
                row = cases[mode, n, k]
                assert row["a100_stable"] == row["ada_stable"] == "1"
                names, shade = kinds[row["a100_native_flip"], row["ada_native_flip"]]
                x = 198 + 41 * j
                out.append(rect(x - 19.5, y, 39, 26, shade))
                if names:
                    out.append(label(x, y + 18, names, 13, "#fff", 700, "middle"))
    return svg(267, out)


def progressive():
    """The 53 measured forward-order prefixes. No interpolation of missing trials."""
    rows = [r for r in read(RESULTS / "tables/groupnorm_prefixes.csv")
            if (r["model"], r["size"], r["batch"]) == ("resnet", "224", "16")]
    assert [int(r["prefix"]) for r in rows] == list(range(1, 54))
    a, b = SIDES
    assert all(r[a + "classification"] == "loss" for r in rows)
    assert [int(r["prefix"]) for r in rows if r[b + "classification"] == "gain"] == list(range(40, 54))
    x = lambda k: 49 + (k - 1) * 10.95
    y = lambda p: 150 - p * 5.8
    out = [label(6, 16, "整模耗时变化（%）", 13, INK, 650), label(204, 16, "A100", 13, RUST, 650),
           label(271, 16, "Ada", 13, TEAL, 650), label(354, 16, "实线为逐次实测，虚线为各处局部增量之和", 12, SLATE),
           rect(x(1), y(1), x(53)-x(1), y(-1)-y(1), "#ede9e0")]
    for n in (-10, -5, 0, 5, 10, 15):
        out += [label(38, y(n)+4, str(n), 12, SLATE, 500, "end"),
                rect(x(1), y(n), x(53)-x(1), 1, "#a9b5c2" if n == 0 else "#e5e9ed")]
    for k in (1, 10, 20, 30, 40, 53):
        out += [rect(x(k), 225, 1, 5, SLATE), label(x(k), 245, k, 12, SLATE, 500, "middle")]
    out += [label(328, 262, "按前向顺序已替换的位置数", 12, SLATE, 500, "middle"),
            rect(x(40), y(11), 1, y(-12) - y(11), "#abb7bd"),
            label(x(40), 78, "第 40 处", 12, INK, 650, "middle")]
    for side, color in ((a, RUST), (b, TEAL)):
        for field, style in (("add_pct", 'stroke-width="1.5" stroke-dasharray="4 3" opacity=".84"'),
                             ("pct", 'stroke-width="2.3"')):
            coords = " ".join(f'{x(i):.2f},{y(float(r[side + field])):.2f}' for i, r in enumerate(rows, 1))
            out.append(f'<polyline fill="none" points="{coords}" stroke="{color}" {style}/>')
        for k in (1, 40, 53):
            value = float(rows[k-1][side + "pct"])
            out.append(f'<circle cx="{x(k)}" cy="{y(value)}" r="3.3" fill="{color}"/>')
        out.append(label(630, y(value)+4, f"{value:+.2f}", 13, color, 650))
    return svg(270, out)


def nms_boundary():
    """One additional box at each of the four declared host allocation boundaries."""
    cells = {(r["mode"], int(r["n"])): r for r in read(RESULTS / "tables/nms_boundary.csv")
             if r["pr"] == "8766" and r["geometry"] == "disjoint"}
    assert len(cells) == 28
    out = [label(4, 18, "主机分配", 14, INK, 650), label(142, 18, "框数", 14, INK, 650, "end")]
    starts = (167, 428)
    for x, name in zip(starts, ("A100", "RTX 6000 Ada"), strict=True):
        out.append(label(x, 18, name, 15, INK, 700))
    for j, (mode, title, k) in enumerate((("native", "默认", 16384), ("early", "提前", 16320),
                                        ("middle", "中央", 16384), ("late", "延后", 16448))):
        y = 50 + 47 * j
        out.extend([rect(3, y-23, 673, 1), label(4, y+5, title, 14, INK, 550)])
        for n, cy in ((k-1, y-9), (k, y+9)):
            out.append(label(142, cy+4, f"{n:,}", 13, SLATE, 500, "end"))
            t = cells[mode, n]
            for side, x in zip(SIDES, starts, strict=True):
                v = float(t[side + "ratio"])
                assert 0 < v < 4.8 and t[side + "strict"] in ("gain", "loss")
                color = COLORS[t[side + "strict"]]
                out.extend([rect(x, cy-5, round(39*v, 2), 10, color),
                            label(x+227, cy+5, f"{v:.2f}", 14, color, 650, "end")])
    for x in starts:
        out.append(f'<path d="M{x+39} 28V213" stroke="#253946" stroke-dasharray="3 3" stroke-width="1.4"/>')
    out.extend([rect(3, 215, 673, 1), label(4, 236, "新版 / 旧版耗时比　虚线为 1", 13, SLATE),
                rect(473, 225, 13, 11, RUST), label(492, 236, "变慢", 13),
                rect(551, 225, 13, 11, TEAL), label(570, 236, "加速", 13)])
    return svg(243, out)


def board_edges():
    """The lower of the two confidence bounds determines the strict regression call."""
    rows = {(q["frame"], q["pr"], q["index"]): q for q in read(RESULTS / "tables/replica_inputs.csv")
            if q["frozen"] == "1"}
    out = []
    pairs = [("A", "13321", "0", "vLLM", 1.16, 1.24), ("B", "4579", "8", "FlagGems", 1.19, 1.21),
             ("B", "1571", "5", "FlagGems", 1.15, 1.35), ("K", "122970", "4", "PyTorch", 1.19, 1.23)]
    assert {k for k, q in rows.items() if 0 < int(q["loss"]) < 4} == {r[:3] for r in pairs}
    for i, (frame, pr, index, project, lo, hi) in enumerate(pairs):
        q = rows[frame, pr, index]
        if i % 2 == 0:
            out.extend([f'<g transform="translate(0 {i//2 * 166})">', label(4, 21, "物理卡", 13, SLATE)])
            out.extend(label(4, 69 + 26*g, f"GPU {g}", 14, INK, 600) for g in range(4))
        x, width = 68 + 314*(i % 2), 178
        threshold = x + width * (1.20 - lo) / (hi - lo)
        out.extend([label(x, 21, f"{project} #{pr} · 输入 {index}", 15, INK, 700),
                    label(x, 43, f"{lo:.2f}", 12, SLATE),
                    label(x+width, 43, f"{hi:.2f}", 12, SLATE, 500, "end"),
                    label(threshold, 43, "1.20", 12, INK, 600, "middle"),
                    label(x+284, 43, "较小下界", 12, SLATE, 500, "end"),
                    rect(x, 50, threshold-x, 105, "#f3f6f8"),
                    rect(threshold, 50, x+width-threshold, 105, "#fcf1ec"),
                    f'<path d="M{threshold} 50V155" stroke="#304e67" stroke-dasharray="4 3" stroke-width="1.5"/>'])
        for g in range(4):
            y = 64 + 26*g
            v = min(float(q[f"lo{r}_gpu{g}"]) for r in (1, 2))
            assert lo < v < hi and (v > 1.20) == (q[f"label{g}"] == "loss")
            c = RUST if v > 1.2 else SLATE
            xx = round(x + width*(v-lo)/(hi-lo), 3)
            out.extend([f'<circle cx="{xx}" cy="{y}" r="5.5" fill="{c}" stroke="white" stroke-width="1.5"/>',
                        label(x+284, y+5, f"{v:.9f}", 14, c, 600, "end")])
        if i % 2:
            out.append("</g>")
    out.extend([label(4, 345, "横轴范围不同。每个点取两轮验证中较小的区间下界。", 13, SLATE),
                rect(444, 334, 12, 11, RUST), label(462, 345, "超过 1.20", 13),
                rect(557, 334, 12, 11, SLATE), label(575, 345, "未超过 1.20", 13)])
    return svg(351, out)


def graphics():
    rows = [r for r in read(RESULTS / "tables/primary_inputs.csv") if r["frozen"] == "1"]
    counts = Counter(tuple(r[s + "raw_label"] for s in SIDES) for r in rows)
    assert len(rows) == 1507 and set(sum(counts, ())) == set(LABELS)
    return dict(overview=overview(counts), scatter=scatter(rows, counts), alarms=alarms(rows),
                prefixes=prefixes(rows), mixtures=mixtures(), paddle=paddle(), suffix=suffix(), progressive=progressive(),
                nms_boundary=nms_boundary(), board_edges=board_edges())


def build(figures):
    from markdown_it import MarkdownIt

    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    source = SOURCE.read_text(encoding="utf-8").strip()
    title, *sections = re.split(r"^## ", source, flags=re.MULTILINE)
    out = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
           f'<title>{escape(title.strip("# ").strip())}</title>',
           '<style>', HERE.joinpath("report.css").read_text(encoding="utf-8"), '</style><body>']
    for i, section in enumerate(sections, 1):
        heading, body = section.strip().split("\n", 1)
        body, last = body.strip().rsplit("\n\n", 1)
        assert last.startswith("[") and last.endswith(")"), heading
        # In the PDF keep the section's source labels. The relative links
        # are available in the adjacent repository copy of REPORT.md.
        names = "　/　".join(re.findall(r"\[([^\]]+)\]\(", last))
        html = md.render(body)
        html = re.sub(r'<p><img src="../../analysis/ada/figures/(\w+)\.svg" alt="[^"]*" /></p>',
                      lambda m: figures.pop(m.group(1)), html)
        assert "<img " not in html
        out.extend(['<section><header><span>DSLPerfGap　/　GPU 优化回退研究</span>',
                    '<b>RTX 6000 Ada　·　675 MHz</b></header>', '<main>',
                    f'<h1>{escape(heading)}</h1>', html, '</main>',
                    f'<aside>数据　{escape(names)}</aside>',
                    f'<footer><span>{escape(title.strip("# ").strip())}</span>',
                    f'<b>{i:02d}　/　{len(sections):02d}</b></footer></section>'])
    assert not figures
    return "".join(out) + "</body></html>"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "work/ada-675.pdf")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--figures", action="store_true", help="Regenerate the Markdown figures only")
    mode.add_argument("--check", action="store_true", help="Verify the figures without a browser")
    args = parser.parse_args()
    figures = graphics()
    for name, image in figures.items():
        path = HERE / f"figures/{name}.svg"
        if args.figures:
            path.parent.mkdir(exist_ok=True)
            path.write_text(image, encoding="utf-8")
        assert path.read_text(encoding="utf-8") == image, path
    if args.check or args.figures:
        print("Checked the figures for", SOURCE.name)
        return
    from playwright.sync_api import sync_playwright
    content = build(figures)
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-gpu"])
        page = browser.new_page(offline=True)
        page.emulate_media(media="print")
        page.set_content(content)
        page.evaluate("document.fonts.ready")
        info = page.evaluate("""() => [...document.querySelectorAll("section")].map((s,i) => {
          const text = s.querySelector("main"), area = text.getBoundingClientRect();
          const end = text.lastElementChild.getBoundingClientRect().bottom;
          return [i+1, Math.floor(area.bottom-end), s.clientWidth - s.scrollWidth,
                  [...text.querySelectorAll("td, th")].filter(c=>c.scrollWidth>c.clientWidth+1).length];
        })""")
        print("页码 / 剩余高度 / 横向余量 / 溢出单元格", info)
        assert all(h >= 0 and w >= 0 and not n for _, h, w, n in info), info
        page.pdf(path=str(args.out), print_background=True, prefer_css_page_size=True,
                 tagged=True, outline=True)
        browser.close()


if __name__ == "__main__":
    main()

