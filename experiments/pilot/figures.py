"""Regenerate publication-oriented diagnostic plots from the pilot CSVs."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from .report import RESULTS

TEAL = "#00776f"
INK = "#193044"
GOLD = "#b65b13"
SLATE = "#536b81"
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#bacad4",
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10, "axes.titleweight": "bold",
                     "legend.frameon": False, "savefig.dpi": 170, "axes.axisbelow": True})


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def finish(fig, path):
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def selection(folder):
    choices = load(folder / "choices.csv")
    arms = load(folder / "model_arms.csv")
    keys = sorted(set((r["model"], int(r["tokens"])) for r in choices))
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.8), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1, 1.65]})
    cols = [("selection_gain", "Isolated operator"), ("module_ratio", "Surrounding module"),
            ("relative", "Held-out full prefill")]
    ticks, labels = [], []
    for i, site in enumerate(("swiglu", "gather")):
        for k, (model, tokens) in enumerate(keys):
            y = i * (len(keys)+1) + k
            ticks.append(y)
            labels.append(f"{'SwiGLU' if i == 0 else 'Gather'}   "
                          f"{'Qwen' if model == 'qwen' else 'Tiny'}  {tokens:>4}")
            for j, (metric, _) in enumerate(cols):
                ax = axes[j]
                for s in (0, 1):
                    select = dict(model=model, tokens=str(tokens), run=str(s), site=site)
                    def match(row, select=select):
                        return all(row[a] == b for a, b in select.items())
                    pick = next(r for r in choices if match(r) and r["phase"] == "random")
                    item = next(r for r in arms if match(r) and r["arm"] == pick["pick"])
                    val = (1/float(pick[metric]) if j == 0 else float(pick[metric])) - 1
                    z = y + (-.14 if s == 0 else .14)
                    color = TEAL if s == 0 else GOLD
                    if j > 0:
                        lo, hi = ("lo", "hi") if j == 2 else ("module_lo", "module_hi")
                        ax.plot([float(item[lo])-1, float(item[hi])-1], [z,z], color=color, lw=1.3)
                    ax.scatter(val, z, s=20, color=color, marker="o" if s == 0 else "D",
                               label=f"Run {s+1}" if y == 0 else None, zorder=4)
                    if j == 2:
                        ax.scatter(float(item["aa"])-1, z, s=15, color=SLATE,
                                   marker="x", label="A/A" if s == 0 and y == 0 else None)
    for j, (_, title) in enumerate(cols):
        ax = axes[j]
        ax.axhline(len(keys), color="#cfd9df")
        ax.set_title(title, fontsize=11, pad=13)
        ax.axvline(0, color=INK, lw=.75)
        ax.grid(axis="y", color="#edf1f4")
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1 if j == 2 else 0))
        ax.set_xlabel("Latency change vs incumbent")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ticks, labels)
    axes[0].invert_yaxis()
    axes[2].axvline(.01, color=GOLD, lw=1, ls="--")
    axes[2].legend(loc="upper center", bbox_to_anchor=(.5,-.11), ncol=3)
    fig.suptitle("Following the random-input winner from the operator to the whole model",
                 x=.02, ha="left", y=1.02, fontsize=14, fontweight="bold")
    fig.subplots_adjust(wspace=.17)
    finish(fig, folder / "selection.png")


def stores(folder):
    rows = load(folder / "controls.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7), sharey=True, layout="constrained")
    for ax, op in zip(axes, ("log_softmax", "softmax"), strict=True):
        for n, color, marker in [(8192, TEAL, "o"), (32768, GOLD, "s")]:
            for s in ("0", "1"):
                def get(arm, op=op, n=n, s=s):
                    return float(next(r["us"] for r in rows if r["op"] == op and
                                      r["task"] == "stores" and r["n"] == str(n)
                                      and r["run"] == s and r["arm"] == arm))
                y = [get("lanes"+str(t)) for t in (1, 32, 256)]
                ax.plot(range(3), np.array(y)/1e3, marker=marker, color=color, lw=1.6,
                        label=f"{n:,} columns" if s == "0" else None, alpha=.9)
                ax.axhline(get("library")/1e3, color=color, lw=.8, linestyle=":")
                if s == "0":
                    ax.annotate(f"{y[0]/y[2]:.1f}×", (2,y[2]/1e3),
                                xytext=(10, 4), textcoords="offset points",
                                color=color, fontsize=10, fontweight="bold")
        ax.set_title(op)
        ax.grid(axis="y", alpha=.25)
        ax.set_yscale("log")
        ax.set_xticks(range(3), ["1 (original)", "32", "256"])
        ax.set_xlim(-.12, 2.48)
        ax.set_xlabel("Threads sharing the final loop")
        ax.legend()
    axes[0].set_ylabel("CUDA Graph latency (ms, log scale)")
    fig.suptitle("Repartitioning the output loop in generated CUDA  /  4,096 rows, FP16",
                 fontweight="bold", fontsize=13)
    finish(fig, folder / "stores.png")


def precision(folder):
    rows = load(folder / "rounding.csv")
    cases = [("qwen", "128"), ("qwen", "2048"), ("qwen", "8192"),
             ("tiny", "128"), ("tiny", "2048")]
    fig, ax = plt.subplots(figsize=(9.2, 4.45), layout="constrained")
    ax.axvline(0, lw=1, color=INK)
    ax.axvline(-1, ls="--", lw=.85, color=SLATE)
    ax.annotate("1% saving", (-1, 4.42), xytext=(-6, 1), textcoords="offset points",
                ha="right", color=SLATE, fontsize=9)
    labels = []
    for i, (model, n) in enumerate(reversed(cases)):
        labels.append(("Qwen" if model == "qwen" else "TinyLlama") + f"   {int(n):,}")
        group = [r for r in rows if r["phase"] == "full" and r["model"] == model and r["tokens"] == n]
        for name, color, label, base in (("all", TEAL, "All layers", .2),
                                         ("precise", GOLD, "Middle layer", 0),
                                         ("aa", SLATE, "Unchanged (A/A)", -.2)):
            for r in group:
                if r["arm"] != name:
                    continue
                trial = int(r["run"])
                mid, low, high = [(float(r[k])-1)*100 for k in ("relative", "lo", "hi")]
                y = i + base + (trial-.5)*.088
                ax.plot([low, high], [y, y], color=color, lw=1.5)
                ax.scatter(mid, y, edgecolors=color, facecolors=color if not trial else "white",
                           s=26, zorder=4, label=label if i == 0 and not trial else None)
    ax.set_ylim(-.42, 4.58)
    ax.set_yticks(range(len(cases)), labels)
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=1))
    ax.set_xlabel("Full prefill latency change vs. stock  ·  lower is faster")
    ax.grid(axis="x", color="#ecf0f1")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.19), ncol=3)
    ax.set_title("FP16 SiLU × up with native rounding, one call vs. model-wide substitution", pad=12)
    finish(fig, folder / "precision.png")


def scoring(folder):
    rows = load(folder / "scoring.csv")
    arms = [("inc", "Selective eager", SLATE), ("native", "Full log_softmax", SLATE),
            ("compiled", "Selective compiled", SLATE), ("old_auto", "0.1.6.post1", INK),
            ("new_auto", "0.1.11", GOLD), ("new_layout", "0.1.11 + layout", TEAL)]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.8), sharey=True, layout="constrained")
    for ax, n in zip(axes, ("128", "2048"), strict=True):
        for i, (arm, _, color) in enumerate(arms):
            for j, phase in enumerate(("real", "full")):
                data = [float(r["us"])/1000 for r in rows if r["tokens"] == n
                        and r["phase"] == phase and r["arm"] == arm]
                assert len(data) == 2
                y = len(arms)-i-1 + (.16 if not j else -.16)
                ax.scatter(data, [y]*2, c=color, s=32, marker="o" if j else "|", zorder=4)
                mid = np.mean(data)
                ax.annotate(f"{mid:.3f}" if mid < 1 else f"{mid:.2f}", (mid, y),
                            xytext=(6, -3), textcoords="offset points", color=color, fontsize=9)
        ax.set_yticks(range(len(arms)), [r[1] for r in reversed(arms)])
        ax.set_title(f"{int(n):,} tokens")
        ax.set_xscale("log")
        ax.set_xlim((.025, 75) if n == "128" else (.2, 850))
        ax.set_xlabel("Latency (ms, log scale)")
        ax.grid(axis="x", color="#e2e9ee")
        ax.set_ylim(-.48, len(arms)-.52)
    for marker, label in [("|", "Scoring on captured logits"), ("o", "Model + scoring")]:
        axes[0].scatter([], [], marker=marker, s=35, color=INK, label=label)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    fig.suptitle("SmolLM2-135M  /  one compiler-sensitive operation in next-token scoring",
                 fontweight="bold", fontsize=13)
    finish(fig, folder / "scoring.png")


def external(folder):
    decisions = [r for r in load(folder / "decisions.csv")
                 if r["mode"] == "preferred" and float(r["gate"]) == 1.1
                 and float(r["harm"]) == 1.2 and r["admit"] in ("True", "1")]
    timings = load(folder / "external_timings.csv")
    rows = []
    for pr in decisions:
        arms = [r for r in timings if r["entry"] == pr["entry"] and
                r["workload"] != pr["development"] and r["baseline"] == pr["baseline"]]
        worst = pr["worst_workload"] or max({r["workload"] for r in arms},
                    key=lambda name: (min(float(r["relative"]) for r in arms
                                          if r["workload"] == name and r["run"] != "0"), name))
        points = sorted([r for r in arms if r["workload"] == worst and r["run"] != "0"],
                        key=lambda r: r["run"])
        rows.append((pr, points))
    if not rows:
        return
    rows.sort(key=lambda t: min(float(r["relative"]) for r in t[1]))
    fig, ax = plt.subplots(figsize=(9, max(4.2, len(rows)*.33 + 1.6)), layout="constrained")
    ax.axvline(1, lw=.9, color=INK)
    ax.axvline(1.2, lw=1.1, ls="--", color=GOLD)
    labels = []
    for i, (pr, points) in enumerate(rows):
        name, num, _ = pr["entry"].split("/")
        project = {"vllm-project_vllm": "vLLM", "sgl-project_sglang": "SGLang",
                   "pytorch_ao": "torchao", "flashinfer-ai_flashinfer": "FlashInfer"}.get(name, name.split("_")[-1])
        labels.append(f"{project} #{num}")
        ax.scatter(1/float(pr["speedup"]), i, marker="|", s=94, color="#748392",
                   label="Development" if i == 0 else None)
        for j, r in enumerate(points):
            y = i + (j-.5)*.26
            color = GOLD if pr["harmful"] in ("True", "1") else TEAL
            ax.plot([float(r["lo"]),float(r["hi"])], [y,y], color=color, lw=1.4)
            ax.scatter(float(r["relative"]), y, color=color, marker="o" if j == 0 else "D",
                       s=20, label=f"Repeat {j+1}" if i == 0 else None)
    ax.set_yticks(range(len(rows)), labels)
    ax.grid(axis="y", color="#edf1f4")
    ax.set_xscale("log")
    lo, hi = ax.get_xlim()
    steps = [v for v in (.001,.005,.01,.02,.05,.1,.2,.5,1,2,5,10,20,50) if lo <= v <= hi]
    ax.set_xticks(steps, [f"{s:g}×" for s in steps])
    ax.annotate("1.20×", (1.2, .98), xycoords=("data", "axes fraction"), xytext=(5, 0),
                textcoords="offset points", va="center", color=GOLD, fontsize=9)
    ax.set_xlabel("Target latency / baseline latency (log scale)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.09), ncol=3)
    ax.set_title("Development and worst workloads for admitted PRs on A100", pad=14)
    finish(fig, folder / "external.png")


def network_panel(ax, rows, settings, arms, key, interval=("lo", "hi"), threshold=True):
    ax.axvline(0, lw=.85, color=INK)
    if threshold:
        ax.axvline(1, lw=.8, ls="--", color=SLATE)
    for i, (matches, _) in enumerate(settings):
        for arm, marker, color, title, offset in arms:
            group = [r for r in rows if r["arm"] == arm and r.get("phase", "full") == "full"
                     and all(r[k] == str(v) for k, v in matches.items())]
            assert len(group) == 2
            for row in group:
                y = i - offset + (int(row["run"])-.5)*.092
                point, lo, hi = [(float(row[k])-1)*100 for k in (key, *interval)]
                ax.plot([lo, hi], [y, y], color=color, lw=1.45)
                ax.scatter(point, y, marker=marker, edgecolors=color, s=30, lw=1.4,
                           facecolors=color if row["run"] == "0" else "white",
                           label=title if i == 0 and row["run"] == "0" else None, zorder=3)
    ax.set_yticks(np.arange(len(settings)), [r[1] for r in settings])
    ax.set_ylim(len(settings)-.49, -.51)
    ax.grid(axis="y", color="#e6ecf1")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.21), ncol=len(arms),
              fontsize=9, columnspacing=.85, handletextpad=.3)
    ax.set_xlabel("Full forward latency change vs old deployment")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))


def group_norm(folder):
    rows = [r for r in load(folder / "group_norm.csv") if
            r["prep"] == "evict" and r["batch"] == "16" and r["arm"] == "target"]
    lengths = sorted(set(int(r["length"]) for r in rows))
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.65), layout="constrained",
                              gridspec_kw={"width_ratios": [1.22, 1]})
    x = np.arange(len(lengths))
    for trial in ("0", "1"):
        data = [next(r for r in rows if r["run"] == trial and int(r["length"]) == n) for n in lengths]
        y = [float(r["vs_source"]) for r in data]
        a.vlines(x+(int(trial)-.5)*.18, 1, y, color=SLATE, lw=1, alpha=.7)
        color = [GOLD if r > 1 else TEAL for r in y]
        a.scatter(x+(int(trial)-.5)*.18, y, edgecolors=color, s=32, lw=1.3, zorder=3,
                  facecolors=color if trial == "0" else "white")
    a.axhline(1, color=INK, lw=.9)
    a.grid(axis="y", color="#e5ebf0")
    for n in (2049, 4097, 8193):
        a.axvspan(lengths.index(n)-.48, lengths.index(n)+.48, color=GOLD, alpha=.074)
    a.set_xticks(x, [f"{n:,}" for n in lengths], rotation=46, ha="right", fontsize=9)
    a.set_yticks([0, 1, 2, 3, 4, 5, 6, 7], [f"{n}×" for n in range(8)])
    a.set_xlim(-.5, len(x)-.5)
    a.set_ylim(0, 7.34)
    a.set_ylabel("New / old operator time")
    a.set_xlabel("Length per channel  ·  selected values")
    a.set_title("GroupNorm  ·  B = 16, C = 48, G = 12", fontsize=11, loc="left", pad=10)
    settings = [(dict(pixels=px, batch=n), f"{px}px    B = {n:>2}") for px in (224, 288) for n in (1, 16)]
    network_panel(b, load(folder / "vision.csv"), settings,
                  [("one_new", "o", GOLD, "First site", .22),
                   ("all_new", "D", TEAL, "All 53", 0),
                   ("guard", "s", SLATE, "Guard", -.22)], "ratio")
    b.set_title("Pretrained ResNet-50 GN  ·  FP32", fontsize=11, loc="left", pad=10)
    b.set_xlim(-22, 8)
    b.set_xticks([-20, -15, -10, -5, 0, 5])
    fig.suptitle("GroupNorm changes direction with shape and with the sites replaced",
                 fontweight="bold", fontsize=14)
    finish(fig, folder / "group_norm.png")


def shapes(folder):
    rows = load(folder / "shapes.csv")
    settings = [(dict(pixels=p, batch=b), f"{p} px    B = {b:>2}")
                for p in (224, 256, 288) for b in (1, 4, 16)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.2, 5.15), layout="constrained")
    network_panel(a, rows, settings, [("one_new", "o", SLATE, "First only", .14),
                                     ("all_new", "D", GOLD, "All 53", -.14)], "relative")
    network_panel(b, rows, settings, [("all_new", "D", GOLD, "New", .24),
                                     ("lookup", "s", SLATE, "Lookup", 0),
                                     ("all_static", "o", TEAL, "Specialized", -.24)],
                  "vs_stock", ("stock_lo", "stock_hi"), threshold=False)
    a.set_title("Same patch at one or all sites", fontsize=11, pad=9, loc="left")
    b.set_title("Original patch, lookup and specialization", fontsize=11, pad=9, loc="left")
    a.set_xlabel("Full forward change vs matched old deployment")
    b.set_xlabel("Full forward change vs native PyTorch")
    for ax in (a, b):
        for level in (2.5, 5.5):
            ax.axhline(level, color="#b7c8d3", lw=.8)
    fig.suptitle("ResNet-50 GN on independent images   ·   two processes per setting",
                 fontweight="bold", fontsize=14)
    finish(fig, folder / "shapes.png")


def attention(folder):
    rows = [r for r in load(folder / "paged.csv") if r["prep"] == "evict"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.65), layout="constrained")
    a.axvline(1, color=INK, lw=.9)
    a.set_xscale("log")
    for i, q in enumerate(("1/1/1", "1/1/2", "1/1/129", "1/5/129")):
        for h, symbol, offset in ((8, "o", -.06), (16, "D", .06)):
            for t, color, delta in (("1328/18/463", TEAL, -.16), ("523/37/2011", GOLD, .16)):
                group = [r for r in rows if r["heads"] == str(h) and r["queries"] == q and r["totals"] == t]
                for r in group:
                    y = i+offset+delta+(int(r["run"])-.5)*.06
                    if i == 0 and h == 8 and r["run"] == "0":
                        a.scatter([], [], marker="s", s=33, color=color, label=t)
                    a.plot([float(r["lo"]), float(r["hi"])], [y, y], color=color, lw=1.45)
                    a.scatter(float(r["relative"]), y, marker=symbol, s=27, edgecolors=color, lw=1.25,
                              facecolors=color if r["run"] == "0" else "white", zorder=3)
    a.set_yticks(range(4), ["1 / 1 / 1", "1 / 1 / 2", "1 / 1 / 129", "1 / 5 / 129"])
    a.set_xlim(.093, 2.65)
    a.set_xticks([.1,.2,.5,1,2], ["0.1×","0.2×","0.5×","1×","2×"])
    a.set_ylim(3.51, -.51)
    a.grid(axis="y", color="#e6ecf1")
    a.set_ylabel("Query lengths of three requests")
    a.set_xlabel("New / old operator time (log scale)")
    a.legend(loc="upper center", bbox_to_anchor=(.5, -.20), ncol=2, title="Total lengths", fontsize=9,
             title_fontsize=9, columnspacing=1.1, handletextpad=.3)
    a.set_title("Paged attention  ·  8 or 16 query heads, BF16", fontsize=11, pad=10, loc="left")
    settings = [(dict(length=n, chunk=c), f"{n:,}    q = {c:>3}") for n in (512, 2048) for c in (1, 128)]
    network_panel(b, load(folder / "decode.csv"), settings,
                  [("one", "o", TEAL, "Middle layer", .135), ("target", "D", GOLD, "All 22 layers", -.135)],
                  "relative")
    b.set_xlim(-4, 54)
    b.set_xticks(range(0, 51, 10))
    b.set_title("Cached TinyLlama  ·  32 query heads, FP16", fontsize=11, pad=10, loc="left")
    fig.suptitle("Unified attention in mixed batches and single-request inference", fontsize=14,
                 fontweight="bold")
    finish(fig, folder / "paged.png")


def storage(folder):
    rows = [r for r in load(folder / "kv_interactions.csv") if r["phase"] == "full"]
    settings = [(dict(length=n, chunk=c), f"{n:,}    q = {c:>3}")
                for n in (512, 2048) for c in (1, 2, 128)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.2, 4.5), layout="constrained")
    a.axvline(0, color=INK, lw=.85)
    for i, (spec, _) in enumerate(settings):
        group = [r for r in rows if int(r["totals"]) == spec["length"] and int(r["queries"]) == spec["chunk"]]
        assert len(group) == 2
        for k, c, dy, marker, title in (("v_old", SLATE, -.14, "s", "Old code"),
                                        ("v_new", GOLD, .14, "D", "New code")):
            for r in group:
                y = i + dy + (int(r["run"])-.5)*.10
                point, lo, hi = [float(r[f"{k}_{x}"])/1000 for x in ("us", "lo", "hi")]
                a.plot([lo, hi], [y, y], color=c, lw=1.45)
                a.scatter(point, y, s=30, marker=marker, edgecolors=c, linewidths=1.4, zorder=3,
                          facecolors="white" if r["run"] == "1" else c,
                          label=title if i == 0 and r["run"] == "0" else None)
    a.set_yticks(np.arange(len(settings)), [r[1] for r in settings])
    a.set_ylim(len(settings)-.49, -.51)
    a.set_xlim(-.4, 5.5)
    a.grid(axis="y", color="#e6ecf1")
    a.legend(loc="upper center", bbox_to_anchor=(.5, -.21), ncol=2, fontsize=9)
    a.set_title("Change V layout only, hold K on new layout", fontsize=11, loc="left", pad=9)
    a.set_xlabel("Additional time with new V (ms)")
    network_panel(b, load(folder / "kv_model.csv"), settings,
                  [("new", "D", GOLD, "New", .25), ("hybrid", "o", TEAL, "New with old V", 0),
                   ("sdpa", "s", SLATE, "Dense SDPA", -.25)], "vs_old", ("old_lo", "old_hi"))
    b.set_title("End-to-end effect for a single cached request", fontsize=11, loc="left", pad=9)
    b.set_xlim(-39, 56)
    for ax in (a, b):
        ax.axhline(2.5, lw=.8, color="#b7c8d3")
    fig.suptitle("TinyLlama   ·   full forward with writes and reads at all 22 layers",
                 fontsize=14, fontweight="bold")
    finish(fig, folder / "kv.png")


def attention_error(folder):
    rows = load(folder / "attention.csv")
    pairs = [(layer, tokens) for layer in (4, 5) for tokens in (64, 320, 2048)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), layout="constrained", sharey=True)
    for ax, key, label in zip(axes, ("forward", "dq"), ("Attention output", "Query gradient"), strict=True):
        for i, (layer, length) in enumerate(pairs):
            for j in (0, 1):
                group = {r["arm"]: float(r[key])*100 for r in rows if int(r["run"]) == j
                         and int(r["layer"]) == layer and int(r["tokens"]) == length}
                y = i+(j-.5)*.26
                ax.plot([group["efficient"], group["centered"]], [y, y], color="#a2b4c0", lw=1)
                for arm, color, marker, name in [("efficient", GOLD, "o", "Original scores"),
                                                  ("centered", TEAL, "D", "Row maximum subtracted")]:
                    ax.scatter(group[arm], y, edgecolors=color, s=29, lw=1.3, marker=marker,
                               facecolors=color if j == 0 else "white", zorder=3,
                               label=name if i == j == 0 else None)
        ax.axhline(2.5, color="#becfd4", lw=1)
        ax.grid(axis="x", color="#e3ebee")
        ax.set_ylim(5.5, -.5)
        ax.set_xlim(left=0)
        ax.set_title(label, loc="left", pad=9, fontsize=11)
        ax.set_xlabel("Relative L2 error vs FP64")
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=2 if key == "forward" else 1))
    axes[0].set_yticks(np.arange(len(pairs)), [f"Layer {l+1}   ·   {n:,} tokens" for l, n in pairs])
    axes[0].set_xticks([0, .02, .04, .06, .08])
    axes[1].set_xticks(np.arange(7)/2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    fig.suptitle("Row shifts in efficient SDPA on Pythia-70M activations",
                 fontweight="bold", fontsize=14)
    finish(fig, folder / "attention_error.png")


def releases(folder):
    rows = load(folder / "release_timings.csv")
    versions = list(dict.fromkeys(r["version"] for r in load(folder / "releases.csv")))
    x = np.arange(len(versions))
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10.8, 6.6), layout="constrained")
    panels = [(("softmax", "log_softmax"), "FP16, 4,096 × 32,768"),
              (("frag2048", "layout"), "FP32 logsumexp, 8,192 × 16,384")]
    labels = dict(softmax="softmax", log_softmax="log_softmax",
                  frag2048="Inferred layout", layout="Explicit layout")
    for ax, (cases, title) in zip(axes, panels, strict=True):
        for idx, case in enumerate(cases):
            color = (GOLD, TEAL)[idx]
            for trial in ("0", "1"):
                select = {r["version"]: float(r["us"])/1000 for r in rows
                          if r["case"] == case and r["run"] == trial}
                times = [select[v] for v in versions]
                ax.plot(x + (-.04 if trial == "0" else .04), times, color=color,
                        marker="o" if trial == "0" else "+", markersize=5,
                        label=labels[case] if trial == "0" else None, lw=1.4 if trial == "0" else .6)
        ax.set_yscale("log")
        ax.set_ylabel("Latency (ms, log scale)")
        ax.grid(axis="y", color="#dae3e9", alpha=.9)
        ax.set_title(title, loc="left", fontsize=11, pad=7)
        ax.legend(loc="upper right")
        ax.set_xlim(-.45, len(x)-.55)
        ax.margins(y=.20)
    axes[0].axvspan(-.45, .5, color=GOLD, alpha=.08)
    axes[1].axvspan(versions.index("0.1.8")-.5, versions.index("0.1.13")+.5, color=GOLD, alpha=.08)
    axes[1].set_xticks(x, versions, rotation=32, ha="right", fontsize=9)
    axes[1].set_xlabel("TileLang version   ·   two independent runs per point")
    fig.suptitle("Same A100 and NVCC, different generated kernels", fontsize=14, fontweight="bold")
    finish(fig, folder / "releases.png")


def locality(folder):
    rows = load(folder / "locality.csv")
    colors = (TEAL, GOLD)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, layout="constrained")
    treatments = ["zero", "real", "permuted", "remap", "balanced", "random"]
    ticks = ["All zero", "Real", "Shuffled", "Remapped", "Balanced", "Uniform"]
    y = np.arange(len(treatments))
    for ax, (model, n) in zip(axes, [("qwen", "8192"), ("tiny", "2048")], strict=True):
        for j, phase in enumerate(("repeat", "evict")):
            values = [[float(next(r["us"] for r in rows if r["arm"] == "inc" and r["tokens"] == n
                                  and r["model"] == model and r["phase"] == phase and
                                  r["distribution"] == k and r["run"] == trial))
                       for k in treatments] for trial in ("0", "1")]
            z = y + (j-.5)*.38
            ax.barh(z, np.mean(values, axis=0), height=.34, color=colors[j], alpha=.88,
                    label=("Immediate repeat", "After 256 MiB touch")[j])
            ax.scatter(values[0], z, marker="|", color=INK, s=34, lw=1.8)
            ax.scatter(values[1], z, marker="|", color=INK, s=34, lw=1.8)
        ax.set_xlabel("PyTorch input lookup (µs)")
        ax.set_yticks(y, ticks)
        ax.set_title(("Qwen" if model == "qwen" else "TinyLlama") + f"  ·  {int(n):,} tokens", pad=8)
        ax.grid(axis="x", color="#e2e9ee")
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    fig.suptitle("Embedding lookup with controlled changes to token IDs",
                 fontweight="bold", fontsize=14)
    finish(fig, folder / "locality.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULTS)
    root = p.parse_args().out
    for needed, plot in (("choices.csv", selection), ("stores1.jsonl.gz", stores),
                         ("policy.csv", external), ("vision.csv", group_norm), ("decode.csv", attention),
                         ("shapes.csv", shapes), ("kv_interactions.csv", storage),
                         ("release_timings.csv", releases), ("attention.csv", attention_error),
                         ("locality.csv", locality), ("rounding.csv", precision), ("scoring.csv", scoring)):
        if (root / needed).exists():
            plot(root)
