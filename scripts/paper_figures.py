"""Figures for the paper, from the committed result tables (no model or GPU needed).

    python scripts/paper_figures.py            # writes results/figures/*.pdf and *.png

Reads results/experiments/main/runs.csv (stage I-III final models), results/experiments/main/addendum.csv
(cka_dynamic, cka_pt seeds, per-export scores) and results/experiments/dip/runs.csv (repetition experiment).
"""
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "results/experiments/main"
DIP = ROOT / "results/experiments/dip"
OUT = ROOT / "results/figures"

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# categorical slots in fixed order; shape is the second encoding (scatter: colour is never alone)
ARMS = {
    "sft": ("SFT (learning-rate sweep)", "#257de0", "o"),
    "cka": ("CKA (weight sweep)", "#f47230", "s"),
    "cka_mid": ("CKA-mid", "#00b894", "^"),
    "mse": ("MSE", "#f2a600", "D"),
    "cka_dynamic": ("CKA, dynamic weight", "#ee7fac", "P"),
    "cka_pt": ("CKA on pretraining text", "#008a17", "*"),
}
TASKS = {"hellaswag:rc::olmes": "HellaSwag", "arc_challenge:mc::olmes": "ARC-C", "mmlu:mc::olmes": "MMLU",
         "naturalqs::olmes": "NQ", "triviaqa::olmes": "TriviaQA"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "grid.color": GRID, "grid.linewidth": 0.6, "axes.grid": True,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2,
    "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42,
})


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def finals():
    """Seed-0 final models of the curve runs: {arm: [(lr, c, learning, retention, heldout)]}."""
    out, seen = {}, set()
    for r in rows(MAIN / "runs.csv"):
        if r["name"] in seen or "@" in r["model"] or r["seed"] != "0" or num(r["learning"]) is None:
            continue
        seen.add(r["name"])
        out.setdefault(r["method"], []).append(
            (num(r["lr"]), num(r["c"]), num(r["learning"]), num(r["retention"]), num(r["retention_heldout"])))
    for r in rows(MAIN / "addendum.csv"):          # cka_dynamic lives in this checkout only
        if r["method"] == "cka_dynamic" and "@" not in r["model"] and num(r["learning"]) is not None:
            out.setdefault("cka_dynamic", []).append(
                (num(r["lr"]), num(r["c"]), num(r["learning"]), num(r["retention"]), num(r["heldout"])))
    return out


def fig_frontier(data):
    """Learning against retention: every arm's curve, tuning and held-out retention."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5))
    for ax, k, title in ((axes[0], 3, "Retention (tuning tasks)"), (axes[1], 4, "Held-out retention")):
        for arm, (label, colour, marker) in ARMS.items():
            pts = data.get(arm, [])
            if arm == "sft":
                pts = sorted((p for p in pts if p[0] <= 3.0e-5), key=lambda p: p[0])
            elif arm == "cka_pt":
                pts = [p for p in pts if p[0] == 3.0e-5 and p[1] == 3]
            else:
                pts = sorted((p for p in pts if p[0] == 3.0e-5), key=lambda p: p[1])
            pts = [p for p in pts if p[k] is not None]
            if not pts:
                continue
            ax.plot([p[2] for p in pts], [p[k] for p in pts], color=colour, marker=marker, lw=1.4,
                    ms=11 if marker == "*" else 5.5, mec="white", mew=0.8, label=label, zorder=3,
                    ls="-" if len(pts) > 1 else "none")
            if arm == "sft":
                for p in pts:
                    if p[0] in (5.0e-6, 2.0e-5, 3.0e-5):
                        ax.annotate(f"lr {p[0]:.0e}".replace("e-0", "e-"), (p[2], p[k]), xytext=(5, 5),
                                    textcoords="offset points", fontsize=7, color=INK2)
        ax.set_title(title)
        ax.set_xlabel("Learning: mean(IFEval, GSM8K)")
    axes[0].set_ylabel("Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, handlelength=1.8, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save(fig, "fig_frontier")


def fig_weight(data):
    """Anchor strength against learning and retention at lr 3e-5, with plain SFT as the reference line."""
    sft = next(p for p in data["sft"] if p[0] == 3.0e-5)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for ax, k, title in ((axes[0], 2, "Learning"), (axes[1], 3, "Retention")):
        ax.axhline(sft[k], color=ARMS["sft"][1], lw=1.4, ls="--", zorder=2)
        ax.annotate("plain SFT", (3, sft[k]), xytext=(0, -10), textcoords="offset points", ha="right",
                    fontsize=7.5, color=INK2)
        for arm in ("cka", "cka_mid", "mse"):
            label, colour, marker = ARMS[arm]
            pts = sorted((p for p in data[arm] if p[0] == 3.0e-5), key=lambda p: p[1])
            ax.plot([p[1] for p in pts], [p[k] for p in pts], color=colour, marker=marker, lw=1.6, ms=5.5,
                    mec="white", mew=0.8, label=label.replace(" (weight sweep)", ""), zorder=3)
        ax.set_xscale("log")
        ax.set_xticks([0.03, 0.1, 0.3, 1, 3], ["0.03", "0.1", "0.3", "1", "3"])
        ax.minorticks_off()
        ax.set_xlabel("Relative anchor weight c")
        ax.set_title(title)
    lo = min(p[3] for a in ("cka", "cka_mid", "mse") for p in data[a] if p[0] == 3.0e-5)
    axes[1].set_ylim(min(lo, sft[3]) - 1.5, max(46.0, sft[3]) + 1.5)   # same span scale as the claim: flat
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(loc="lower left")
    fig.tight_layout()
    save(fig, "fig_weight")


def fig_dip():
    """Left: plain SFT's scores along training (3 seeds). Right: the repetition experiment."""
    add = [r for r in rows(MAIN / "addendum.csv") if r["method"] == "sft" and num(r["lr"]) == 3.0e-5]
    from dip_report import scores_of      # the base model's scores, read from results/olmes/base-chat
    base = scores_of("base-chat")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    ax = axes[0]
    colours = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    steps = [3358, 6717, 10076, 13434]
    ends = []
    for (key, name), colour in zip(TASKS.items(), colours):
        mean, sd = [0.0], [0.0]
        for s in steps:
            v = [num(r[key]) - num(base[key]) for r in add if int(r["step"]) == s and num(r[key]) is not None]
            m = sum(v) / len(v)
            mean.append(m)
            sd.append(math.sqrt(sum((x - m) ** 2 for x in v) / max(len(v) - 1, 1)))
        x = [0, 25, 50, 75, 100]
        ax.fill_between(x, [m - e for m, e in zip(mean, sd)], [m + e for m, e in zip(mean, sd)], color=colour,
                        alpha=0.15, lw=0)
        ax.plot(x, mean, color=colour, marker="o", ms=4.5, mec="white", mew=0.8, zorder=3)
        ends.append([mean[-1], name, colour])
    ends.sort()
    for i in range(1, len(ends)):                      # keep the end labels apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.6)
    for y, name, colour in ends:                       # a key in the series colour, the name in ink
        ax.plot([104, 108], [y, y], color=colour, lw=2, solid_capstyle="round", clip_on=False)
        ax.annotate(name, (108, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK)
    ax.axvline(50, color=INK2, lw=0.8, ls=":")
    ax.annotate("data repeat", (50, ax.get_ylim()[0]), xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK2)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlim(-3, 132)
    ax.set_xlabel("Training done (%)")
    ax.set_ylabel("Change from base model (points)")
    ax.set_title("Plain SFT, 2 epochs (3 seeds)")

    ax = axes[1]
    hs = "hellaswag:rc::olmes"
    dip = rows(DIP / "runs.csv")
    for run, label, colour, marker in (("dip-sft_new-lr3e-05-s0", "new data throughout", "#257de0", "o"),
                                       ("dip-sft_rep-lr3e-05-s0", "data repeat from midpoint", "#f47230", "s")):
        pts = sorted((int(r["step"]), num(r[hs])) for r in dip if r["run"] == run and num(r[hs]) is not None)
        pts = [(0, num(base[hs]))] + pts
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=colour, marker=marker, ms=4.5, mec="white",
                mew=0.8, zorder=3)
        ax.annotate(label, (6717, pts[-1][1]), xytext=(0, -16 if "repeat" in label else 12),
                    textcoords="offset points", ha="right", fontsize=7.5, color=INK)
    ax.axhline(num(base[hs]), color=INK2, lw=0.8, ls="--")
    ax.annotate("base model", (6717, num(base[hs])), xytext=(-2, 3), textcoords="offset points", ha="right",
                fontsize=7, color=INK2)
    ax.axvline(3358, color=INK2, lw=0.8, ls=":")
    ax.annotate("midpoint", (3358, 65.2), xytext=(4, 0), textcoords="offset points", fontsize=7, color=INK2)
    ax.set_ylim(65.0, 69.6)
    ax.set_xlabel("Optimizer step (same learning-rate schedule in both runs)")
    ax.set_ylabel("HellaSwag accuracy (%)")
    ax.set_title("Repetition experiment, 1 epoch of steps")
    fig.tight_layout()
    save(fig, "fig_dip")


def fig_cka_pt():
    """cka_pt minus SFT, paired by seed: at 50% of training (3 seeds) and for the final model (seed 0)."""
    add = rows(MAIN / "addendum.csv")
    keys = [("learning", "Learning"), ("gsm8k::tulu", "GSM8K"), ("ifeval::tulu", "IFEval"), ("retention", "Retention"),
            ("mmlu:mc::olmes", "MMLU"), ("arc_challenge:mc::olmes", "ARC-C"), ("hellaswag:rc::olmes", "HellaSwag"),
            ("naturalqs::olmes", "NQ"), ("triviaqa::olmes", "TriviaQA")]

    def at(method, seed, step, key):
        for r in add:
            if (r["method"] == method and int(r["seed"]) == seed and int(r["step"]) == step
                    and (method == "sft" and num(r["lr"]) == 3.0e-5 or method == "cka_pt" and num(r["c"]) == 3)):
                return num(r[key])
        return None

    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    t975 = {2: 4.303, 1: 12.706}
    for i, (key, name) in enumerate(keys):
        y = len(keys) - 1 - i
        d = [at("cka_pt", s, 6717, key) - at("sft", s, 6717, key) for s in (0, 1, 2)
             if at("cka_pt", s, 6717, key) is not None and at("sft", s, 6717, key) is not None]
        m = sum(d) / len(d)
        if len(d) > 1:
            half = t975[len(d) - 1] * math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1)) / math.sqrt(len(d))
            ax.plot([m - half, m + half], [y, y], color="#257de0", lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(d, [y] * len(d), s=14, color="#257de0", alpha=0.45, lw=0, zorder=3)
        ax.scatter([m], [y], s=42, color="#257de0", edgecolor="white", lw=0.9, zorder=4,
                   label="50% of training: mean of 3 seeds, 95% interval" if i == 0 else None)
        a, b = at("cka_pt", 0, 13434, key), at("sft", 0, 13434, key)
        if a is not None and b is not None:
            ax.scatter([a - b], [y - 0.28], s=40, marker="D", color="#f47230", edgecolor="white", lw=0.9, zorder=4,
                       label="final model: seed 0" if i == 0 else None)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.axhline(len(keys) - 3.5, color=GRID, lw=0.8)
    ax.set_yticks(range(len(keys)), [n for _, n in reversed(keys)])
    for lab in ax.get_yticklabels():
        if lab.get_text() in ("Learning", "Retention"):
            lab.set_fontweight("bold")
        lab.set_color(INK)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("CKA on pretraining text − plain SFT (points)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.2), ncol=1, handletextpad=0.3)
    fig.tight_layout()
    save(fig, "fig_cka_pt")


if __name__ == "__main__":
    data = finals()
    fig_frontier(data)
    fig_weight(data)
    fig_dip()
    fig_cka_pt()
