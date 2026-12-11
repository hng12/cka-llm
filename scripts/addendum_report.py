"""The runs added on 2026-12-09 and 2026-12-10 against the main experiment (stages seeds_pt,
seeds_kl, seeds_replay, dynamic and final of configs/experiments/cka_main.yaml); sections 1-3 are
all at lr 3e-5:

    python scripts/addendum_report.py      # -> results/experiments/main/addendum.md, addendum.csv,
                                           #    plots/addendum.png

1. cka_pt (c 3) against plain SFT over seeds 0-2, paired by seed (a seed fixes the order of the
   SFT data, so a pair differs in the anchor and its C4 stream only).
2. At seed 1, cka_pt against its two controls on the same C4 text: kl_pt (c 3, KL to the base
   model's next-token distribution) and replay (c 0.3, cross-entropy on the text itself).
3. At seed 0, CKA with a dynamically balanced weight (cka_dynamic: the weighted CKA term held at
   a set ratio of the running CE) against the fixed-weight CKA runs and SFT, with each run's
   ratio of the weighted CKA term to CE (scripts/loss_ratio.py).
4. Stage IV, the pre-registered comparison at matched learning: SFT, CKA, CKA-mid and MSE at the
   settings in the manifest's `selected`, seeds 0-2, each anchored arm against SFT at the same
   seed (seed 0 is the stage III curve run; seeds 1-2 were added on 2026-12-10).

Scores are read from each model's OLMES metrics.json, which is committed, so runs trained on the
other cluster are included; the trainer's CE comes from checkpoints/<run>/metrics.jsonl where the
run is local and from the committed runs.csv otherwise. Intervals over instances (paired
bootstrap, 2,000 resamples) need both models' per-instance predictions, which exist only where
the models were evaluated; across clusters the yardstick is the spread over seeds (stage I: sd of
learning up to 0.5, of retention up to 0.2 points). It reports whatever is scored so far and
writes only its own three files. The figure shows one export: the latest one at which a run added
on 2026-12-09 is scored, or the one given with --export.
"""

import argparse
import csv
import datetime
import json
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ckallm.analysis import at_step, bootstrap, instances  # noqa: E402
from ckallm.benchmarks.olmes import full_scores  # noqa: E402
from ckallm.experiments import all_runs, load_manifest  # noqa: E402
from ckallm.paths import CHECKPOINTS, RESULTS, ROOT  # noqa: E402
from loss_ratio import AFTER, local_rows, summarize  # noqa: E402  (scripts/ is on sys.path when run as a script)
from report import COLORS, GRID, INK, MARKERS, MUTED, frontier  # noqa: E402  (one palette for every figure)

MANIFEST = "configs/experiments/cka_main.yaml"
LR = 3e-5
ARMS = {"sft": None, "cka_pt": 3.0, "kl_pt": 3.0, "replay": 0.3}   # sections 1-2: method -> c (None: no anchor)
WEIGHTING = ("sft", "cka", "cka_dynamic")                          # section 3, seed 0, every c
RATIOS = "results/calibration/cka_loss_ratio.json"                 # scripts/loss_ratio.py, for runs not local
NEW_STAGES = {"seeds_pt", "seeds_kl", "seeds_replay", "dynamic"}   # the stages added on 2026-12-09
STAGE4 = ("sft", "cka", "cka_mid", "mse")                          # section 4: the manifest's stage `final`
EXPORTS = [(3358, "25%"), (6717, "50%"), (10076, "75%"), (13434, "100%")]
HS, ARC, MMLU, NQ, TQA = ("hellaswag:rc::olmes", "arc_challenge:mc::olmes", "mmlu:mc::olmes",
                          "naturalqs::olmes", "triviaqa::olmes")
IFEVAL, GSM, AGI, PRO = "ifeval::tulu", "gsm8k::tulu", "agi_eval_english:1shot::olmes", "mmlu_pro:mc::none"
COMPOSITES = {"learning": [IFEVAL, GSM], "retention": [MMLU, ARC, HS, NQ], "heldout": [TQA, AGI, PRO]}
LABEL = {HS: "HellaSwag", ARC: "ARC-C", MMLU: "MMLU", NQ: "NQ", TQA: "TriviaQA", GSM: "GSM8K", IFEVAL: "IFEval",
         AGI: "AGIEval-En", PRO: "MMLU-Pro", "learning": "**learning**", "retention": "**retention**",
         "heldout": "**held-out retention**", "sft_ce": "SFT CE", "c4_ce": "C4 CE"}
EVERY = ["learning", GSM, IFEVAL, "retention", MMLU, ARC, HS, NQ, TQA, "sft_ce", "c4_ce"]   # at every export
FINAL = EVERY[:9] + ["heldout", AGI, PRO] + EVERY[9:]                                       # final models
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}   # two-sided 95% t quantile by degrees of freedom


def fmt(v, key=None, sign=False):
    if v is None:
        return "-"
    digits = 3 if key in ("sft_ce", "c4_ce") else 1
    return f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}"


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def model_name(run: str, step: int) -> str:
    return run if step == EXPORTS[-1][0] else f"{run}@{step}"


def metrics_of(run: str, step: int, committed: dict) -> dict | None:
    """One export's scores, composites and trainer CE; None until its 7 per-snapshot tasks are scored."""
    model = model_name(run, step)
    scores = {k: v["score"] for k, v in full_scores(model).items()}
    m = {t: scores.get(t) for t in (HS, ARC, MMLU, NQ, TQA, GSM, IFEVAL, AGI, PRO)}
    if any(m[t] is None for t in COMPOSITES["learning"] + COMPOSITES["retention"] + [TQA]):
        return None
    for name, tasks in COMPOSITES.items():
        m[name] = None if any(m[t] is None for t in tasks) else statistics.mean(m[t] for t in tasks)
    row = at_step(CHECKPOINTS / run, step)
    if row.get("step") == step:
        m["sft_ce"], m["c4_ce"] = row.get("val/train/ce"), row.get("val/c4/ce")
    else:
        old = committed.get(model, {})
        m["sft_ce"], m["c4_ce"] = (float(old[k]) if old.get(k) else None for k in ("sft_ce", "c4_ce"))
    return {"model": model, **m}


def trained_on(run: str) -> str:
    info = CHECKPOINTS / run / "run_info.jsonl"
    if not info.exists():
        return "not in this checkout"
    hosts = []
    for line in info.read_text().splitlines():
        host = (json.loads(line).get("hardware") or {}).get("host", "?")
        hosts += [] if host in hosts else [host]
    return ", ".join(hosts)


def paired(a: list[float], b: list[float], key) -> list[str]:
    """Cells for the differences a - b of seed-paired values: mean, each seed's, 95% t interval."""
    d = [x - y for x, y in zip(a, b)]
    if not d:
        return ["-", "-", "-"]
    mean = statistics.mean(d)
    each = ", ".join(fmt(x, key, sign=True) for x in d)
    if len(d) < 2:
        return [fmt(mean, key, sign=True), each, "-"]
    half = T95[len(d) - 1] * statistics.stdev(d) / len(d) ** 0.5
    return [fmt(mean, key, sign=True), each, f"[{fmt(mean - half, key, sign=True)}, {fmt(mean + half, key, sign=True)}]"]


def mean_sd(values: list[float], key) -> str:
    if not values:
        return "-"
    return fmt(statistics.mean(values), key) + (f" ± {fmt(statistics.stdev(values), key)}" if len(values) > 1 else "")


def style(ax, title, ylabel):
    ax.set_title(title, color=INK, fontsize=10.5, loc="left")
    ax.set_xlabel("learning: IFEval + GSM8K (points)", color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)


AREA = {"*": 2.6, "P": 1.2, "X": 1.15, "h": 1.25}   # marker -> area factor that makes it read as large as a circle


def dot(ax, m, key, method, label=None, size=74, z=4):
    ax.scatter(m["learning"], m[key], s=size * AREA.get(MARKERS[method], 1), marker=MARKERS[method], color=COLORS[method],
               edgecolor="white", linewidths=1.2, zorder=z, label=label)


def tag(ax, m, key, text, dx=0, dy=0, ha="left", va="center", leader=False):
    """A direct label in text ink beside a mark; with `leader`, set apart and joined by a hairline."""
    ax.annotate(text, (m["learning"], m[key]), xytext=(dx, dy), textcoords="offset points", color=INK, fontsize=8,
                ha=ha, va=va, zorder=6,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7, shrinkA=1, shrinkB=5) if leader else None)


def frame(ax, points, key, base, wide=False, legend_rows=0):
    """Axis limits around the plotted runs, with a clear band below them for a legend of
    `legend_rows` entries; the base model as a line where it is near, a note otherwise."""
    xs, ys = [x for x, _ in points], [y for _, y in points]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    padx, pady = max(0.35, 0.12 * (x1 - x0)), max(0.25, 0.15 * (y1 - y0))
    ax.set_xlim(x0 - (padx if wide else 2.5 * padx), x1 + 1.6 * padx)
    hi = y1 + pady
    b = base.get(key)
    if b is not None and y1 < b <= y1 + max(2.0, 2 * (y1 - y0)):
        hi = b + pady
    band = 0.10 + 0.062 * legend_rows          # share of the axis height kept clear below the lowest run
    lo = y0 - (hi - y0) * band / (1 - band)
    ax.set_ylim(lo, hi)
    if b is not None and lo <= b <= hi:
        ax.axhline(b, color=INK, ls=":", lw=1, zorder=1)
        ax.text(1.0, b, f"base model ({b:.1f}) ", transform=ax.get_yaxis_transform(), color=INK, fontsize=8,
                ha="right", va="bottom")
    elif b is not None:
        ax.text(1.0, 1.0, f"base model: {b:.1f} ({'above' if b > hi else 'below'} this range) ", transform=ax.transAxes,
                color=INK, fontsize=8, ha="right", va="top")


def legend(ax, order):
    handles, labels = ax.get_legend_handles_labels()
    rank = lambda item: next((i for i, start in enumerate(order) if item[1].startswith(start)), len(order))
    if handles:
        ax.legend(*zip(*sorted(zip(handles, labels), key=rank)), frameon=False, loc="lower left", fontsize=8.5)
    return len(handles)


def plot(path, step, label, sweep, seeded, weight, base, missing):
    """Learning against retention at one export. Top row: the C4-text anchors and plain SFT at
    lr 3e-5, runs of one seed joined. Bottom row: CKA with a fixed and with a dynamic weight.
    Left: the tuning sets. Right: the held-out sets for final models, otherwise TriviaQA, the one
    held-out task scored at every export. Behind both: plain SFT at the other learning rates."""
    final = step == EXPORTS[-1][0]
    columns = [("retention", "retention, tuning sets (points)"),
               ("heldout", "retention, held-out sets (points)") if final else (TQA, "TriviaQA, a held-out set (points)")]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.6))
    for col, (key, ylabel) in enumerate(columns):
        back = [(m["learning"], m[key], lr) for lr, m in sweep if m and m[key] is not None]
        front = [(x, y) for x, y, _ in frontier(back)]
        for row in (0, 1):
            ax = axes[row][col]
            if len(front) > 1:
                ax.plot(*zip(*front), "-", color=COLORS["sft"], lw=1.5, zorder=2)
            others = [(x, y) for x, y, lr in back if abs(lr - LR) > 1e-12]
            if others:
                ax.scatter(*zip(*others), s=34, marker=MARKERS["sft"], facecolor="white", edgecolor=COLORS["sft"],
                           linewidths=1.4, zorder=3, label="SFT, other learning rates (seed 0), frontier joined")
        # top: runs of one seed joined to that seed's plain-SFT run
        ax, shown, named = axes[0][col], [], set()
        for seed in sorted({seed for seeds in seeded.values() for seed in seeds}):
            ref = seeded["sft"].get(seed)
            if ref and ref[key] is not None:
                dot(ax, ref, key, "sft", None if "sft" in named else "SFT, lr 3e-5")
                tag(ax, ref, key, f"seed {seed}", dx=-7, ha="right")
                named.add("sft")
                shown.append((ref["learning"], ref[key]))
            for method in ("cka_pt", "kl_pt", "replay"):
                m = seeded[method].get(seed)
                if not m or m[key] is None:
                    continue
                if ref and ref[key] is not None:
                    ax.plot([ref["learning"], m["learning"]], [ref[key], m[key]], "-", color=MUTED, lw=1, zorder=2)
                else:
                    tag(ax, m, key, f"seed {seed}", dx=7)
                dot(ax, m, key, method, None if method in named else f"{method}, c {ARMS[method]:g}")
                named.add(method)
                shown.append((m["learning"], m[key]))
        style(ax, "Anchors on C4 text and plain SFT, lr 3e-5", ylabel)
        rows = legend(ax, ["SFT, lr", "SFT, other", "cka_pt", "kl_pt", "replay"]) if col == 0 else 0
        if shown:
            frame(ax, shown, key, base, legend_rows=rows)
        # bottom: the fixed-weight sweep joined in order of c, the dynamic runs, plain SFT at the same lr
        ax, shown = axes[1][col], []
        fixed = [(c, m) for method, c, m in weight if method == "cka" and m and m[key] is not None]
        if len(fixed) > 1:
            ax.plot([m["learning"] for _, m in fixed], [m[key] for _, m in fixed], "-", color=COLORS["cka"], lw=1.5, zorder=2)
        for i, (c, m) in enumerate(fixed):
            dot(ax, m, key, "cka", "CKA, fixed weight (c: multiple of the calibrated weight)" if i == 0 else None)
            if i == 0:   # plain SFT sits on or below-right of the weakest anchor: label it up and to the right
                tag(ax, m, key, f"c {c:g}", dx=24, dy=20, leader=True)
            elif i == len(fixed) - 1:
                tag(ax, m, key, f"c {c:g}", dy=-11, ha="center", va="top")
            shown.append((m["learning"], m[key]))
        first = True
        for method, c, m in weight:
            if method == "sft" and m and m[key] is not None:   # smaller and on top: the weakest anchors sit on it
                dot(ax, m, key, "sft", "SFT, lr 3e-5", size=40, z=5)
                shown.append((m["learning"], m[key]))
            if method == "cka_dynamic" and m and m[key] is not None:
                dot(ax, m, key, "cka_dynamic", "CKA, dynamic weight (CKA term held at this ratio of CE)" if first else None)
                tag(ax, m, key, f"ratio {c:g}", dy=10, ha="center", va="bottom")
                shown.append((m["learning"], m[key]))
                first = False
        style(ax, "CKA on the SFT batch: fixed and dynamic weight, lr 3e-5, seed 0", ylabel)
        rows = legend(ax, ["SFT, lr", "SFT, other", "CKA, fixed", "CKA, dynamic"]) if col == 0 else 0
        if shown:   # this row keeps plain SFT's whole frontier in view; the top row zooms in on the seed pairs
            frame(ax, shown + front, key, base, wide=True, legend_rows=rows)
    fig.suptitle(f"Learning against retention at {label} of training: the runs added on 2026-12-09 and the main experiment",
                 color=INK, fontsize=12, x=0.01, ha="left")
    note = ("Each point is one model scored on every instance. Top: a grey line joins a run to the plain-SFT run of "
            "its seed (same order of SFT data). Hollow circles: plain SFT at other learning rates.")
    if missing:
        note += " Not scored at this export yet: " + ", ".join(missing) + "."
    fig.text(0.01, 0.005, note, color=MUTED, fontsize=8.5, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", help="default: results/experiments/main/")
    p.add_argument("--export", choices=[name for _, name in EXPORTS],
                   help="the export the figure shows (default: the latest one at which a run added on 2026-12-09 is scored)")
    args = p.parse_args()
    out = ROOT / (args.out or "results/experiments/main")
    out.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "experiments" / "main" / "runs.csv") as f:
        committed = {r["model"]: r for r in csv.DictReader(f)}
    base_hs = (full_scores("base-chat").get(HS) or {}).get("score")

    runs, weighting = {}, {}   # (method, seed) -> run name; (method, c) -> run name at seed 0
    sweep, new = {}, []        # lr -> plain-SFT run at seed 0; the runs added on 2026-12-09
    stage4 = {}                # (method, seed) -> run name, stage IV
    manifest = load_manifest(MANIFEST)
    for name, r in all_runs(manifest).items():
        if "final" in r["stages"]:
            stage4[(r["method"], r["seed"])] = name
        if r["method"] == "sft" and r["seed"] == 0:
            sweep[r["lr"]] = name
        if abs(r["lr"] - LR) > 1e-12:
            continue
        if NEW_STAGES & set(r["stages"]):
            new.append(name)
        if r["method"] in ARMS and r["c"] == ARMS[r["method"]]:
            runs[(r["method"], r["seed"])] = name
        if r["method"] in WEIGHTING and r["seed"] == 0:
            weighting[(r["method"], r["c"])] = name
    scored = {key: {step: metrics_of(name, step, committed) for step, _ in EXPORTS} for key, name in runs.items()}
    get = lambda method, seed, step: (scored.get((method, seed)) or {}).get(step)
    wscored = {key: {step: metrics_of(name, step, committed) for step, _ in EXPORTS} for key, name in weighting.items()}
    fscored = {key: {step: metrics_of(name, step, committed) for step, _ in EXPORTS} for key, name in stage4.items()}

    with open(out / "addendum.csv", "w", newline="") as f:
        keys = ["run", "method", "lr", "c", "seed", "step", "model", "trained_on"] + [k for k in FINAL]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        every = all_runs(manifest)
        rows = {name: scored[key] for key, name in runs.items()}
        rows.update({name: wscored[key] for key, name in weighting.items()})
        rows.update({name: fscored[key] for key, name in stage4.items()})
        for name, exports in sorted(rows.items()):
            r = every[name]
            for step, _ in EXPORTS:
                if exports[step]:
                    w.writerow({"run": name, "method": r["method"], "lr": r["lr"], "c": r["c"], "seed": r["seed"],
                                "step": step, "trained_on": trained_on(name), **exports[step]})

    by_name = {name: scored[key] for key, name in runs.items()} | {name: wscored[key] for key, name in weighting.items()}
    steps = dict((name, step) for step, name in EXPORTS)
    step = steps[args.export] if args.export else max(
        [st for st, _ in EXPORTS if any(by_name[n][st] for n in new)], default=EXPORTS[-1][0])
    shown = dict(EXPORTS)[step]
    base_scores = {k: v["score"] for k, v in full_scores("base-chat").items()}
    base = {t: base_scores.get(t) for t in (TQA,)}
    for name, tasks in COMPOSITES.items():
        base[name] = statistics.mean(base_scores[t] for t in tasks) if all(t in base_scores for t in tasks) else None
    plot(out / "plots" / "addendum.png", step, shown,
         sweep=[(lr, metrics_of(name, step, committed)) for lr, name in sorted(sweep.items())],
         seeded={m: {seed: scored[(mm, seed)][step] for (mm, seed) in runs if mm == m} for m in ARMS},
         weight=[(k[0], k[1], wscored[k][step]) for k in sorted(weighting, key=lambda k: (WEIGHTING.index(k[0]), k[1] or 0))],
         base=base, missing=[n.removeprefix("main-").replace("-lr3e-05", "") for n in sorted(new) if not by_name[n][step]])

    lines = ["# Addendum: cka_pt across seeds, its controls, dynamically weighted CKA, and stage IV", "",
             f"Generated {datetime.datetime.now().isoformat(timespec='minutes')} by `scripts/addendum_report.py`. "
             "13,434 steps, lr 3e-5 in sections 1-3; scores are OLMES primary scores on every instance, in points; "
             "CE in nats per token. A seed fixes the order of the SFT data, so runs of the same seed are paired.", "",
             f"![Learning against retention at {shown} of training](plots/addendum.png)", "",
             f"The figure shows the models at {shown} of training (top: section 1 and 2; bottom: section 3).", "",
             "## Runs", ""]
    rows = []
    listed = {name: scored[key] for key, name in runs.items()}
    listed.update({name: wscored[key] for key, name in weighting.items() if key[0] == "cka_dynamic"})
    for name, exports in sorted(listed.items()):
        done = [label for step, label in EXPORTS if exports[step]]
        final = exports[EXPORTS[-1][0]]
        rows.append([f"`{name}`", ", ".join(done) or "none", "yes" if final and final["heldout"] is not None else "no",
                     trained_on(name)])
    lines += table(["run", "exports scored", "held-out tasks scored", "trained on"], rows)

    # --- 1. cka_pt against SFT, paired by seed ---------------------------------------------------
    seeds = sorted({seed for method, seed in runs if method == "cka_pt"})
    lines += ["## 1. cka_pt (c 3) against plain SFT, paired by seed", ""]
    for step, label in reversed(EXPORTS):
        both = [s for s in seeds if get("cka_pt", s, step) and get("sft", s, step)]
        if not both:
            continue
        keys = FINAL if step == EXPORTS[-1][0] else EVERY
        lines += [f"**At {label} of training** (seeds {', '.join(map(str, both))}). Difference = cka_pt − SFT, "
                  "then each seed's, then a 95% t interval over the seed pairs.", ""]
        rows = []
        for k in keys:
            ok = [s for s in both if get("cka_pt", s, step)[k] is not None and get("sft", s, step)[k] is not None]
            a, b = [get("cka_pt", s, step)[k] for s in ok], [get("sft", s, step)[k] for s in ok]
            rows.append([LABEL[k], mean_sd(b, k), mean_sd(a, k)] + paired(a, b, k))
        lines += table(["", "SFT", "cka_pt", "difference", "by seed", "95% interval"], rows)

    # --- 2. the controls -------------------------------------------------------------------------
    lines += ["## 2. cka_pt against its controls on the same C4 text", ""]
    for seed in sorted({seed for method, seed in runs if method in ("kl_pt", "replay")}):
        for step, label in reversed(EXPORTS):
            arms = [m for m in ARMS if get(m, seed, step)]
            if not any(m in arms for m in ("kl_pt", "replay")):
                continue
            keys = FINAL if step == EXPORTS[-1][0] else EVERY
            lines += [f"**Seed {seed} at {label} of training.**", ""]
            lines += table([""] + [m + ("" if ARMS[m] is None else f" c {ARMS[m]:g}") for m in arms],
                           [[LABEL[k]] + [fmt(get(m, seed, step)[k], k) for m in arms] for k in keys])
            rows = []
            for other in ("kl_pt", "replay", "sft"):
                if "cka_pt" not in arms or other not in arms:
                    continue
                a, b = get("cka_pt", seed, step), get(other, seed, step)
                cells = []
                for name in ("learning", "retention", "heldout"):
                    if a[name] is None or b[name] is None:
                        cells.append("-")
                        continue
                    ci = bootstrap(instances(a["model"]), COMPOSITES[name], None, other=instances(b["model"]))
                    cells.append(fmt(a[name] - b[name], sign=True)
                                 + ("" if ci is None else f" [{fmt(ci[0], sign=True)}, {fmt(ci[1], sign=True)}]"))
                rows.append([f"cka_pt − {other}"] + cells)
            if rows:
                lines += ["Differences, with a 95% paired bootstrap interval over instances where both models' "
                          "predictions are present:", ""]
                lines += table(["", "learning", "retention", "held-out retention"], rows)

    # --- 3. dynamically balanced weight -------------------------------------------------------------
    order = sorted(weighting, key=lambda k: (WEIGHTING.index(k[0]), k[1] or 0))
    label = lambda k: "SFT" if k[0] == "sft" else (f"fixed, c {k[1]:g}" if k[0] == "cka" else f"dynamic, ratio {k[1]:g}")
    saved = json.loads((ROOT / RATIOS).read_text())["runs"] if (ROOT / RATIOS).exists() else {}
    share = {}
    for key in order:
        if key[0] != "sft":
            share[key] = summarize(local_rows(weighting[key])) or saved.get(weighting[key])
    lines += ["## 3. CKA with a dynamically balanced weight against fixed weights (seed 0)", "",
              "All-layer CKA on the SFT batch in both. Fixed: one weight λ = c × λ_ref for the whole run. Dynamic "
              "(`cka_dynamic`): the weight is reset every step so that the weighted CKA term stays at the given ratio "
              "of the running CE, which applies the anchor at full strength from the first steps, where a fixed "
              "weight is still weak. The ratio column puts both on one scale.", "",
              f"**The anchor's share of the loss**: weighted CKA term over CE, averaged after step {AFTER:,} and at "
              "single steps (`scripts/loss_ratio.py`; `-` until the run is that far), then the weight itself.", ""]
    at = ["20", "100", "1000", "3358", "6717", "13430"]
    rows = []
    for key in order:
        s = share.get(key)
        if key[0] == "sft" or not s:
            continue
        mean = s.get(f"mean_ratio_after_{AFTER}")
        rows.append([label(key), "-" if mean is None else f"{mean:.4f}"]
                    + [f"{s['at'][a]['ratio']:.4f}" if a in s["at"] else "-" for a in at]
                    + [f"{s['at'][a]['weight']:.3g}" if a in s["at"] and s["at"][a].get("weight") is not None else "-"
                       for a in ("100", "3358", "13430")] + [f"{s['last_step']:,}"])
    lines += table(["run", "mean ratio"] + [f"at {int(a):,}" for a in at]
                   + ["λ at 100", "λ at 3,358", "λ at 13,430", "last logged step"], rows)
    for step, name in reversed(EXPORTS):
        have = [k for k in order if wscored[k][step]]
        if not any(k[0] == "cka_dynamic" for k in have):
            continue
        keys = FINAL if step == EXPORTS[-1][0] else EVERY
        lines += [f"**At {name} of training.**", ""]
        lines += table([""] + [label(k) for k in have], [[LABEL[m]] + [fmt(wscored[k][step][m], m) for k in have] for m in keys])
    rows = []
    for key in order:
        hs = [wscored[key][step][HS] if wscored[key][step] else None for step, _ in EXPORTS]
        if key[0] == "cka_dynamic" and all(v is None for v in hs):
            continue
        seen = [v for v in hs if v is not None]
        rows.append([label(key)] + [fmt(v) for v in hs]
                    + [fmt(base_hs - min(seen)) if seen and base_hs is not None else "-"])
    if any(r[0].startswith("dynamic") for r in rows):
        lines += ["**HellaSwag along training** (dip = base − the lowest export scored so far; base "
                  f"{fmt(base_hs)}).", ""]
        lines += table(["run"] + [name for _, name in EXPORTS] + ["dip"], rows)

    # --- 4. stage IV -----------------------------------------------------------------------------
    arms4 = [m for m in STAGE4 if any(k[0] == m for k in stage4)]
    if "sft" in arms4:
        sel, last = manifest["selected"], EXPORTS[-1][0]
        setting = lambda m: f"lr {sel['lr'][m]:g}" + ("" if m == "sft" else f", c {sel['c'][m]:g}")
        get4 = lambda m, seed, step: (fscored.get((m, seed)) or {}).get(step)
        seeds4 = sorted({seed for _, seed in stage4})
        lines += ["## 4. Stage IV: the pre-registered comparison at matched learning", "",
                  "Each arm at the setting the pre-registered rule takes from its stage III curve (the run with the "
                  "highest retention on the tuning tasks among those that learn at least L* − 0.5 = 49.9): "
                  + "; ".join(f"{m} at {setting(m)}" for m in arms4) + ". Seed 0 is that curve run; seeds 1 and 2 "
                  "were added on 2026-12-10. Primary outcome: held-out retention of the final models against SFT at "
                  "the same seed; the learning rows show how well the match held.", ""]
        lines += table(["run", "exports scored", "held-out tasks scored", "trained on"],
                       [[f"`{stage4[(m, seed)]}`", ", ".join(lab for st, lab in EXPORTS if get4(m, seed, st)) or "none",
                         "yes" if get4(m, seed, last) and get4(m, seed, last)["heldout"] is not None else "no",
                         trained_on(stage4[(m, seed)])] for m in arms4 for seed in seeds4 if (m, seed) in stage4])
        added = [(m, seed) for m in arms4 for seed in seeds4 if seed and (m, seed) in stage4]
        done = lambda step: [k for k in added if get4(*k, step)]
        # The final models always; while seeds 1-2 are still training, also their latest export.
        show = [last] + [st for st, _ in reversed(EXPORTS[:-1]) if len(done(st)) > len(done(last))][:1]
        for step in show:
            have = {m: [seed for seed in seeds4 if get4(m, seed, step)] for m in arms4}
            if not any(have.values()):
                continue
            keys = FINAL if step == last else EVERY
            lines += [f"**At {dict(EXPORTS)[step]} of training** (mean ± sd over the seeds scored, n in the header"
                      + ("" if step == last else "; the rule and the match are for final models") + ").", ""]
            lines += table([""] + [f"{m} (n={len(have[m])})" for m in arms4],
                           [[LABEL[k]] + [mean_sd([get4(m, seed, step)[k] for seed in have[m]
                                                   if get4(m, seed, step)[k] is not None], k) for m in arms4] for k in keys])
            rows = []
            for m in arms4[1:]:
                for k in (["heldout"] if step == last else []) + ["retention", "learning"]:
                    ok = [seed for seed in have[m] if seed in have["sft"] and get4(m, seed, step)[k] is not None
                          and get4("sft", seed, step)[k] is not None]
                    a, b = [get4(m, seed, step)[k] for seed in ok], [get4("sft", seed, step)[k] for seed in ok]
                    rows.append([f"{m} − sft", LABEL[k].strip("*"), ", ".join(map(str, ok)) or "-"] + paired(a, b, k))
            lines += ["Each anchored arm against SFT at the same seed: mean difference, each seed's, and a 95% t "
                      "interval over the seed pairs.", ""]
            lines += table(["", "score", "seeds", "difference", "by seed", "95% interval"], rows)
            if step != last:
                continue
            rows = []
            for m in arms4[1:]:
                for seed in have[m]:
                    a, b = get4(m, seed, step), get4("sft", seed, step)
                    if not b:
                        continue
                    cells, any_ci = [], False
                    for name in ("learning", "retention", "heldout"):
                        if a[name] is None or b[name] is None:
                            cells.append("-")
                            continue
                        ci = bootstrap(instances(a["model"]), COMPOSITES[name], None, other=instances(b["model"]))
                        any_ci |= ci is not None
                        cells.append(fmt(a[name] - b[name], sign=True)
                                     + ("" if ci is None else f" [{fmt(ci[0], sign=True)}, {fmt(ci[1], sign=True)}]"))
                    if any_ci:
                        rows.append([f"{m} − sft, seed {seed}"] + cells)
            if rows:
                lines += ["Within a seed, with a 95% paired bootstrap interval over instances (pairs whose "
                          "predictions are both in this checkout):", ""]
                lines += table(["", "learning", "retention", "held-out retention"], rows)

    (out / "addendum.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
