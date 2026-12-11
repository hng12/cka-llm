"""Tables and plots for a staged experiment (or the pilot sweep), from the
trainer logs and the per-instance OLMES results.

    python scripts/report.py configs/experiments/cka_main.yaml    # -> results/experiments/main/
    python scripts/report.py configs/sweeps/lambda.yaml            # the pilot -> results/experiments/lam/

Writes report.md (stage tables), runs.csv (one row per exported model), and
plots/: curves (each arm's learning-retention curve, stage III), drift_layers (per-layer
CKA to the base model, stage III), lr_sensitivity,
lambda_sensitivity, seed_variability, learning_retention (trajectories) and
learning_retention_likelihood (held-out SFT vs C4 cross-entropy, every trainer
evaluation).

Evaluation follows Ai2's practice (OLMo 2 dev vs held-out benchmarks, Tulu 3
development vs unseen suites): settings are chosen on every instance of the
tuning sets (learning = IFEval + GSM8K; retention = MMLU, ARC-C, HellaSwag, NQ;
held-out SFT and C4 cross-entropy); held-out retention (TriviaQA, AGIEval,
MMLU-Pro) is only reported. Values are in points (0-100) unless marked as nats.
Missing results show "-".
"""

import argparse
import csv
import datetime
import json
import math

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ckallm.analysis import at_step, bootstrap, composite, eval_rows, instances, seed_stats, task_score  # noqa: E402
from ckallm.experiments import all_runs  # noqa: E402
from ckallm.losses.base import resolve_layers  # noqa: E402
from ckallm.paths import CHECKPOINTS, RESULTS, ROOT  # noqa: E402
from ckallm.sweeps import expand  # noqa: E402

# Tuning sets (choosing lr and lambda): every instance. OLMo 2 development benchmarks for
# retention, Tulu 3 development tasks for learning.
RETENTION = ["mmlu:mc::olmes", "arc_challenge:mc::olmes", "hellaswag:rc::olmes", "naturalqs::olmes"]
LEARNING = ["ifeval::tulu", "gsm8k::tulu"]
# Reported only, never used for a choice: OLMo 2's held-out benchmarks (minus GSM8K, which the
# SFT data teaches). TriviaQA is scored at every snapshot; AGIEval and MMLU-Pro on final models.
HELDOUT = ["triviaqa::olmes", "agi_eval_english:1shot::olmes", "mmlu_pro:mc::none"]
BASE = "base-chat"          # the base model exported with the chat template (scripts/export_model.py)
COLORS = {"sft": "#2a78d6", "cka": "#eb6834", "cka_mid": "#1baf7a", "mse": "#eda100", "cka_ema": "#e87ba4",
          "cka_pt": "#7d5ad6", "replay": "#8c6d4f", "kl_pt": "#1f9fb4", "cka_dynamic": "#94145c"}
MARKERS = {"sft": "o", "cka": "s", "cka_mid": "^", "mse": "D", "cka_ema": "v", "cka_pt": "P", "replay": "X", "kl_pt": "*",
           "cka_dynamic": "h"}
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e4e4e4"
CURVE_STAGES = ("curve_sft", "curve_weight", "curve_lr")
EXTRA_STAGES = ("curve_pt", "curve_pt_lr", "curve_pt_hi", "replay_screen", "dynamic")   # arms shown against the curves, outside L* and the stage IV choice
MATCH_TOLERANCE = 0.5   # points of learning (~ the seed sd of learning, stage I)


def load_runs(spec_path: str) -> tuple[str, dict, list[dict]]:
    spec = yaml.safe_load((ROOT / spec_path).read_text())
    if "stages" in spec:
        runs = [{k: r[k] for k in ("name", "method", "lr", "c", "weight", "seed", "stages")}
                for r in all_runs(spec).values()]
        return spec["name"], spec, runs
    runs = []   # pilot sweep: one stage, relative weights on the loss-value scale
    for r in expand(spec, sorted(set(spec["seeds"]))):
        runs.append({"name": r["name"], "method": r["method"], "lr": r["cfg"]["optim"]["lr"],
                     "c": r["relative_weight"], "weight": r["cfg"]["losses"][-1].get("weight")
                     if r["relative_weight"] is not None else None, "seed": r["seed"], "stages": ["pilot"]})
    return spec["name"], spec, runs


def exports(name: str) -> list[tuple[int, str]]:
    """[(step, model name)] of a run's exported models, the final one last."""
    out = []
    for p in sorted((CHECKPOINTS / name / "snapshots").glob("step_*")):
        out.append((int(p.name.split("_")[1]), f"{name}@{int(p.name.split('_')[1])}"))
    final = CHECKPOINTS / name / "final" / "ckallm_run.json"
    if final.exists():
        out.append((json.loads(final.read_text())["steps"], name))
    return out


def model_metrics(model: str, run_dir, step: int | None) -> dict:
    inst = instances(model)
    m = {"model": model, "step": step}
    m["learning"] = composite(inst, LEARNING)
    m["retention"] = composite(inst, RETENTION)
    m["retention_heldout"] = composite(inst, HELDOUT)
    for t in LEARNING + RETENTION + HELDOUT:
        m[t] = task_score(inst, t)
    if run_dir is not None and step is not None:
        row = at_step(run_dir, step)
        m["sft_ce"] = row.get("val/train/ce")     # all 2,000 held-out SFT conversations
        m["c4_ce"] = row.get("val/c4/ce")         # all 1,981 C4 documents
        m["drift"] = row.get("drift/cka_mean")
        layers = sorted((int(k[len("drift/cka_layer"):]), v) for k, v in row.items() if k.startswith("drift/cka_layer"))
        if layers:   # 0 = embeddings, ..., L = final normed output
            m["_layers"] = [v for _, v in layers]
            m["drift_last"] = layers[-1][1]
    m["_inst"] = inst
    return m


def fmt(v, digits=1, sign=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}"


def ms(stats, digits=1):
    if not stats["n"]:
        return "-"
    return fmt(stats["mean"], digits) + ("" if stats["sd"] is None else f" ± {fmt(stats['sd'], digits)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("spec", help="experiment manifest (configs/experiments/*.yaml) or pilot sweep spec")
    p.add_argument("--out", help="default: results/experiments/<name>/")
    args = p.parse_args()
    name, spec, runs = load_runs(args.spec)
    out = ROOT / (args.out or f"results/experiments/{name}")
    (out / "plots").mkdir(parents=True, exist_ok=True)

    base = model_metrics(BASE, CHECKPOINTS / BASE, None)
    first = next((CHECKPOINTS / r["name"] for r in runs if eval_rows(CHECKPOINTS / r["name"])), None)
    if first is not None:   # the step-0 evaluation (or the earliest one) = the base model
        row0 = eval_rows(first)[0]
        if row0["step"] == 0:
            base["sft_ce"] = row0.get("val/train/ce")
            base["c4_ce"] = row0.get("val/c4/ce")
            base["drift"] = 1.0

    final, traj = {}, {}
    rows_csv = []
    for r in runs:
        run_dir = CHECKPOINTS / r["name"]
        points = []
        for step, model in exports(r["name"]):
            m = model_metrics(model, run_dir, step)
            points.append(m)
            rows_csv.append({**{k: r[k] for k in ("name", "method", "lr", "c", "weight", "seed")},
                             "stages": "+".join(r["stages"]), **{k: v for k, v in m.items() if not k.startswith("_")}})
        traj[r["name"]] = points
        final[r["name"]] = points[-1] if points and points[-1]["model"] == r["name"] else None

    with open(out / "runs.csv", "w", newline="") as f:
        keys = sorted({k for row in rows_csv for k in row}, key=lambda k: (k not in ("name", "method", "lr", "c"), k))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows_csv)

    def val(run, key):
        m = final.get(run["name"])
        return None if m is None else m.get(key)

    lines = [f"# Experiment `{name}`: learning vs retention", "",
             f"Generated {datetime.datetime.now():%Y-%m-%d %H:%M} from `{args.spec}`. All numbers are measured "
             "(our runs), on every instance. Benchmark scores in points; cross-entropies in nats. "
             f"Tuning sets (used to choose lr and λ): learning = mean({', '.join(LEARNING)}); retention = "
             f"mean({', '.join(RETENTION)}); held-out SFT and C4 CE. Held-out retention = "
             f"mean({', '.join(HELDOUT)}): reported only.", ""]

    def run_table(selected):
        cols = LEARNING + RETENTION + HELDOUT
        head = ("| run | arm | lr | c | λ | seed | learning | retention | held-out ret. | "
                + " | ".join(t.split(":")[0].replace("_english", "") for t in cols) + " | SFT CE | C4 CE | drift |")
        t = [head, "|" + "---|" * (head.count("|") - 1)]
        t.append(f"| base | - | - | - | - | - | {fmt(base['learning'])} | {fmt(base['retention'])} | "
                 f"{fmt(base['retention_heldout'])} | " + " | ".join(fmt(base.get(x)) for x in cols)
                 + f" | {fmt(base.get('sft_ce'), 3)} | {fmt(base.get('c4_ce'), 3)} | 1 |")
        for r in selected:
            m = final.get(r["name"]) or {}
            t.append(f"| {r['name']} | {r['method']} | {r['lr']:g} | {fmt(r['c'], 2) if r['c'] is not None else '-'} | "
                     f"{r['weight'] if r['weight'] is not None else '-'} | {r['seed']} | "
                     f"{fmt(m.get('learning'))} | {fmt(m.get('retention'))} | {fmt(m.get('retention_heldout'))} | "
                     + " | ".join(fmt(m.get(x)) for x in cols)
                     + f" | {fmt(m.get('sft_ce'), 3)} | {fmt(m.get('c4_ce'), 3)} | {fmt(m.get('drift'), 4)} |")
        return t

    stages = list(spec.get("stages", {"pilot": {}}))
    noise = {}
    for stage in stages:
        sel = [r for r in runs if stage in r["stages"]]
        if not sel:
            continue
        lines += [f"## Stage `{stage}` (final models)", ""] + run_table(sel) + [""]
        if stage == "noise_floor":
            lines += ["Seed variability (mean ± sample sd over seeds):", "",
                      "| arm | seeds | learning | retention | IFEval | SFT CE | C4 CE | drift |", "|---|---|---|---|---|---|---|---|"]
            for method in sorted({r["method"] for r in sel}):
                rs = [r for r in sel if r["method"] == method]
                stats = {k: seed_stats([val(r, k) for r in rs]) for k in
                         ("learning", "retention", "ifeval::tulu", "sft_ce", "c4_ce", "drift")}
                noise[method] = stats
                lines.append(f"| {method} | {','.join(str(r['seed']) for r in rs)} | {ms(stats['learning'])} | "
                             f"{ms(stats['retention'])} | {ms(stats['ifeval::tulu'])} | "
                             f"{ms(stats['sft_ce'], 4)} | {ms(stats['c4_ce'], 4)} | {ms(stats['drift'], 4)} |")
            lines.append("")
        if stage == "final":
            lines += ["### Mean ± sd over seeds; paired difference from plain SFT at the same seed (held-out retention "
                      "is the primary reported outcome)", "",
                      "| arm | learning | retention | held-out ret. | Δlearning vs SFT | Δheld-out ret. vs SFT | "
                      "per-seed held-out ret. |", "|---|---|---|---|---|---|---|"]
            sft = {r["seed"]: r for r in sel if r["method"] == "sft"}
            for method in sorted({r["method"] for r in sel}):
                rs = sorted((r for r in sel if r["method"] == method), key=lambda r: r["seed"])
                def paired(key):
                    return [None if r["seed"] not in sft or val(r, key) is None or val(sft[r["seed"]], key) is None
                            else val(r, key) - val(sft[r["seed"]], key) for r in rs]
                lines.append(f"| {method} | {ms(seed_stats([val(r, 'learning') for r in rs]))} | "
                             f"{ms(seed_stats([val(r, 'retention') for r in rs]))} | "
                             f"{ms(seed_stats([val(r, 'retention_heldout') for r in rs]))} | "
                             f"{ms(seed_stats(paired('learning'))) if method != 'sft' else '-'} | "
                             f"{ms(seed_stats(paired('retention_heldout'))) if method != 'sft' else '-'} | "
                             f"{', '.join(fmt(val(r, 'retention_heldout')) for r in rs)} |")
            lines += ["", "Evaluation-sampling 95% intervals (paired bootstrap over instances, "
                      "difference from SFT at the same seed):", "",
                      "| run | Δlearning [95% CI] | Δheld-out retention [95% CI] |", "|---|---|---|"]
            for r in sel:
                if r["method"] == "sft" or final.get(r["name"]) is None or r["seed"] not in sft or final.get(sft[r["seed"]]["name"]) is None:
                    continue
                a, b = final[r["name"]]["_inst"], final[sft[r["seed"]]["name"]]["_inst"]
                ci_l, ci_r = bootstrap(a, LEARNING, None, b), bootstrap(a, HELDOUT, None, b)
                dl = (val(r, "learning") or 0) - (val(sft[r["seed"]], "learning") or 0)
                drr = (val(r, "retention_heldout") or 0) - (val(sft[r["seed"]], "retention_heldout") or 0)
                lines.append(f"| {r['name']} | {fmt(dl, 1, True)} [{fmt(ci_l[0], 1, True) if ci_l else '-'}, "
                             f"{fmt(ci_l[1], 1, True) if ci_l else '-'}] | {fmt(drr, 1, True)} "
                             f"[{fmt(ci_r[0], 1, True) if ci_r else '-'}, {fmt(ci_r[1], 1, True) if ci_r else '-'}] |")
            lines.append("")

    curve_lines, curves = curve_section(spec, runs, final) if "stages" in spec else ([], None)
    lines += curve_lines
    drift_runs = [r for r in runs if r["seed"] == 0 and any(st in CURVE_STAGES + EXTRA_STAGES for st in r["stages"])
                  and (final.get(r["name"]) or {}).get("_layers")]
    lines += drift_section(spec, drift_runs, final)
    done = sum(final[r["name"]] is not None for r in runs)
    lines += [f"{done}/{len(runs)} runs have a final model.", ""]
    (out / "report.md").write_text("\n".join(lines) + "\n")

    plot_all(out / "plots", runs, final, traj, base, noise)
    if curves is not None and any(curves[0].values()):
        plot_curves(out / "plots", curves, final, base)
    if drift_runs:
        plot_drift(out / "plots", drift_runs, final)
    print("\n".join(lines))
    print(f"wrote {out.relative_to(ROOT)}/report.md, runs.csv, plots/")


def frontier(points):
    """[(learning, retention, run)] -> the points no other point beats on both, by learning."""
    out, best = [], -math.inf
    for p in sorted(points, key=lambda p: (-p[0], -p[1])):   # most learning first
        if p[1] > best:
            out.append(p)
            best = p[1]
    return out[::-1]


def interpolate(front, level):
    """Value on a frontier [(learning, value, run)] at a learning level: linear between the
    neighbouring frontier runs; None outside the frontier's learning range."""
    if len(front) == 1:
        return front[0][1] if math.isclose(front[0][0], level) else None
    for (x0, y0, _), (x1, y1, _) in zip(front, front[1:]):
        if x0 <= level <= x1:
            return y0 + (y1 - y0) * (level - x0) / (x1 - x0) if x1 > x0 else max(y0, y1)
    return None


def curve_section(spec, runs, final):
    """Stage III: each arm's learning-retention curve at seed 0, the matched learning level L*
    and the pre-registered stage IV choice (manifest `selection`). Recommendations only: a
    person copies them into `selected:` (stage IV is never launched automatically)."""
    curve = [r for r in runs if r["seed"] == 0 and any(st in CURVE_STAGES for st in r["stages"])]
    if not curve:
        return [], None
    order = list(spec["methods"])
    arms = sorted({r["method"] for r in curve}, key=order.index)

    def get(r, key):
        m = final.get(r["name"])
        return None if m is None else m.get(key)

    pts = {m: [(get(r, "learning"), get(r, "retention"), r) for r in curve if r["method"] == m
               and get(r, "learning") is not None and get(r, "retention") is not None] for m in arms}
    planned = {m: sum(r["method"] == m for r in curve) for m in arms}
    complete = all(len(pts[m]) == planned[m] for m in arms)
    fronts = {m: frontier(pts[m]) for m in arms}
    lstar = min(max(p[0] for p in pts[m]) for m in arms) if all(pts[m] for m in arms) else None

    lines = ["## Curves (stage III): learning vs retention per arm", "",
             "Each arm's runs at seed 0 (final models), tuning sets. A run is on the arm's frontier when no "
             "other run of the same arm has both more learning and more retention. One arm beats another "
             "when its frontier retains more at the same learning. Seed sd (stage I): learning ≤ 0.5, "
             "retention ≤ 0.2 points, so single-run differences below ~0.5 point are noise.", "",
             f"Runs with results: " + ", ".join(f"{m} {len(pts[m])}/{planned[m]}" for m in arms)
             + ("" if complete else " (incomplete: everything below is provisional)"), "",
             "| arm | lr | c | λ | learning | retention | held-out ret. | frontier |", "|---|---|---|---|---|---|---|---|"]
    extra = {}
    for r in runs:
        if r["seed"] == 0 and any(st in EXTRA_STAGES for st in r["stages"]) \
                and get(r, "learning") is not None and get(r, "retention") is not None:
            extra.setdefault(r["method"], []).append((get(r, "learning"), get(r, "retention"), r))
    for m in arms:
        on = {id(p[2]) for p in fronts[m]}
        for l, ret, r in sorted(pts[m], key=lambda p: p[0]):
            lines.append(f"| {m} | {r['lr']:g} | {fmt(r['c'], 2) if r['c'] is not None else '-'} | "
                         f"{r['weight'] if r['weight'] is not None else '-'} | {fmt(l)} | {fmt(ret)} | "
                         f"{fmt(get(r, 'retention_heldout'))} | {'✓' if id(r) in on else ''} |")
    for m, points in extra.items():
        for l, ret, r in sorted(points, key=lambda p: p[0]):
            lines.append(f"| {m} (extra) | {r['lr']:g} | {fmt(r['c'], 2)} | {r['weight']} | {fmt(l)} | "
                         f"{fmt(ret)} | {fmt(get(r, 'retention_heldout'))} | - |")
    if extra:
        lines += ["", "Extra arms (" + ", ".join(sorted(extra)) + ") are shown against the curves but are not part "
                  "of L* or the stage IV choice."]
    lines.append("")
    if lstar is None:
        return lines, (pts, fronts, None, extra)

    lines += [f"**Matched learning level L\\* = {lstar:.1f}**: the highest learning score every arm reaches "
              f"(the lowest of the arms' best learning scores).", "",
              "Retention read off each frontier (linear between neighbouring frontier runs; - outside an "
              "arm's range), and the difference from SFT:", "",
              "| learning level | " + " | ".join(arms) + " | " + " | ".join(f"{m} − SFT" for m in arms if m != "sft")
              + " |", "|" + "---|" * (1 + len(arms) + len(arms) - 1)]
    for key, label in (("retention", "retention (tuning)"), ("retention_heldout", "held-out retention")):
        for k in range(4):
            level = lstar - k
            vals = {m: interpolate([(l, get(r, key) if key != "retention" else ret, r) for l, ret, r in fronts[m]
                                    if (get(r, key) if key != "retention" else ret) is not None], level)
                    for m in arms}
            sft = vals.get("sft")
            lines.append(f"| {label} at {level:.1f}{' (L*)' if k == 0 else ''} | "
                         + " | ".join(fmt(vals[m]) for m in arms) + " | "
                         + " | ".join(fmt(None if vals[m] is None or sft is None else vals[m] - sft, 1, True)
                                      for m in arms if m != "sft") + " |")
    lines += ["", f"### Stage IV choice (pre-registered: highest retention among an arm's runs with learning "
              f"≥ L* − {MATCH_TOLERANCE})", ""]
    for m in arms:
        cands = [(ret, l, r) for l, ret, r in pts[m] if l >= lstar - MATCH_TOLERANCE]
        if not cands:
            lines.append(f"- **{m}**: no run within {MATCH_TOLERANCE} of L*")
            continue
        ret, l, r = max(cands, key=lambda c: (c[0], c[1]))
        lines.append(f"- **{m}**: `selected.lr.{m}: {r['lr']:g}`"
                     + (f", `selected.c.{m}: {r['c']:g}`" if r["c"] is not None else "")
                     + f" (learning {l:.1f}, retention {ret:.1f})")
    lines += ["", "Recommendations only" + ("" if complete else ", and provisional until every curve run "
              "has a final model") + ": stage IV starts once they are copied into `selected:`.", ""]
    return lines, (pts, fronts, lstar, extra)


def plot_curves(out, curves, final, base):
    """Each arm's curve: every run (hollow = off the frontier), the frontier joined, base and L*;
    extra arms' runs as separate points."""
    pts, fronts, lstar, extra = curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
    for ax, key, title in ((axes[0], "retention", "Retention, tuning sets (used to choose)"),
                           (axes[1], "retention_heldout", "Retention, held-out sets (reported only)")):
        for m, points in pts.items():
            on = {id(p[2]) for p in fronts[m]}
            xy = [(l, final[r["name"]].get(key), id(r) in on) for l, _, r in points
                  if final[r["name"]].get(key) is not None]
            front = sorted((x, y) for x, y, f in xy if f)
            if len(front) > 1:
                ax.plot(*zip(*front), "-", color=COLORS[m], lw=1.5, zorder=2)
            for x, y, f in xy:
                ax.scatter(x, y, s=46, marker=MARKERS[m], zorder=3, linewidths=1.5,
                           facecolor=COLORS[m] if f else "white", edgecolor=COLORS[m])
            if xy:
                ax.scatter([], [], s=46, marker=MARKERS[m], color=COLORS[m], label=m)
        for m, points in extra.items():
            xy = [(l, final[r["name"]].get(key)) for l, _, r in points if final[r["name"]].get(key) is not None]
            if xy:
                ax.scatter(*zip(*xy), s=70, marker=MARKERS[m], color=COLORS[m], zorder=4, label=f"{m} (extra)")
        if base.get(key) is not None:   # a reference line: the base model learns far less (off the left edge)
            ax.axhline(base[key], color=INK, ls=":", lw=1, zorder=1)
            ax.text(1.0, base[key], f"base model ({base[key]:.1f}) ", transform=ax.get_yaxis_transform(),
                    color=INK, fontsize=8, ha="right", va="bottom")
        if lstar is not None:
            ax.axvline(lstar, color=MUTED, ls="--", lw=1, zorder=1)
            ax.text(lstar, 0.02, " L* (matched learning)", transform=ax.get_xaxis_transform(),
                    color=MUTED, fontsize=8, ha="left", va="bottom")
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("learning: IFEval + GSM8K (points)", color=INK)
        ax.set_ylabel("retention (points)", color=INK)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=MUTED)
    axes[0].legend(frameon=False, loc="lower left", fontsize=9)
    fig.suptitle("Learning vs retention per arm (seed 0, final models; filled = on the arm's frontier)",
                 color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=150)
    plt.close(fig)


def drift_section(spec, runs, final):
    """Per-layer representation drift of the final models: the trainer's diagnostic, linear CKA to the
    base model on the held-out SFT conversations (per sequence, averaged; 1 = unchanged)."""
    if not runs:
        return []
    order = list(spec["methods"])
    num_layers = len(final[runs[0]["name"]]["_layers"]) - 1
    mid = resolve_layers("mid", num_layers)
    lines = ["## Per-layer drift (stage III, seed 0, final models)", "",
             "Linear CKA between each layer's hidden states and the base model's on the held-out SFT "
             "conversations (1 = unchanged; per sequence, averaged), from the trainer's last evaluation. "
             f"Layer 0 = embeddings, {num_layers} = the final normed output; the middle third "
             f"({mid[0]}-{mid[-1]}) is what CKA-mid anchors. Plot: plots/drift_layers.png.", "",
             "| arm | lr | c | last layer | middle third | mean | learning | retention | held-out ret. |",
             "|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for r in sorted(runs, key=lambda r: (order.index(r["method"]), r["lr"], r["c"] or 0)):
        m = final[r["name"]]
        last, middle, mean = m["_layers"][-1], float(np.mean([m["_layers"][i] for i in mid])), m.get("drift")
        rows.append((last, middle, mean, m.get("retention"), m.get("retention_heldout")))
        lines.append(f"| {r['method']} | {r['lr']:g} | {fmt(r['c'], 2) if r['c'] is not None else '-'} | "
                     f"{fmt(last, 3)} | {fmt(middle, 3)} | {fmt(mean, 3)} | {fmt(m.get('learning'))} | "
                     f"{fmt(m.get('retention'))} | {fmt(m.get('retention_heldout'))} |")
    most = sum(int(np.argmin(final[r["name"]]["_layers"])) == num_layers for r in runs)

    def corr(i, j):
        xy = [(row[i], row[j]) for row in rows if row[i] is not None and row[j] is not None]
        return fmt(float(np.corrcoef(*zip(*xy))[0, 1]), 2) if len(xy) > 2 else "-"
    lines += ["", f"The last layer drifts the most in {most} of {len(runs)} runs. Correlation across these runs "
              "(Pearson r) with retention / held-out retention: "
              + "; ".join(f"{label} {corr(i, 3)} / {corr(i, 4)}"
                          for i, label in ((0, "last layer"), (1, "middle third"), (2, "mean"))) + ".", ""]
    return lines


def plot_drift(out, runs, final):
    """Per-layer CKA to the base model, one panel per anchored arm (its weight grid at the grid's lr,
    darker = larger c, the same shade for the same c in every panel; SFT at that lr dashed), and
    last-layer CKA against held-out retention for every run."""
    grid = [r for r in runs if "curve_weight" in r["stages"]]
    arms = [m for m in COLORS if m != "sft" and any(r["method"] == m for r in grid)]
    grid_lr = grid[0]["lr"] if grid else None
    sft = next((r for r in runs if r["method"] == "sft" and grid_lr is not None and math.isclose(r["lr"], grid_lr)), None)
    cs = sorted({r["c"] for r in grid})

    def shade(color, c):   # the arm's colour mixed with white: 0.35 (smallest c) .. 1 (largest)
        t = 0.35 + 0.65 * (cs.index(c) / max(1, len(cs) - 1))
        return tuple(1 - t * (1 - np.array(matplotlib.colors.to_rgb(color))))

    fig, axes = plt.subplots(1, len(arms) + 1, figsize=(4.2 * (len(arms) + 1), 4.4))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, arms):
        for r in sorted((r for r in grid if r["method"] == m), key=lambda r: r["c"]):
            lay = final[r["name"]]["_layers"]
            ax.plot(range(len(lay)), lay, "-", color=shade(COLORS[m], r["c"]), lw=2, label=f"c = {r['c']:g}")
        if sft is not None:
            lay = final[sft["name"]]["_layers"]
            ax.plot(range(len(lay)), lay, "--", color=COLORS["sft"], lw=1.5, label="SFT")
        ax.set_title(f"{m} (lr {grid_lr:g})", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("layer (0 = embeddings, last = final output)", color=INK)
        ax.set_xticks(range(0, len(lay), 2))
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    low = min(ax.get_ylim()[0] for ax in axes[:-1])   # one scale for the per-layer panels
    for ax in axes[:-1]:
        ax.set_ylim(low, 1.005)
    axes[0].set_ylabel("CKA to the base model (1 = unchanged)", color=INK)
    ax = axes[-1]
    for m in COLORS:
        xy = [(final[r["name"]]["_layers"][-1], final[r["name"]].get("retention_heldout")) for r in runs
              if r["method"] == m and final[r["name"]].get("retention_heldout") is not None]
        if xy:
            ax.scatter(*zip(*xy), s=46, marker=MARKERS[m], color=COLORS[m], label=m, zorder=3)
    ax.set_title("Last-layer drift vs held-out retention", color=INK, fontsize=11, loc="left")
    ax.set_xlabel("last-layer CKA to the base model", color=INK)
    ax.set_ylabel("held-out retention (points)", color=INK)
    ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=MUTED)
    fig.suptitle("Representation drift from the base model (stage III, seed 0, final models)", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "drift_layers.png", dpi=150)
    plt.close(fig)


def plot_all(out, runs, final, traj, base, noise):
    def get(r, k):
        m = final.get(r["name"])
        return None if m is None else m.get(k)

    # learning-retention: every exported model, trajectories joined, base as the origin
    for key_x, key_y, fname, xlabel, ylabel in [
            ("learning", "retention", "learning_retention", "learning (tuning sets, points)", "retention (tuning sets, points)")]:
        fig, ax = plt.subplots(figsize=(7, 5))
        for r in runs:
            pts = [(m.get(key_x), m.get(key_y)) for m in traj[r["name"]]]
            pts = [(x, y) for x, y in pts if x is not None and y is not None]
            if base.get(key_x) is not None and base.get(key_y) is not None:
                pts = [(base[key_x], base[key_y])] + pts
            if len(pts) > 1:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, "-o", color=COLORS.get(r["method"], "k"), alpha=0.6, ms=3,
                        label=r["method"])
        if base.get(key_x) is not None:
            ax.plot(base[key_x], base[key_y], "k*", ms=12, label="base")
        handles, labels = ax.get_legend_handles_labels()
        uniq = dict(zip(labels, handles))
        ax.legend(uniq.values(), uniq.keys(), frameon=False)
        ax.set(xlabel=xlabel, ylabel=ylabel, title="Learning vs retention (snapshots every 0.5 epoch)")
        fig.tight_layout()
        fig.savefig(out / f"{fname}.png", dpi=150)
        plt.close(fig)

    # likelihood view: every trainer evaluation
    fig, ax = plt.subplots(figsize=(7, 5))
    for r in runs:
        rows = eval_rows(CHECKPOINTS / r["name"])
        pts = [(row.get("val/train/ce"), row.get("val/c4/ce")) for row in rows]
        pts = [(x, y) for x, y in pts if x is not None and y is not None]
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, "-", color=COLORS.get(r["method"], "k"), alpha=0.6, label=r["method"])
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(dict(zip(labels, handles)).values(), dict(zip(labels, handles)).keys(), frameon=False)
    ax.invert_xaxis()
    ax.set(xlabel="held-out SFT cross-entropy (nats; right = learned more)",
           ylabel="C4 cross-entropy (nats; lower = retained more)", title="Likelihood trajectories")
    fig.tight_layout()
    fig.savefig(out / "learning_retention_likelihood.png", dpi=150)
    plt.close(fig)

    # lambda sensitivity: per arm, dev learning and retention against c, SFT as a band
    grid = [r for r in runs if "curve_weight" in r["stages"]]
    grid_lr = grid[0]["lr"] if grid else None      # the weight grid's learning rate (None: the pilot)

    def at_grid_lr(r):
        return grid_lr is None or math.isclose(r["lr"], grid_lr)

    weighted = [r for r in runs if r["c"] is not None and at_grid_lr(r)]
    if weighted:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, key in zip(axes, ("learning", "retention")):
            for method in sorted({r["method"] for r in weighted}):
                rs = sorted((r for r in weighted if r["method"] == method and r["seed"] == 0), key=lambda r: r["c"])
                pts = [(r["c"], get(r, key)) for r in rs if get(r, key) is not None]
                if pts:
                    ax.plot(*zip(*pts), "-o", color=COLORS.get(method), label=method)
            sft = [get(r, key) for r in runs if r["method"] == "sft" and at_grid_lr(r) and get(r, key) is not None]
            if sft:
                mu = float(np.mean(sft))
                sd = (noise.get("sft", {}).get(key) or {}).get("sd") or 0.0
                ax.axhspan(mu - sd, mu + sd, color=COLORS["sft"], alpha=0.15)
                ax.axhline(mu, color=COLORS["sft"], ls="--", label="SFT (± seed sd)")
            ax.set_xscale("log")
            ax.set(xlabel="relative weight c (λ / λ_ref)", ylabel=key.replace("_", " ") + " (points)")
            ax.legend(frameon=False)
        fig.suptitle("Regulariser strength")
        fig.tight_layout()
        fig.savefig(out / "lambda_sensitivity.png", dpi=150)
        plt.close(fig)

    # learning-rate sensitivity
    lr_runs = [r for r in runs if r["seed"] == 0 and (r["c"] is None or math.isclose(r["c"], 0.3))
               and any(st in ("lr", "noise_floor", *CURVE_STAGES) for st in r["stages"])]
    if lr_runs:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, key in zip(axes, ("learning", "retention")):
            for method in sorted({r["method"] for r in lr_runs}):
                rs = sorted((r for r in lr_runs if r["method"] == method), key=lambda r: r["lr"])
                pts = [(r["lr"], get(r, key)) for r in rs if get(r, key) is not None]
                if pts:
                    ax.plot(*zip(*pts), "-o", color=COLORS.get(method), label=method)
                sd = (noise.get(method, {}).get(key) or {}).get("sd")
                if sd and pts:
                    ax.errorbar([x for x, _ in pts], [y for _, y in pts], yerr=sd, fmt="none",
                                color=COLORS.get(method), capsize=3, alpha=0.6)
            ax.set_xscale("log")
            ax.set(xlabel="peak learning rate", ylabel=key.replace("_", " ") + " (points; bars: seed sd)")
            ax.legend(frameon=False)
        fig.suptitle("Learning-rate sensitivity (seed 0; anchored arms at c = 0.3; error bars = stage I seed sd)")
        fig.tight_layout()
        fig.savefig(out / "lr_sensitivity.png", dpi=150)
        plt.close(fig)

    # seed variability: per-seed values for each arm with several seeds
    multi = {}
    for r in runs:
        multi.setdefault((r["method"], r["lr"], r["c"]), []).append(r)
    multi = {k: v for k, v in multi.items() if len(v) > 1}
    if multi:
        keys = ["learning", "retention", "sft_ce", "c4_ce"]
        fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 4))
        for ax, key in zip(axes, keys):
            for i, ((method, lr, c), rs) in enumerate(sorted(multi.items(), key=lambda kv: str(kv[0]))):
                ys = [get(r, key) for r in rs if get(r, key) is not None]
                ax.scatter([i] * len(ys), ys, color=COLORS.get(method), zorder=3)
                if ys:
                    ax.hlines(np.mean(ys), i - 0.25, i + 0.25, color=COLORS.get(method))
            ax.set_xticks(range(len(multi)), [f"{m}\nc={c:g}" if c is not None else m
                                              for (m, lr, c) in sorted(multi, key=str)], fontsize=8)
            ax.set(title=key.replace("_", " "))
        fig.suptitle("Seed variability (each point a seed; line = mean)")
        fig.tight_layout()
        fig.savefig(out / "seed_variability.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
