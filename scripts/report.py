"""Tables and plots for a staged experiment (or the pilot sweep), from the
trainer logs and the per-instance OLMES results.

    python scripts/report.py configs/experiments/cka_main.yaml    # -> results/experiments/main/
    python scripts/report.py configs/sweeps/lambda.yaml            # the pilot -> results/experiments/lam/

Writes report.md (stage tables), runs.csv (one row per exported model), and
plots/: lr_sensitivity, lambda_sensitivity, seed_variability,
learning_retention (benchmarks) and learning_retention_likelihood (held-out
SFT vs C4 cross-entropy, every trainer evaluation).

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
COLORS = {"sft": "#4d4d4d", "cka": "#1f77b4", "cka_mid": "#2ca02c", "mse": "#d62728", "cka_ema": "#9467bd"}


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
                             "stages": "+".join(r["stages"]), **{k: v for k, v in m.items() if k != "_inst"}})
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

    lines += selection_section(spec, runs, final, noise)
    done = sum(final[r["name"]] is not None for r in runs)
    lines += [f"{done}/{len(runs)} runs have a final model.", ""]
    (out / "report.md").write_text("\n".join(lines) + "\n")

    plot_all(out / "plots", runs, final, traj, base, noise)
    print("\n".join(lines))
    print(f"wrote {out.relative_to(ROOT)}/report.md, runs.csv, plots/")


def selection_section(spec, runs, final, noise) -> list[str]:
    """The manifest's pre-registered rules applied to the tuning sets: recommendations only;
    a person copies them into `selected:` (stages III-IV are never launched automatically)."""
    if "stages" not in spec:
        return []
    def val(r, k):
        m = final.get(r["name"])
        return None if m is None else m.get(k)
    out = ["## Selections (pre-registered rules on the tuning sets; recommendations)", ""]
    ref_lr = (spec.get("provisional") or {}).get("lr")
    lr_runs = [r for r in runs if "lr" in r["stages"]]
    sd = {m: {k: (noise.get(m, {}).get(k) or {}).get("sd") for k in ("learning", "retention")}
          for m in ("cka", "sft")}
    if lr_runs and ref_lr is not None:
        def at(method, lr, key):
            return next((val(r, key) for r in lr_runs if r["method"] == method and r["lr"] == lr), None)
        best, notes = ref_lr, []
        for lr in sorted({r["lr"] for r in lr_runs} - {ref_lr}):
            d = {(m, k): (None if at(m, lr, k) is None or at(m, ref_lr, k) is None else at(m, lr, k) - at(m, ref_lr, k))
                 for m in ("cka", "sft") for k in ("learning", "retention")}
            if any(v is None for v in d.values()) or any(sd[m][k] is None for m in sd for k in sd[m]):
                notes.append(f"lr {lr:g}: incomplete (needs stage I sd and every run's dev scores)")
                continue
            better = all(d[("cka", k)] > 2 * sd["cka"][k] for k in ("learning", "retention"))
            not_worse = all(d[("sft", k)] > -sd["sft"][k] for k in ("learning", "retention"))
            notes.append(f"lr {lr:g} vs {ref_lr:g}: CKA Δlearning {d[('cka', 'learning')]:+.2f}, Δretention "
                         f"{d[('cka', 'retention')]:+.2f} (2 sd: {2 * sd['cka']['learning']:.2f}, "
                         f"{2 * sd['cka']['retention']:.2f}); SFT Δ {d[('sft', 'learning')]:+.2f}, "
                         f"{d[('sft', 'retention')]:+.2f} -> {'switch' if better and not_worse else 'keep'}")
            if better and not_worse:
                best = lr
        out += [f"- **lr**: recommend `selected.lr: {best:g}`", *[f"  - {n}" for n in notes]]
    lam = [r for r in runs if "lambda" in r["stages"]]
    if lam:
        for method in sorted({r["method"] for r in lam}):
            sft = next((r for r in runs if r["method"] == "sft" and r["seed"] == 0 and r["lr"] == lam[0]["lr"]), None)
            if sft is None or val(sft, "learning") is None:
                out.append(f"- **c ({method})**: needs the SFT run at this learning rate")
                continue
            ok = []
            for r in sorted((r for r in lam if r["method"] == method), key=lambda r: r["c"]):
                dl = None if val(r, "learning") is None else val(r, "learning") - val(sft, "learning")
                dce = None if val(r, "sft_ce") is None or val(sft, "sft_ce") is None else \
                    val(r, "sft_ce") - val(sft, "sft_ce")
                if dl is not None and dce is not None and dl >= -1.0 and dce <= 0.02 and val(r, "retention") is not None:
                    ok.append((val(r, "retention"), r["c"]))
            out.append(f"- **c ({method})**: " + (f"recommend `{max(ok)[1]:g}` (dev retention {max(ok)[0]:.1f}); "
                                                  f"within the provisional limit: {sorted(c for _, c in ok)}" if ok
                                                  else "no c within the provisional limit yet"))
    out += ["", "Provisional limit (manifest `selection.c`): learning ≥ SFT − 1.0 point and held-out SFT CE "
            "≤ SFT + 0.02 nats; to be confirmed before stage III results are used.", ""]
    return out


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
    weighted = [r for r in runs if r["c"] is not None]
    if weighted:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, key in zip(axes, ("learning", "retention")):
            for method in sorted({r["method"] for r in weighted}):
                rs = sorted((r for r in weighted if r["method"] == method and r["seed"] == 0), key=lambda r: r["c"])
                pts = [(r["c"], get(r, key)) for r in rs if get(r, key) is not None]
                if pts:
                    ax.plot(*zip(*pts), "-o", color=COLORS.get(method), label=method)
            sft = [get(r, key) for r in runs if r["method"] == "sft" and get(r, key) is not None]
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
    lr_runs = [r for r in runs if "lr" in r["stages"]]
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
        fig.suptitle("Learning-rate sensitivity (one seed; error bars = stage I seed sd)")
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
