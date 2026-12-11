"""The mid-run dip and recovery of plain SFT's general-text scores, and the repetition
experiment that asks what causes the recovery (configs/experiments/dip.yaml).

    python scripts/dip_report.py      # -> results/experiments/dip/{report.md,runs.csv,plots/dip.png}

Part 1, the observation, is read from the committed main-experiment tables
(results/experiments/main/runs.csv, and mc_dip.csv for the letter-bias-corrected accuracies), so
it needs no checkpoints. Part 2 is the experiment: every evaluated export of sft_new (new data
throughout) and sft_rep (the data repeat from step 3,358), from results/olmes/dip-*/ and
checkpoints/dip-*/metrics.jsonl, with paired bootstrap intervals over instances (2,000 resamples)
wherever the per-instance predictions are present. It reports whatever is evaluated so far:
rerun it as snapshots finish. `--runs new=<run> rep=<run>` compares two other runs the same way.

For the letter-bias-corrected accuracies of the two arms, first run

    python scripts/mc_dip.py --runs dip-sft_new-lr3e-05-s0 dip-sft_rep-lr3e-05-s0 \
        --out results/experiments/dip/mc_dip.csv

and the report adds them from that file.
"""

import argparse
import csv
import datetime
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ckallm.analysis import at_step, bootstrap, instances, training_log  # noqa: E402
from ckallm.benchmarks.olmes import OLMES_RESULTS, full_scores  # noqa: E402
from ckallm.experiments import all_runs, load_manifest  # noqa: E402
from ckallm.paths import CHECKPOINTS, RESULTS, ROOT  # noqa: E402

HS, ARC, MMLU, NQ, TQA = ("hellaswag:rc::olmes", "arc_challenge:mc::olmes", "mmlu:mc::olmes",
                          "naturalqs::olmes", "triviaqa::olmes")
IFEVAL, GSM = "ifeval::tulu", "gsm8k::tulu"
RETENTION, LEARNING = [MMLU, ARC, HS, NQ], [IFEVAL, GSM]   # the main experiment's composites
TASKS = [HS, ARC, MMLU, NQ, TQA, GSM, IFEVAL]
LABEL = {HS: "HellaSwag", ARC: "ARC-C", MMLU: "MMLU", NQ: "NQ", TQA: "TriviaQA", GSM: "GSM8K", IFEVAL: "IFEval",
         "retention": "retention", "learning": "learning", "sft_ce": "SFT CE", "c4_ce": "C4 CE", "drift": "drift"}
QUARTERS = [3358, 6717, 10076, 13434]   # the main runs' exports: 25, 50, 75, 100% of 13,434 steps
MANIFEST = "configs/experiments/dip.yaml"
MIDPOINT = 3358                         # where sft_rep's data start repeating
COLORS = {"new": "#2a78d6", "rep": "#eb6834"}
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e4e4e4"


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fmt(v, digits=1, sign=False):
    return "-" if v is None else (f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}")


def digits(key):
    return 3 if key in ("sft_ce", "c4_ce", "drift") else 1


def mean(values):
    values = list(values)
    return None if not values or any(v is None for v in values) else statistics.mean(values)


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def scores_of(model: str) -> dict:
    """Primary scores (points) of a model's tasks scored on every instance, plus the composites."""
    s = {k: v["score"] for k, v in full_scores(model).items()}
    out = {t: s.get(t) for t in TASKS}
    out["retention"], out["learning"] = mean(out[t] for t in RETENTION), mean(out[t] for t in LEARNING)
    return out


# --- part 1: the observation in the main experiment --------------------------------------------

def main_runs() -> dict:
    """{run: {method, lr, c, seed, steps: {step: {metric: value}}}} from the committed table."""
    runs = {}
    with open(RESULTS / "experiments" / "main" / "runs.csv") as f:
        for r in csv.DictReader(f):
            run = runs.setdefault(r["name"], {"method": r["method"], "lr": float(r["lr"]), "c": num(r["c"]),
                                              "seed": int(r["seed"]), "steps": {}})
            run["steps"][int(r["step"])] = {k: num(r[k]) for k in TASKS + ["retention", "learning", "sft_ce", "c4_ce"]}
    return runs


def observation(runs: dict, base: dict) -> list[str]:
    complete = {n: r for n, r in runs.items() if all(r["steps"].get(s, {}).get(HS) is not None for s in QUARTERS)}
    at = lambda r, k: [r["steps"][s][k] for s in QUARTERS]
    lines = ["## 1. The observation (main experiment)", "",
             f"From `results/experiments/main/runs.csv`: {len(complete)} runs with all four exports scored "
             "(25, 50, 75 and 100% of 13,434 steps; the data repeat from 50% on, and the learning rate falls "
             "linearly to zero).", ""]

    seeds = [r for r in complete.values() if r["method"] == "sft" and abs(r["lr"] - 3e-5) < 1e-12]
    lines += [f"**Plain SFT at lr 3e-5, mean ± sd of {len(seeds)} seeds.**", ""]
    rows = []
    for k in [HS, ARC, MMLU, NQ, TQA, "retention", GSM, IFEVAL, "learning", "sft_ce", "c4_ce"]:
        cells = []
        for s in QUARTERS:
            vals = [r["steps"][s][k] for r in seeds if r["steps"][s][k] is not None]
            cells.append("-" if not vals else fmt(statistics.mean(vals), digits(k))
                         + (f" ± {fmt(statistics.stdev(vals), digits(k))}" if len(vals) > 1 else ""))
        rows.append([LABEL[k], fmt(base.get(k), digits(k))] + cells)
    lines += table(["", "base", "25%", "50%", "75%", "100%"], rows)

    lines += ["**By peak learning rate (plain SFT, seed 0).** Dip = base − lowest export; rebound = final − lowest.", ""]
    rows = []
    for r in sorted((r for r in complete.values() if r["method"] == "sft" and r["seed"] == 0), key=lambda r: r["lr"]):
        h, t = at(r, HS), at(r, TQA)
        rows.append([f"{r['lr']:g}"] + [fmt(v) for v in h] + [fmt(base[HS] - min(h)), fmt(h[-1] - min(h), sign=True)]
                    + [fmt(v) for v in t])
    lines += table(["lr", "HS 25%", "50%", "75%", "100%", "dip", "rebound", "TriviaQA 25%", "50%", "75%", "100%"], rows)

    lines += [f"**Change from one export to the next, all {len(complete)} runs** (mean; runs in which it rose).", ""]
    rows = []
    for k in [HS, ARC, MMLU, "retention", NQ, TQA, GSM, IFEVAL, "sft_ce", "c4_ce"]:
        cells = []
        for a, b in zip(QUARTERS, QUARTERS[1:]):
            d = [r["steps"][b][k] - r["steps"][a][k] for r in complete.values()
                 if r["steps"][a][k] is not None and r["steps"][b][k] is not None]
            cells.append(f"{fmt(statistics.mean(d), 2 if digits(k) == 1 else 3, sign=True)} ({sum(x > 0 for x in d)}/{len(d)})"
                         if d else "-")
        rows.append([LABEL[k]] + cells)
    lines += table(["", "25→50%", "50→75%", "75→100%"], rows)

    lines += ["**With an anchor (lr 3e-5, seed 0; each arm at c = 0.3 and c = 3).**", ""]
    rows = []
    picked = [r for r in complete.values() if r["seed"] == 0 and abs(r["lr"] - 3e-5) < 1e-12
              and (r["method"] == "sft" or r["c"] in (0.3, 3.0))]
    for r in sorted(picked, key=lambda r: (r["method"] != "sft", r["method"], r["c"] or 0)):
        h = at(r, HS)
        rows.append([r["method"] + ("" if r["c"] is None else f" c {r['c']:g}")] + [fmt(v) for v in h]
                    + [fmt(base[HS] - min(h)), fmt(r["steps"][QUARTERS[-1]]["learning"])])
    lines += table(["arm", "HS 25%", "50%", "75%", "100%", "dip", "final learning"], rows)

    mc = RESULTS / "experiments" / "main" / "mc_dip.csv"
    if mc.exists():
        with open(mc) as f:
            by = {(r["model"], r["task"]): r for r in csv.DictReader(f)}
        names = sorted(n for n, r in runs.items() if r["method"] == "sft" and abs(r["lr"] - 3e-5) < 1e-12)
        names = [n for n in names if all((n + s, "hellaswag") in by for s in ("@3358", "@6717", "@10076", ""))]
        if names:
            lines += [f"**Scoring artefact or not** (`scripts/mc_dip.py`; plain SFT at lr 3e-5, mean of {len(names)} seeds). "
                      "Debiased = accuracy after removing the model's letter prior; PMI = against the ending's "
                      "unconditional likelihood.", ""]
            rows = []
            for task, keys in (("mmlu", ["acc", "acc_debiased", "top_letter_share"]),
                               ("arc", ["acc", "acc_debiased", "top_letter_share"]),
                               ("hellaswag", ["acc", "acc_pmi", "acc_per_token"])):
                for k in keys:
                    cells = [fmt(statistics.mean(float(by[(n + s, task)][k]) for n in names))
                             for s in ("@3358", "@6717", "@10076", "")]
                    rows.append([f"{task} {k}", fmt(num(by[("base-chat", task)][k]))] + cells)
            lines += table(["", "base", "25%", "50%", "75%", "100%"], rows)
    return lines


# --- part 2: the repetition experiment ----------------------------------------------------------

def evaluated(run: str, final_step: int) -> list[tuple[int, str]]:
    """[(step, model)] of a run's exports that have any OLMES result, the final model last."""
    out = sorted((int(p.name.split("@")[1]), p.name) for p in OLMES_RESULTS.glob(f"{run}@*") if p.is_dir())
    return out + ([(final_step, run)] if (OLMES_RESULTS / run).is_dir() else [])


def trajectory(run: str, final_step: int) -> list[dict]:
    log = [r for r in training_log(CHECKPOINTS / run) if "lr" in r]
    rows = []
    for step, model in evaluated(run, final_step):
        m = {"run": run, "model": model, "step": step, **scores_of(model)}
        ev = at_step(CHECKPOINTS / run, step)
        if ev.get("step") == step:   # the trainer evaluates at every export
            m.update(sft_ce=ev.get("val/train/ce"), c4_ce=ev.get("val/c4/ce"), drift=ev.get("drift/cka_mean"))
        m["lr"] = next((r["lr"] for r in reversed(log) if r["step"] <= step), None)
        rows.append(m)
    return rows


def interval(model_a: str, model_b: str, task: str):
    """95% paired-bootstrap interval of task(a) - task(b), or None without predictions."""
    return bootstrap(instances(model_a), [task], None, other=instances(model_b))


def change(model_late: str, model_early: str) -> dict:
    """Per-instance score changes late - early, shaped like instances() so bootstrap() can pair them."""
    late, early = instances(model_late), instances(model_early)
    return {a: {"instances": {d: v - early[a]["instances"][d] for d, v in late[a]["instances"].items()
                              if d in early[a]["instances"]}} for a in late if a in early}


def with_ci(value, ci):
    return fmt(value, sign=True) + ("" if ci is None else f" [{fmt(ci[0], sign=True)}, {fmt(ci[1], sign=True)}]")


def aligned(new: dict, rep: dict) -> list[tuple]:
    """(label, new-arm entry, repeating-arm entry) per export. The arms' snapshot grids differ by one step at
    some exports (each arm rounds its own epoch length), so two exports one step apart share a row."""
    rows, used = [], set()
    for s in sorted(set(new) | set(rep)):
        if s in used:
            continue
        a, b, label = new.get(s), rep.get(s), f"{s:,}"
        if a is None and s + 1 in new and s + 1 not in rep:
            a, label = new[s + 1], f"{s:,}-{s + 1:,}"
            used.add(s + 1)
        elif b is None and s + 1 in rep and s + 1 not in new:
            b, label = rep[s + 1], f"{s:,}-{s + 1:,}"
            used.add(s + 1)
        rows.append((label, a, b))
    return rows


def near(entries: dict, step: int):
    """An arm's export at this step, or the one a step away (see aligned)."""
    return entries.get(step) or entries.get(step + 1) or entries.get(step - 1)


def experiment(arms: dict, traj: dict, final_step: int) -> list[str]:
    new, rep = traj["new"], traj["rep"]
    lines = ["## 2. The repetition experiment", "",
             f"`{arms['new']}`: the full mixture once, new data at every step. `{arms['rep']}`: a random half twice, "
             f"repeating from step {MIDPOINT:,}. Same learning rate at every step, {final_step:,} steps, lr 3e-5, seed 0. "
             "Pre-specified readings (`configs/experiments/dip.yaml`): only the repeating arm rebounds after the "
             "midpoint = repetition; both rebound = the schedule; neither = something else.", ""]
    if not new and not rep:
        return lines + ["No export has been evaluated yet.", ""]
    by = {arm: {m["step"]: m for m in rows} for arm, rows in traj.items()}
    lines += [f"Evaluated so far: {len(new)} exports of the new-data arm, {len(rep)} of the repeating arm "
              f"(of 16 each).", ""]

    lines += ["**HellaSwag by step** (difference = repeating − new, with a 95% paired bootstrap interval over instances).", ""]
    rows = []
    for label, a, b in aligned(by["new"], by["rep"]):
        diff = None if not a or not b or a[HS] is None or b[HS] is None else b[HS] - a[HS]
        ci = interval(b["model"], a["model"], HS) if diff is not None else None
        lr = next((m["lr"] for m in (a, b) if m and m.get("lr") is not None), None)
        rows.append([label, "-" if lr is None else f"{lr:.2e}", fmt(a and a[HS]), fmt(b and b[HS]),
                     "-" if diff is None else with_ci(diff, ci)])
    lines += table(["step", "lr", "new data", "repeating", "difference"], rows)

    for arm, title in (("new", "New data throughout"), ("rep", "Repeating from the midpoint")):
        keys = [HS, ARC, MMLU, NQ, TQA, "retention", GSM, IFEVAL, "sft_ce", "c4_ce", "drift"]
        lines += [f"**{title}** (`{arms[arm]}`).", ""]
        lines += table(["step"] + [LABEL[k] for k in keys],
                       [[f"{m['step']:,}"] + [fmt(m.get(k), digits(k)) for k in keys] for m in traj[arm]])

    mid = {arm: by[arm].get(MIDPOINT) for arm in by}
    last = {arm: traj[arm][-1] if traj[arm] and traj[arm][-1]["step"] > MIDPOINT else None for arm in by}
    if all(mid.values()) and all(last.values()):
        end = min(last["new"]["step"], last["rep"]["step"])
        late = {arm: near(by[arm], end) for arm in by}
        if all(late.values()):
            lines += [f"**Change from the midpoint (step {MIDPOINT:,}) to step {end:,}** "
                      "(95% paired bootstrap intervals; the last column is the difference between the arms' changes).", ""]
            rows = []
            for k in [HS, ARC, MMLU, NQ, TQA, GSM, IFEVAL]:
                cells, ok = [], True
                for arm in ("new", "rep"):
                    a, b = late[arm].get(k), mid[arm].get(k)
                    ok = ok and a is not None and b is not None
                    cells.append("-" if a is None or b is None else
                                 with_ci(a - b, interval(late[arm]["model"], mid[arm]["model"], k)))
                if ok:
                    did = (late["rep"][k] - mid["rep"][k]) - (late["new"][k] - mid["new"][k])
                    ci = bootstrap(change(late["rep"]["model"], mid["rep"]["model"]), [k], None,
                                   other=change(late["new"]["model"], mid["new"]["model"]))
                    cells.append(with_ci(did, ci))
                else:
                    cells.append("-")
                rows.append([LABEL[k]] + cells)
            lines += table(["", "new data", "repeating", "repeating − new"], rows)
            # The pre-specified reading, from HellaSwag (the primary signal): an arm rebounds when the 95%
            # interval of its change from the midpoint lies above zero.
            ci = {arm: interval(late[arm]["model"], mid[arm]["model"], HS) for arm in ("new", "rep")}
            gap = interval(mid["rep"]["model"], mid["new"]["model"], HS)
            if all(ci.values()) and gap:
                up = {arm: ci[arm][0] > 0 for arm in ci}
                verdict = ("only the repeating arm rebounds: repetition" if up["rep"] and not up["new"] else
                           "both arms rebound: the schedule" if up["rep"] and up["new"] else
                           "neither arm rebounds: something else" if not up["rep"] else
                           "only the new-data arm rebounds: none of the pre-specified readings")
                lines += [f"**Reading{'' if end == final_step else f' so far (to step {end:,})'}: {verdict}.** At the "
                          f"midpoint the arms {'match' if gap[0] <= 0 <= gap[1] else 'differ'} on HellaSwag (repeating − "
                          f"new {with_ci(mid['rep'][HS] - mid['new'][HS], gap)}); from there the new-data arm changes by "
                          f"{with_ci(late['new'][HS] - mid['new'][HS], ci['new'])} and the repeating arm by "
                          f"{with_ci(late['rep'][HS] - mid['rep'][HS], ci['rep'])}.", ""]
    return lines


def debiased(traj: dict, out) -> list[str]:
    """The arms' accuracies with the scoring biases removed, from scripts/mc_dip.py's table if it was made."""
    path = out / "mc_dip.csv"
    if not path.exists():
        return []
    with open(path) as f:
        by = {(r["model"], r["task"]): r for r in csv.DictReader(f)}
    cols = [("mmlu", "acc_debiased", "MMLU debiased"), ("arc", "acc_debiased", "ARC-C debiased"),
            ("hellaswag", "acc_pmi", "HellaSwag PMI"), ("mmlu", "top_letter_share", "MMLU top letter")]
    model = {arm: {m["step"]: m["model"] for m in rows} for arm, rows in traj.items()}
    rows = []
    for label, a, b in aligned(model["new"], model["rep"]):
        cells = [fmt(num(by[(m, task)][key])) if (m, task) in by else "-" for task, key, _ in cols for m in (a, b)]
        if any(c != "-" for c in cells):
            rows.append([label] + cells)
    if not rows:
        return []
    base = [fmt(num(by[("base-chat", task)][key])) if ("base-chat", task) in by else "-" for task, key, _ in cols
            for _ in ("new", "rep")]
    return (["**With the scoring biases removed** (`scripts/mc_dip.py`): accuracy after removing the model's letter "
             "prior, HellaSwag against the ending's unconditional likelihood, and the share of the most-picked "
             "letter. Each pair of columns is new data, then repeating.", ""]
            + table(["step"] + [f"{title} ({arm})" for _, _, title in cols for arm in ("new", "rep")],
                    ([["base"] + base] if any(c != "-" for c in base) else []) + rows))


def plot(runs: dict, base: dict, traj: dict, final_step: int, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    ax = axes[0]
    sft = sorted((r for r in runs.values() if r["method"] == "sft" and r["seed"] == 0
                  and all(r["steps"].get(s, {}).get(HS) is not None for s in QUARTERS)), key=lambda r: r["lr"])
    shades = plt.get_cmap("Blues")
    for i, r in enumerate(sft):
        color = shades(0.35 + 0.6 * i / max(len(sft) - 1, 1))
        ax.plot([0, 25, 50, 75, 100], [base[HS]] + [r["steps"][s][HS] for s in QUARTERS], marker="o", ms=3.5,
                lw=1.6, color=color, label=f"{r['lr']:g}")
    ax.axvline(50, color=MUTED, lw=0.8, ls="--")
    ax.set_title("Main runs: plain SFT by peak learning rate", fontsize=10, color=INK)
    ax.set_xlabel("training done (%); the data repeat from 50%")
    ax.set_ylabel("HellaSwag accuracy (%)")
    ax.legend(title="lr", fontsize=7.5, title_fontsize=8, frameon=False, ncol=2)
    ax = axes[1]
    names = {"new": "new data throughout", "rep": f"data repeat from step {MIDPOINT:,}"}
    for arm in ("new", "rep"):
        pts = [(m["step"], m[HS]) for m in traj[arm] if m[HS] is not None]
        ax.plot([0] + [p[0] for p in pts], [base[HS]] + [p[1] for p in pts], marker="o", ms=3.5, lw=1.8,
                color=COLORS[arm], label=names[arm])
    ax.axvline(MIDPOINT, color=MUTED, lw=0.8, ls="--")
    ax.set_title("Repetition experiment: same schedule, new or repeated data", fontsize=10, color=INK)
    ax.set_xlabel(f"optimizer step (of {final_step:,})")
    ax.set_xlim(-0.03 * final_step, 1.03 * final_step)
    ax.legend(fontsize=8, frameon=False)
    for ax in axes:
        ax.grid(color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs=2, metavar="ARM=RUN", help="compare other runs: new=<run> rep=<run>")
    p.add_argument("--steps", type=int, help="final step of --runs (default: the manifest's planned_steps)")
    p.add_argument("--out", help="default: results/experiments/dip/")
    args = p.parse_args()
    manifest = load_manifest(MANIFEST)
    arms = {r["method"][len("sft_"):]: name for name, r in all_runs(manifest).items()}
    if args.runs:
        arms = dict(a.split("=", 1) for a in args.runs)
    final_step = args.steps or manifest["planned_steps"]
    out = ROOT / (args.out or "results/experiments/dip")
    (out / "plots").mkdir(parents=True, exist_ok=True)

    base, runs = scores_of("base-chat"), main_runs()
    traj = {arm: trajectory(arms[arm], final_step) for arm in ("new", "rep")}
    row0 = next((r for arm in arms.values() for r in training_log(CHECKPOINTS / arm)
                 if r.get("step") == 0 and "val/train/ce" in r), None)
    if row0:   # the trainer's step-0 evaluation is the base model
        base.update(sft_ce=row0.get("val/train/ce"), c4_ce=row0.get("val/c4/ce"))

    rows = [m for arm in ("new", "rep") for m in traj[arm]]
    with open(out / "runs.csv", "w", newline="") as f:
        keys = ["run", "model", "step", "lr"] + TASKS + ["retention", "learning", "sft_ce", "c4_ce", "drift"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    plot(runs, base, traj, final_step, out / "plots" / "dip.png")

    lines = ["# The mid-run dip and recovery, and the repetition experiment", "",
             f"Generated {datetime.datetime.now().isoformat(timespec='minutes')} by `scripts/dip_report.py`. "
             "Scores are OLMES primary scores on every instance, in points; CE is cross-entropy in nats per token. "
             "Plot: `plots/dip.png`.", ""]
    lines += observation(runs, base) + experiment(arms, traj, final_step) + debiased(traj, out)
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
