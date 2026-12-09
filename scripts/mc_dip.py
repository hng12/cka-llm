"""Lost knowledge or a scoring bias? Plain SFT's multiple-choice scores (MMLU, ARC-C, HellaSwag)
dip in the first epoch and recover in the second, while the anchored runs never dip. From the
saved OLMES per-option log-likelihoods of every snapshot:

    python scripts/mc_dip.py [--out results/experiments/main/mc_dip.csv]

per model and task: the official accuracy; for the letter-choice tasks (MMLU, ARC-C) the mean
probability of the right letter, the share of the most-predicted letter, and the accuracy after
removing the model's letter prior (each option's log-likelihood minus that letter's mean over all
questions, as in contextual calibration); for HellaSwag the accuracy per token, per character and
against the ending's unconditional likelihood (PMI). Then, per run, whether the questions lost
between the 25% and 50% snapshots are the ones won back by 75%.
"""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OLMES = ROOT / "results/olmes"
STEPS = ["@3358", "@6717", "@10076", ""]
RUNS = ["main-sft-lr3e-05-s0", "main-sft-lr3e-05-s1", "main-sft-lr3e-05-s2", "main-sft-lr1.5e-05-s0",
        "main-sft-lr5e-06-s0", "main-sft-lr6e-05-s0", "main-cka_pt-lr3e-05-c3-s0", "main-cka_pt-lr3e-05-c1-s0",
        "main-cka-lr3e-05-c0.3-s0", "main-mse-lr3e-05-c0.3-s0"]


def load(model: str, task: str) -> dict | None:
    """doc key -> (option log-likelihoods, gold, extra) for one task."""
    if task == "mmlu":
        files = sorted((OLMES / model / "mmlu_mc__olmes_full").glob("task-*-predictions.jsonl"))
    elif task == "arc":
        files = [OLMES / model / "arc_challenge_mc__olmes_full/task-000-arc_challenge:mc-predictions.jsonl"]
    else:
        files = [OLMES / model / "hellaswag_rc__olmes_full/task-000-hellaswag-predictions.jsonl"]
    if not files or not all(f.exists() for f in files):
        return None
    out = {}
    for f in files:
        subject = f.name.split("-", 2)[2].split(":")[0]
        for line in open(f):
            r = json.loads(line)
            opts = r["model_output"]
            out[(subject, r["doc_id"])] = {
                "raw": np.array([o["sum_logits"] for o in opts]),
                "char": np.array([o["logits_per_char"] for o in opts]),
                "uncond": np.array([o["sum_logits"] - o["sum_logits_uncond"] for o in opts])
                if opts[0].get("sum_logits_uncond") is not None else None,
                "gold": r["metrics"]["correct_choice"], "subject": subject}
    return out


def letter_stats(docs: dict) -> dict:
    """Accuracy (macro over subjects, as scored), p(right letter), letter prior and debiased accuracy."""
    by_pos = defaultdict(list)
    for d in docs.values():
        for i, s in enumerate(d["raw"]):
            by_pos[i].append(s)
    prior = {i: float(np.mean(v)) for i, v in by_pos.items()}
    per_subject = defaultdict(lambda: {"acc": [], "deb": [], "p": []})
    picks = Counter()
    for d in docs.values():
        s = d["raw"]
        p = np.exp(s - s.max())
        p /= p.sum()
        pick = int(np.argmax(s))
        deb = int(np.argmax(s - np.array([prior[i] for i in range(len(s))])))
        picks[pick] += 1
        g = per_subject[d["subject"]]
        g["acc"].append(pick == d["gold"])
        g["deb"].append(deb == d["gold"])
        g["p"].append(p[d["gold"]])
    macro = lambda k: 100 * float(np.mean([np.mean(g[k]) for g in per_subject.values()]))
    n = sum(picks.values())
    return {"acc": macro("acc"), "acc_debiased": macro("deb"), "p_right": macro("p"),
            "top_letter_share": 100 * max(picks.values()) / n,
            "letter_prior_spread": max(prior.values()) - min(prior.values())}


def hellaswag_stats(docs: dict) -> dict:
    acc = lambda k: 100 * float(np.mean([int(np.argmax(d[k])) == d["gold"] for d in docs.values()]))
    return {"acc": acc("char"), "acc_per_token": acc("raw"), "acc_pmi": acc("uncond")}


def correct(docs: dict, task: str) -> dict:
    key = "char" if task == "hellaswag" else "raw"
    return {k: int(np.argmax(d[key])) == d["gold"] for k, d in docs.items()}


def summarize(model: str) -> tuple[list[dict], dict]:
    rows, right = [], {}
    for task in ("mmlu", "arc", "hellaswag"):
        docs = load(model, task)
        if docs is None:
            continue
        stats = hellaswag_stats(docs) if task == "hellaswag" else letter_stats(docs)
        rows.append({"model": model, "task": task, "n": len(docs), **stats})
        right[task] = correct(docs, task)
    return rows, right


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/experiments/main/mc_dip.csv")
    args = p.parse_args()
    models = ["base-chat"] + [r + s for r in RUNS for s in STEPS]
    with ProcessPoolExecutor(8) as ex:
        results = dict(zip(models, ex.map(summarize, models)))
    rows = [r for m in models for r in results[m][0]]
    out = ROOT / args.out
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k)
                                                if k in rows[0] else 99))
        w.writeheader()
        w.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    print(f"wrote {out.relative_to(ROOT)}")

    # Of the questions a run answers at 25% but not at 50%, how many does it answer again at 75%,
    # against questions it answers at neither (the base rate of coming right).
    print("\nlost 25%->50%: share answered again at 75% (vs. wrong at both: share right at 75%)")
    for run in RUNS:
        right = [results[run + s][1] for s in STEPS[:3]]
        cells = []
        for task in ("mmlu", "arc", "hellaswag"):
            if not all(task in r for r in right):
                continue
            a, b, c = (r[task] for r in right)
            lost = [k for k in a if a[k] and not b[k]]
            never = [k for k in a if not a[k] and not b[k]]
            gained = [k for k in a if not a[k] and b[k]]
            back = sum(c[k] for k in lost) / max(len(lost), 1)
            base = sum(c[k] for k in never) / max(len(never), 1)
            cells.append(f"{task} lost {len(lost)} (gained {len(gained)}): back {100 * back:.0f}% vs {100 * base:.0f}%")
        print(f"  {run[5:]:24s} " + " | ".join(cells))


if __name__ == "__main__":
    main()
