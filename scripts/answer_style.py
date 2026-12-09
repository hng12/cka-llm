"""Lost facts or answer style? NQ and TriviaQA score a generated answer by F1 against the
references, so an answer that has the right fact in a longer or differently worded form also
loses points. From the saved OLMES predictions of every evaluated model:

    python scripts/answer_style.py [--out results/experiments/main/answer_style.csv]

per model and task: the official F1 and exact match; `contains` (a reference answer appears in
the output, SQuAD normalisation, word-bounded); the output length in words; and, paired against
the base model on the same questions, `kept` (of the questions the base answers, the share the
model still answers) and `gained` (of those it does not, the share the model now answers).
"""

import argparse
import csv
import json
import re
import string
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLMES = ROOT / "results/olmes"
BASE = "base-chat"
TASKS = {"naturalqs": "naturalqs__olmes_full/task-000-naturalqs_open-predictions.jsonl",
         "triviaqa": "triviaqa__olmes_full/task-000-triviaqa-predictions.jsonl"}


def normalize(s: str) -> str:
    s = "".join(c for c in s.lower() if c not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def load(model: str, task: str) -> dict | None:
    path = OLMES / model / TASKS[task]
    if not path.exists():
        return None
    out = {}
    for line in open(path):
        r = json.loads(line)
        text = normalize(r["model_output"][0]["continuation"])
        refs = [normalize(a) for a in r["label"]] if isinstance(r["label"], list) else [normalize(r["label"])]
        padded = f" {text} "
        out[r["doc_id"]] = {"f1": float(r["metrics"]["f1"]), "em": float(r["metrics"]["exact_match"]),
                            "contains": any(a and f" {a} " in padded for a in refs),
                            "words": len(text.split())}
    return out


def summarize(model: str, base: dict) -> list[dict]:
    rows = []
    for task in TASKS:
        preds = load(model, task)
        if preds is None:
            continue
        n = len(preds)
        b = base[task]
        right = [d for d in preds if b[d]["contains"]]
        wrong = [d for d in preds if not b[d]["contains"]]
        rows.append({"model": model, "task": task, "n": n,
                     "f1": 100 * sum(p["f1"] for p in preds.values()) / n,
                     "em": 100 * sum(p["em"] for p in preds.values()) / n,
                     "contains": 100 * sum(p["contains"] for p in preds.values()) / n,
                     "words": sum(p["words"] for p in preds.values()) / n,
                     "long": 100 * sum(p["words"] > 5 for p in preds.values()) / n,
                     "kept": 100 * sum(preds[d]["contains"] for d in right) / max(len(right), 1),
                     "gained": 100 * sum(preds[d]["contains"] for d in wrong) / max(len(wrong), 1)})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/experiments/main/answer_style.csv")
    p.add_argument("--models", nargs="*", help="result directories under results/olmes "
                   "(default: the base model and every main-* model)")
    args = p.parse_args()
    models = args.models or [BASE] + sorted(d.name for d in OLMES.glob("main-*") if (d / TASKS["triviaqa"]).exists())
    base = {t: load(BASE, t) for t in TASKS}
    with ProcessPoolExecutor(4) as ex:
        rows = [r for rs in ex.map(summarize, models, [base] * len(models)) for r in rs]
    out = ROOT / args.out
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    print(f"wrote {out.relative_to(ROOT)} ({len(models)} models)")


if __name__ == "__main__":
    main()
