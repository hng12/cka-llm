"""How large is the anchor term next to cross-entropy along a run? Per run: the weighted anchor
loss over CE (train_weighted/<anchor> / train/ce), averaged after step 1,000 and at a few steps,
with the anchor's weight and unweighted value there.

    python scripts/loss_ratio.py <run> [<run> ...] [--out results/calibration/cka_loss_ratio.json]

It is the quantity a dynamically balanced weight (weighting: ema_ratio) holds fixed, so it places
the fixed-weight runs on the same scale (configs/experiments/cka_main.yaml, stage `dynamic`).
Reads checkpoints/<run>/metrics.jsonl where the run is local, otherwise the run's W&B history
(the entity and project of configs/train/_base.yaml; needs a W&B login). Entries of other runs
already in the output file are kept.
"""

import argparse
import datetime
import json
import statistics

from ckallm.analysis import training_log
from ckallm.config import load_config
from ckallm.paths import CHECKPOINTS, ROOT

STEPS = [10, 20, 50, 100, 200, 500, 1000, 3358, 6717, 10076, 13430]
AFTER = 1000


def local_rows(run: str) -> list[dict]:
    return [r for r in training_log(CHECKPOINTS / run) if "train/ce" in r]


def wandb_rows(run: str) -> list[dict]:
    import wandb
    logger = next(spec for spec in load_config(ROOT / "configs/train/_base.yaml")["loggers"] if spec["type"] == "wandb")
    api = wandb.Api(timeout=60)
    found = [r for r in api.runs(f"{logger['entity']}/{logger['project']}", per_page=200)
             if r.id == run or r.id.rsplit("-", 1)[0] == run]   # ids are <run>-<config fingerprint>
    if len(found) != 1:
        raise SystemExit(f"{run}: {len(found)} W&B runs match")
    rows = []
    for row in found[0].scan_history(page_size=2000):
        if row.get("train/ce") is not None:
            rows.append({**row, "step": int(row["_step"])})
    return rows


def summarize(rows: list[dict]) -> dict | None:
    names = sorted({k[len("train_weighted/"):] for r in rows for k in r if k.startswith("train_weighted/")} - {"ce"})
    if len(names) != 1:
        return None   # no anchor, or more than one
    anchor = names[0]
    rows = [r for r in rows if r.get(f"train_weighted/{anchor}") is not None and r.get("train/ce")]
    if not rows:
        return None
    ratio = lambda r: r[f"train_weighted/{anchor}"] / r["train/ce"]
    late = [ratio(r) for r in rows if r["step"] > AFTER]
    at = {}
    for step in STEPS:
        r = min(rows, key=lambda r: abs(r["step"] - step))
        if abs(r["step"] - step) <= 10:
            at[str(step)] = {"step": r["step"], "ratio": ratio(r), "weight": r.get(f"weight/{anchor}"),
                             "loss": r.get(f"train/{anchor}"), "ce": r["train/ce"]}
    return {"anchor": anchor, "logged_steps": len(rows), "last_step": rows[-1]["step"],
            f"mean_ratio_after_{AFTER}": statistics.mean(late) if late else None, "at": at}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default="results/calibration/cka_loss_ratio.json")
    args = p.parse_args()
    out = ROOT / args.out
    data = json.loads(out.read_text()) if out.exists() else {"runs": {}}
    for run in args.runs:
        rows, source = local_rows(run), "metrics.jsonl"
        if not rows:
            rows, source = wandb_rows(run), "wandb"
        summary = summarize(rows)
        if summary is None:
            print(f"{run}: no single anchor term logged; skipped")
            continue
        data["runs"][run] = {"source": source, "read": datetime.datetime.now().isoformat(timespec="seconds"), **summary}
        mean = summary[f"mean_ratio_after_{AFTER}"]
        print(f"{run}: {summary['anchor']}, last step {summary['last_step']}, mean ratio after step {AFTER}: "
              + ("-" if mean is None else f"{mean:.4f}") + f" ({source})")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
