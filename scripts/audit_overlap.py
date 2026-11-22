"""Train/eval overlap audit: which benchmark instances share a 13-token span with
the SFT training data (the plan: audit overlap before claiming independent
retention). Two steps, in the two environments:

    source envs/olmes/activate.sh   # 1. every instance's text, exactly as OLMES builds it
    python scripts/audit_overlap.py dump --groups retention learning
    source env.sh                   # 2. 13-gram overlap with the tokenised training data
    python scripts/audit_overlap.py scan --data data/processed/tulu3_sft-ca0f30a15373

Step 1 writes data/eval/overlap/eval_texts.jsonl ({task, doc_id, text}; doc_id as in
the OLMES predictions). Step 2 tokenises each text with the OLMo 2 tokenizer, hashes
every 13-token window (the GPT-3 contamination unit), and checks them against every
13-token window of every training conversation (train and held-out splits). Writes
results/overlap/<data>.json: per task, the share of instances with any overlapping
window and with at least half their windows overlapping, plus the overlapping doc ids
(so retention can be re-scored on clean instances only).
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N = 13
TEXTS = ROOT / "data" / "eval" / "overlap" / "eval_texts.jsonl"


def dump(groups: list[str]) -> None:
    import yaml
    from oe_eval.configs.task_suites import TASK_SUITE_CONFIGS
    from oe_eval.configs.tasks import TASK_CONFIGS
    from oe_eval.run_eval import load_task

    cfg = yaml.safe_load((ROOT / "configs" / "benchmarks" / "olmes.yaml").read_text())
    aliases = []
    for g in groups:
        for s in cfg["groups"][g]:
            aliases += TASK_SUITE_CONFIGS[s]["tasks"] if s in TASK_SUITE_CONFIGS else [s]
    TEXTS.parent.mkdir(parents=True, exist_ok=True)
    with open(TEXTS, "w") as f:
        for alias in aliases:
            task = load_task(dict(TASK_CONFIGS[alias]))
            task.download()
            docs = task.get_eval_docs()
            for doc_id, doc in enumerate(docs):
                f.write(json.dumps({"task": alias, "doc_id": doc_id, "text": task.doc_to_text(doc)}) + "\n")
            print(f"{alias}: {len(docs)} instances", flush=True)
    print(f"wrote {TEXTS}")


def window_hashes(ids, n: int = N):
    """uint64 polynomial hash of every n-token window of a 1-D array."""
    import numpy as np
    ids = np.asarray(ids, dtype=np.uint64)
    if len(ids) < n:
        return np.zeros(0, dtype=np.uint64)
    p = np.uint64(1_000_003)
    h = np.zeros(len(ids) - n + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(n):
            h = h * p + ids[k:len(ids) - n + 1 + k]
    return h


def scan(data_dir: Path) -> None:
    import datasets
    import numpy as np
    from transformers import AutoTokenizer

    sys.path.insert(0, str(ROOT / "src"))
    from ckallm.models import load_tokenizer_from_spec
    tok = load_tokenizer_from_spec("configs/models/olmo2_1b_base.yaml")
    rows = [json.loads(line) for line in TEXTS.read_text().splitlines()]
    doc_hashes = [np.unique(window_hashes(tok(r["text"], add_special_tokens=False)["input_ids"])) for r in rows]
    all_eval = np.unique(np.concatenate([h for h in doc_hashes if len(h)]))
    print(f"{len(rows)} instances, {len(all_eval):,} distinct eval windows", flush=True)

    seen = np.zeros(len(all_eval), dtype=bool)
    for split in ("train", "val"):
        ds = datasets.load_from_disk(str(data_dir / split))
        table = ds.data.table.column("input_ids").combine_chunks()
        offsets = table.offsets.to_numpy()
        values = table.values.to_numpy()
        step = 20_000
        for start in range(0, len(offsets) - 1, step):
            end = min(start + step, len(offsets) - 1)
            lo, hi = offsets[start], offsets[end]
            h = window_hashes(values[lo:hi])
            # drop windows that cross a conversation boundary
            starts = np.arange(lo, hi - N + 1)
            row_end = np.repeat(offsets[start + 1:end + 1], np.diff(offsets[start:end + 1]))[:len(starts)]
            h = h[starts + N <= row_end]
            idx = np.searchsorted(all_eval, h)
            idx[idx == len(all_eval)] = 0
            seen[idx[all_eval[idx] == h]] = True
            if start // step % 10 == 0:
                print(f"{split}: {end:,}/{len(offsets) - 1:,} conversations", flush=True)

    overlapping = set(all_eval[seen].tolist())
    out = {"data": str(data_dir.relative_to(ROOT)), "n": N, "tasks": {}}
    for r, h in zip(rows, doc_hashes):
        t = out["tasks"].setdefault(r["task"], {"instances": 0, "checked": 0, "any": [], "half": []})
        t["instances"] += 1
        if len(h):
            t["checked"] += 1
            hits = sum(int(x) in overlapping for x in h.tolist())
            if hits:
                t["any"].append(r["doc_id"])
            if hits >= len(h) / 2:
                t["half"].append(r["doc_id"])
    for t in out["tasks"].values():
        t["share_any"] = len(t["any"]) / max(t["checked"], 1)
        t["share_half"] = len(t["half"]) / max(t["checked"], 1)
    dest = ROOT / "results" / "overlap" / f"{data_dir.name}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1) + "\n")
    for name, t in out["tasks"].items():
        print(f"{name:45s} {t['checked']:6d} checked  any {100 * t['share_any']:5.1f}%  half {100 * t['share_half']:5.1f}%")
    print(f"wrote {dest}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--groups", nargs="+", default=["retention", "learning"])
    s = sub.add_parser("scan")
    s.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "tulu3_sft-ca0f30a15373")
    args = p.parse_args()
    dump(args.groups) if args.cmd == "dump" else scan(args.data.resolve())


if __name__ == "__main__":
    main()
