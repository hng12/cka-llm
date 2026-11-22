"""Raw source -> selected subset -> tokenised rows -> train/val split on disk.

A data config (configs/data/*.yaml):

    name: tulu3_sft
    source: {type: hf, path: ..., revision: <commit>, split: train}
    select: {num_examples: 100000, seed: 0}     # optional
    format: {type: chat, chat_template: configs/chat_templates/tulu.jinja}
    max_length: 4096
    too_long: truncate                           # or drop
    val_examples: 2000                           # or "all": an evaluation-only dataset

The processed dataset is cached under data/processed/<name>-<fingerprint>/,
where the fingerprint covers the config, tokenizer and chat template, so any
change produces a new directory. manifest.json records what is inside.
"""

import datetime
import json
import os
from pathlib import Path

import datasets

from ckallm.config import fingerprint
from ckallm.data.formats import FORMATS, IGNORE
from ckallm.data.sources import SOURCES, select
from ckallm.paths import DATA, ROOT


def processed_dir(cfg: dict, tokenizer) -> Path:
    key = fingerprint({"cfg": cfg, "tokenizer": tokenizer.name_or_path, "vocab": len(tokenizer),
                       "template": tokenizer.chat_template})
    return DATA / "processed" / f"{cfg['name']}-{key}"


def build_dataset(cfg: dict, tokenizer, num_proc: int | None = None, root: Path = ROOT) -> Path:
    """Tokenise the dataset described by `cfg` (if not cached) and return its directory."""
    fmt = FORMATS.build(cfg["format"])
    fmt.setup(tokenizer, root)
    out = processed_dir(cfg, tokenizer)
    if (out / "manifest.json").exists():
        return out

    max_len, too_long = cfg.get("max_length", 4096), cfg.get("too_long", "truncate")
    if too_long not in ("truncate", "drop"):
        raise ValueError(f"too_long must be 'truncate' or 'drop', not {too_long!r}")
    raw = select(SOURCES.build(cfg["source"]), **cfg.get("select", {}))

    def encode(batch):
        rows = {"input_ids": [], "labels": [], "length": [], "n_labels": [], "truncated": []}
        for i in range(len(next(iter(batch.values())))):
            for r in fmt.encode({k: v[i] for k, v in batch.items()}, tokenizer, max_len):
                cut = len(r["input_ids"]) > max_len
                if cut and too_long == "drop":
                    continue
                ids, labels = r["input_ids"][:max_len], r["labels"][:max_len]
                n = sum(t != IGNORE for t in labels[1:])  # positions that are actually predicted
                if n == 0:
                    continue
                for k, v in zip(rows, (ids, labels, len(ids), n, cut)):
                    rows[k].append(v)
        return rows

    ds = raw.map(encode, batched=True, remove_columns=raw.column_names,
                 num_proc=num_proc or min(8, os.cpu_count() or 1), desc=f"tokenising {cfg['name']}")
    n_val = len(ds) if cfg.get("val_examples") == "all" else min(cfg.get("val_examples", 0), len(ds) // 10)
    splits = {"val": ds.select(range(n_val)),
              "train": ds.select(range(n_val, len(ds))) if n_val < len(ds) else ds.select([])}

    tmp = out.with_name(out.name + ".partial")
    for name, split in splits.items():
        if len(split):   # an empty split (evaluation-only data) can't be reloaded; load_dataset recreates it
            split.save_to_disk(str(tmp / name))
    stats = {name: {"examples": len(s), "tokens": int(sum(s["length"])),
                    "label_tokens": int(sum(s["n_labels"])),
                    "max_length": int(max(s["length"], default=0)),
                    "truncated": int(sum(s["truncated"]))} for name, s in splits.items()}
    manifest = {"name": cfg["name"], "config": cfg, "tokenizer": tokenizer.name_or_path,
                "raw_examples": len(raw), "rows": len(ds), "splits": stats,
                "created": datetime.datetime.now().isoformat(timespec="seconds")}
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    tmp.rename(out)
    return out


def load_dataset(cfg: dict, tokenizer, build: bool = True) -> tuple[datasets.Dataset, datasets.Dataset, dict]:
    """(train, val, manifest) for a data config, building it first if needed.

    Installs the format's chat template on `tokenizer` either way, so the
    tokenizer saved with a checkpoint matches the training data."""
    if build:
        out = build_dataset(cfg, tokenizer)
    else:
        FORMATS.build(cfg["format"]).setup(tokenizer, ROOT)
        out = processed_dir(cfg, tokenizer)
    if not (out / "manifest.json").exists():
        raise FileNotFoundError(f"{out} not built; run scripts/prepare_data.py first")
    train, val = (datasets.load_from_disk(str(out / s)) if (out / s).exists() else None for s in ("train", "val"))
    train = train if train is not None else val.select([])
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["dir"] = str(out.relative_to(ROOT) if out.is_relative_to(ROOT) else out)
    return train, val, manifest
