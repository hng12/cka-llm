"""Tokenise and cache a dataset described by a data config (CPU only).

    python scripts/prepare_data.py configs/data/tulu3_sft.yaml
    python scripts/prepare_data.py configs/data/tulu3_sft.yaml --set select.num_examples=100000

Output: data/processed/<name>-<fingerprint>/{train,val,manifest.json}. Training
finds it automatically when given the same data config and tokenizer.
"""

import argparse
import json

from ckallm.config import load_config
from ckallm.data import build_dataset
from ckallm.models import load_tokenizer_from_spec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config", help="data config (configs/data/*.yaml)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    p.add_argument("--tokenizer", default="configs/models/olmo2_1b_base.yaml", help="model spec for the tokenizer")
    p.add_argument("--num-proc", type=int, default=None)
    args = p.parse_args()

    cfg = load_config(args.config, args.set)
    out = build_dataset(cfg, load_tokenizer_from_spec(args.tokenizer), num_proc=args.num_proc)
    manifest = json.loads((out / "manifest.json").read_text())
    print(json.dumps({"dir": str(out), "raw_examples": manifest["raw_examples"], **manifest["splits"]}, indent=1))


if __name__ == "__main__":
    main()
