"""Export a model the way the trainer exports its runs (bf16 weights + tokenizer
with the training chat template) without training it.

    python scripts/export_model.py configs/models/olmo2_1b_base.yaml base-chat

Used for the step-0 reference of every trajectory: the base model with the tulu
chat template (checkpoints/base-chat/final), so the chat-format learning tasks
(IFEval, GSM8K::tulu) score the starting point exactly as they score the runs.
"""

import argparse
import datetime
import json

import torch

from ckallm.config import load_config
from ckallm.data.formats import FORMATS
from ckallm.models import (describe_spec, load_model_from_spec, load_tokenizer_from_spec, make_config_portable,
                           save_tokenizer)
from ckallm.paths import CHECKPOINTS, ROOT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", help="model spec (YAML, repo, or {path: ...})")
    p.add_argument("name", help="output: checkpoints/<name>/final")
    p.add_argument("--data", default="configs/data/tulu3_sft.yaml", help="data config whose chat template to install")
    args = p.parse_args()

    tokenizer = load_tokenizer_from_spec(args.model)
    FORMATS.build(load_config(ROOT / args.data)["format"]).setup(tokenizer, ROOT)
    model = load_model_from_spec(args.model, "float32")
    out = CHECKPOINTS / args.name / "final"
    model.config.use_cache = True
    model.to(torch.bfloat16).save_pretrained(out)
    make_config_portable(out)
    save_tokenizer(tokenizer, out, args.model)
    (out / "ckallm_run.json").write_text(json.dumps({
        "run_name": args.name, "steps": 0, "exported_from": describe_spec(args.model), "chat_template_from": args.data,
        "finished": datetime.datetime.now().isoformat(timespec="seconds")}, indent=1) + "\n")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
