"""Measure losses between two models on a dataset, without training.

    python scripts/measure_losses.py --student sft --teacher base \\
        --data configs/data/tulu3_sft_smoke.yaml \\
        --losses configs/train/mse.yaml configs/train/cka.yaml configs/train/cka_mid.yaml \\
        --out results/calibration/sft_vs_base.json

Models are registry names (configs/models/registry.yaml), model YAMLs, or
checkpoint directories. Reports, on the data's validation split:
  * the cross-entropy of both models (assistant tokens, as in training);
  * each regulariser's per-unit value between them (before its weight), taken
    from the non-CE losses of the given train configs;
  * per-layer linear CKA between the two (the trainer's drift diagnostic).

Two uses: putting regularisers on a common scale (the weight at which a given
drift costs as much as the cross-entropy it buys; see configs/sweeps/), and
measuring how far a trained model has moved from its starting point.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from ckallm.config import load_config
from ckallm.data.batching import MicroBatchStream, PadCollator
from ckallm.data.pipeline import load_dataset
from ckallm.losses import build_losses, masked_linear_cka
from ckallm.models.specs import forward, load_model_from_spec, load_tokenizer_from_spec
from ckallm.paths import ROOT

REGISTRY = ROOT / "configs" / "models" / "registry.yaml"


def model_spec(arg: str):
    registry = yaml.safe_load(REGISTRY.read_text())
    if arg in registry:
        entry = registry[arg]
        return {"path": entry["path"]} if "path" in entry else {"repo": entry["repo"], "revision": entry["revision"]}
    if Path(arg).is_dir():
        return {"path": str(Path(arg).resolve())}
    return arg     # model YAML or hub repo id


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--student", required=True, help="model whose drift is measured (e.g. sft)")
    p.add_argument("--teacher", default="base", help="reference model (default: base)")
    p.add_argument("--data", default="configs/data/tulu3_sft_smoke.yaml")
    p.add_argument("--losses", nargs="+", default=[], help="train configs whose non-CE losses to measure")
    p.add_argument("--sequences", type=int, default=64, help="validation sequences to use")
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--out", help="write the results as JSON here")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    teacher_spec, student_spec = model_spec(args.teacher), model_spec(args.student)
    tokenizer = load_tokenizer_from_spec(teacher_spec)
    _, val, manifest = load_dataset(load_config(ROOT / args.data), tokenizer, build=False)
    models = {name: load_model_from_spec(spec, args.dtype).to(device).eval()
              for name, spec in (("student", student_spec), ("teacher", teacher_spec))}
    num_layers = models["student"].config.num_hidden_layers

    specs = [{"type": "ce", "name": "ce"}]
    for path in args.losses:
        reg = [s for s in load_config(ROOT / path)["losses"] if s["type"] != "ce"]
        for i, s in enumerate(reg):
            specs.append({**s, "name": Path(path).stem + (f"/{s['type']}" if len(reg) > 1 else "")})
    losses = build_losses(specs, num_layers=num_layers)

    stream = MicroBatchStream(val, args.micro, PadCollator(tokenizer.pad_token_id), seed=0)
    n_batches = min(max(1, args.sequences // args.micro), stream.batches_per_epoch)
    sums = {l.name: 0.0 for l in losses} | {"ce_teacher": 0.0}
    counts = dict.fromkeys(sums, 0.0)
    cka_sum, cka_n, tokens = torch.zeros(num_layers + 1), 0, 0
    with torch.no_grad():
        for b in range(n_batches):
            batch = {k: v.to(device) for k, v in next(stream).items()}
            s, t = forward(models["student"], batch, True), forward(models["teacher"], batch, True)
            for loss in losses:
                sums[loss.name] += float(loss(batch, s, t))
                counts[loss.name] += loss.count(batch)
            sums["ce_teacher"] += float(losses[0](batch, t, None))
            counts["ce_teacher"] += losses[0].count(batch)
            mask = batch["attention_mask"].bool()
            valid = mask.sum(1) >= 2
            cka_sum += torch.stack([masked_linear_cka(hs, ht, mask)[valid].sum()
                                    for hs, ht in zip(s.hidden_states, t.hidden_states)]).float().cpu()
            cka_n += int(valid.sum())
            tokens += int(mask.sum())
            print(f"batch {b + 1}/{n_batches} ({time.time() - t0:.0f}s)", flush=True)

    values = {k: sums[k] / max(counts[k], 1.0) for k in sums}
    ce_gain = values["ce_teacher"] - values["ce"]
    regs = {}
    for spec in specs[1:]:
        v = values[spec["name"]]
        # weight at which this drift would cost exactly the cross-entropy it buys
        regs[spec["name"]] = {"spec": spec, "value": v, "unit_weight": ce_gain / v if v > 0 else None}
    result = {
        "student": args.student, "teacher": args.teacher, "student_spec": student_spec, "teacher_spec": teacher_spec,
        "data": manifest["name"], "split": "val", "sequences": cka_n, "tokens": tokens,
        "ce": {"student": values["ce"], "teacher": values["ce_teacher"], "gain": ce_gain},
        "regularizers": regs, "cka_per_layer": (cka_sum / max(cka_n, 1)).tolist(),
        "device": str(device), "dtype": args.dtype, "seconds": round(time.time() - t0),
    }

    print(f"\n{args.student} vs {args.teacher} on {manifest['name']} val ({cka_n} sequences, {tokens} tokens)")
    print(f"CE  {args.teacher} {values['ce_teacher']:.4f}  {args.student} {values['ce']:.4f}  gain {ce_gain:.4f}")
    for name, r in regs.items():
        print(f"{name:12s} value {r['value']:.5f}   unit weight (cost = CE gain) {r['unit_weight']:.4g}")
    print("CKA per layer:", " ".join(f"{c:.3f}" for c in result["cka_per_layer"]))
    if args.out:
        out = ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1) + "\n")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
