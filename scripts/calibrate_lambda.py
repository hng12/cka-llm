"""Reference regulariser weights from gradient norms (experimental plan, Stage III).

    python scripts/calibrate_lambda.py --student lam-sft-s0 \\
        --configs configs/train/cka.yaml configs/train/cka_mid.yaml configs/train/mse.yaml \\
        --out results/calibration/grad_ratio_lam-sft-s0.json

For each regulariser R (the non-CE losses of the given train configs), on
training batches of the given data (a regulariser on another stream, e.g.
cka_pt's C4 anchor, on that stream's batches), with the student = an already-adapted
checkpoint and the teacher = each config's teacher (frozen base by default):

    lambda_ref(R) = median over steps of ||grad L_CE|| / ||grad L_R||

Each gradient is that of a full optimizer step (global_size sequences; every
loss normalised exactly as in training), on the same parameter subset for
every R (default: all transformer blocks). At lambda = lambda_ref the
regulariser's gradient is as large as the cross-entropy's at this point of
training; the sweep grid is relative to it. Do not calibrate at the starting
point: there student == teacher and every anchor's gradient is exactly zero
(--student base checks exactly that).

Students: a registry name, a training run ("run" or "run@step"), or a directory.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from ckallm.benchmarks.olmes import checkpoint_dir
from ckallm.config import load_config, resolve_ref
from ckallm.data.batching import MicroBatchStream, PadCollator
from ckallm.data.pipeline import load_dataset
from ckallm.losses import build_losses
from ckallm.models import TEACHERS
from ckallm.models.specs import forward, load_model_from_spec, load_tokenizer_from_spec
from ckallm.paths import ROOT
from ckallm.training.gradients import GradAccumulator, subset_params
from ckallm.training.repro import environment, seed_everything

from measure_losses import model_spec   # noqa: E402  (scripts/ is on sys.path when run as a script)


def student_spec(arg: str):
    path = checkpoint_dir(arg)
    if (path / "config.json").exists():
        return {"path": str(path)}
    return model_spec(arg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--student", required=True, help="adapted model to measure at (e.g. an SFT run)")
    p.add_argument("--configs", nargs="+", required=True, help="train configs whose regularisers to calibrate")
    p.add_argument("--data", default="configs/data/tulu3_sft.yaml", help="training data (its train split)")
    p.add_argument("--steps", type=int, default=8, help="optimizer steps (batches of global_size) to measure")
    p.add_argument("--subset", default="blocks", help="parameter subset (ckallm/training/gradients.py)")
    p.add_argument("--seed", type=int, default=0, help="data-order seed of the measured batches")
    p.add_argument("--skip-steps", type=int, default=0, help="start this many steps into the data order")
    p.add_argument("--micro", type=int, help="sequences per micro-batch (default: the config's); the "
                   "step gradient is the same for any split, so smaller GPUs can use a smaller one")
    p.add_argument("--out")
    args = p.parse_args()

    base = load_config(ROOT / args.configs[0])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = base.get("tf32", True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    seed_everything({"seed": args.seed})
    t0 = time.time()
    mcfg = base["model"]
    tokenizer = load_tokenizer_from_spec(mcfg["init"])
    train, _, manifest = load_dataset(load_config(ROOT / args.data), tokenizer, build=False)

    spec = student_spec(args.student)
    model = load_model_from_spec(spec, mcfg["dtype"], mcfg["attn_implementation"])
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = model.to(device).train()
    num_layers = model.config.num_hidden_layers

    # One teacher per distinct teacher config (frozen base for cka / cka_mid / mse).
    specs, teachers, teacher_of = [{"type": "ce", "name": "ce"}], {}, {"ce": None}
    for path in args.configs:
        cfg = load_config(ROOT / path)
        tcfg = cfg.get("teacher") or {"type": "frozen"}
        if tcfg["type"] == "frozen" and "dtype" not in tcfg:
            tcfg = {**tcfg, "dtype": mcfg["dtype"]}
        key = json.dumps(tcfg, sort_keys=True)
        if key not in teachers:
            # An EMA teacher starts as the student's starting point: the base model.
            init = load_model_from_spec(mcfg["init"], mcfg["dtype"], mcfg["attn_implementation"]).to(device)
            teachers[key] = TEACHERS.build(tcfg, student=init, student_spec=mcfg["init"], device=device,
                                           attn_implementation=mcfg["attn_implementation"])
        for s in cfg["losses"]:
            if s["type"] != "ce" or s.get("stream", "train") != "train":   # all but the SFT cross-entropy
                name = Path(path).stem
                specs.append({**s, "name": name})
                teacher_of[name] = key
    losses = build_losses(specs, num_layers=num_layers)
    for loss in losses:
        if not loss.needs_teacher:   # e.g. replay's cross-entropy on the anchor stream
            teacher_of[loss.name] = None

    # Each loss draws from its own stream, as in training: "train" is --data, any other stream
    # (e.g. cka_pt's "anchor") the config's data.<stream>; seeded like the trainer's (train first).
    # The trainer loads other streams before the train data installs its chat template (part of
    # the processed-data fingerprint), so they are found with a fresh tokenizer here too.
    data, data_names = {"train": train}, {"train": manifest["name"]}
    for path in args.configs:
        for name, ref in load_config(ROOT / path)["data"].items():
            if name not in data and ref and any(l.stream == name for l in losses):
                ds, _, m = load_dataset(resolve_ref(ref, ROOT), load_tokenizer_from_spec(mcfg["init"]), build=False)
                data[name], data_names[name] = ds, m["name"]

    b = base["batch"]
    micro = args.micro or b["micro_size"]
    accum = b["global_size"] // micro
    collate = PadCollator(tokenizer.pad_token_id, b.get("pad_to_multiple_of", 8))
    streams = {s: MicroBatchStream(data[s], micro, collate, seed=args.seed + i, group_by_length=accum)
               for i, s in enumerate(sorted(data, key=lambda s: s != "train"))}
    for stream in streams.values():
        for _ in range(args.skip_steps * accum):
            next(stream)
    params = subset_params(model, args.subset)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16) if base["precision"] == "bf16" else None

    rows = []
    for step in range(args.steps):
        batches = {s: [next(stream) for _ in range(accum)] for s, stream in streams.items()}
        counts = {l.name: max(sum(l.count(mb) for mb in batches[l.stream]), 1.0) for l in losses}
        acc = GradAccumulator([p for _, p in params], [l.name for l in losses])
        values = {l.name: 0.0 for l in losses}
        for i in range(accum):
            for s in streams:
                group = [l for l in losses if l.stream == s]
                batch = {k: v.to(device) for k, v in batches[s][i].items()}
                with autocast or torch.autocast(device.type, enabled=False):
                    student = forward(model, batch, True)
                    outs = {key: t(batch, True) for key, t in teachers.items()
                            if any(teacher_of[l.name] == key for l in group)}
                    for loss in group:
                        v = loss(batch, student, outs.get(teacher_of[loss.name])) / counts[loss.name]
                        values[loss.name] += float(v.detach())
                        if v.requires_grad:
                            acc.add(loss.name, v, retain_graph=True)
                del student, outs
        norms = acc.norms()
        row = {"step": step, "values": values, "grad_norms": norms,
               "ratio": {n: norms["ce"] / norms[n] if norms[n] > 0 else None for n in norms if n != "ce"},
               "cosine": {n: acc.cosine("ce", n) for n in norms if n != "ce" and norms[n] > 0}}
        rows.append(row)
        print(f"step {step + 1}/{args.steps} ({time.time() - t0:.0f}s): "
              + " | ".join(f"{n} value {values[n]:.4g} grad {norms[n]:.4g}"
                           + (f" ratio {row['ratio'][n]:.4g}" if n in row["ratio"] and row["ratio"][n] else "")
                           for n in norms), flush=True)
        del acc

    result = {"student": args.student, "student_spec": spec, "data": manifest["name"], "streams": data_names,
              "subset": args.subset,
              "subset_params": sum(p.numel() for _, p in params), "steps": args.steps, "seed": args.seed,
              "skip_steps": args.skip_steps, "global_batch": b["global_size"], "configs": args.configs,
              "regularizers": {}, "rows": rows, "seconds": round(time.time() - t0)}
    env = environment()
    result["environment"] = {"libraries": env["libraries"], "hardware": env["hardware"],
                             "git_commit": env["git"]["commit"], "git_dirty": env["git"]["dirty"]}
    for loss in losses[1:]:
        ratios = [r["ratio"][loss.name] for r in rows if r["ratio"].get(loss.name)]
        result["regularizers"][loss.name] = {
            "spec": next(s for s in specs if s["name"] == loss.name),
            "lambda_ref": statistics.median(ratios) if ratios else None,
            "ratio_min": min(ratios, default=None), "ratio_max": max(ratios, default=None),
            "quartiles": statistics.quantiles(ratios, n=4) if len(ratios) >= 2 else None,
            "value_mean": statistics.mean(r["values"][loss.name] for r in rows),
            "grad_norm_median": statistics.median(r["grad_norms"][loss.name] for r in rows),
            "cosine_median": statistics.median(r["cosine"][loss.name] for r in rows) if ratios else None}
    result["ce"] = {"value_mean": statistics.mean(r["values"]["ce"] for r in rows),
                    "grad_norm_median": statistics.median(r["grad_norms"]["ce"] for r in rows)}

    print(f"\n{args.student}: gradient-norm reference weights on {args.subset} "
          f"({result['subset_params'] / 1e9:.2f}B params, {args.steps} steps x {b['global_size']} sequences)")
    print(f"ce: value {result['ce']['value_mean']:.4f}, |grad| {result['ce']['grad_norm_median']:.4g}")
    for name, r in result["regularizers"].items():
        q = r["quartiles"]
        iqr = f" (IQR {q[0]:.4g}-{q[2]:.4g})" if q else ""
        print(f"{name:10s} lambda_ref {r['lambda_ref']}" if r["lambda_ref"] is None else
              f"{name:10s} lambda_ref {r['lambda_ref']:.4g}{iqr} (range {r['ratio_min']:.4g}-{r['ratio_max']:.4g}); "
              f"value {r['value_mean']:.4g}, |grad| {r['grad_norm_median']:.4g}, cos(ce) {r['cosine_median']:+.3f}")
    if args.out:
        out = ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".partial")
        tmp.write_text(json.dumps(result, indent=1, default=str) + "\n")
        tmp.rename(out)   # atomic: launchers may read it while another job writes
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
