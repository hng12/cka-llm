"""GPU checks of reproducibility and numerics on the real model (smoke data).

    python scripts/check_determinism.py --out results/checks/determinism.json

1. Determinism: the CKA config twice with deterministic algorithms on (losses
   must match bit for bit) and once off (how far they drift; speed of each).
   Operations without a deterministic implementation are collected from
   PyTorch's warnings.
2. lambda = 0 reproduces plain SFT: CKA with weight 0 vs SFT, same seed.
3. Anchors start at zero: step-1 CKA / MSE values of the real model against its
   frozen copy, and the CKA gradient there (exactly zero in exact arithmetic).
4. CKA precision: 1 - CKA between an adapted checkpoint and the base model in
   float64 vs float32 vs TF32 (TF32 is on by default for float32 matmuls).
"""

import argparse
import gc
import json
import tempfile
import time
import warnings
from pathlib import Path

import torch

from ckallm.config import load_config
from ckallm.data.batching import MicroBatchStream, PadCollator
from ckallm.data.pipeline import load_dataset
from ckallm.losses import build_losses, masked_linear_cka
from ckallm.losses.representation import _masked_linear_cka
from ckallm.models.specs import forward, load_model_from_spec, load_tokenizer_from_spec
from ckallm.paths import CHECKPOINTS, ROOT
from ckallm.training import Trainer
from ckallm.training.gradients import GradAccumulator, subset_params
from ckallm.training.repro import environment

SMOKE = ["data.train=configs/data/tulu3_sft_smoke.yaml", "batch.global_size=16", "batch.micro_size=4",
         "log.every=1", "eval.every=0", "eval.max_batches=2", "eval.data={}", "checkpoint.every=0",
         "loggers=[]", "auto_eval=null", "diagnostics.drift=false", "train.max_steps=STEPS"]


def run(config: str, steps: int, extra=(), deterministic=True) -> dict:
    overrides = [o.replace("STEPS", str(steps)) for o in SMOKE] + [
        f"determinism.algorithms={str(deterministic).lower()}", *extra]
    cfg = load_config(ROOT / config, overrides)
    with tempfile.TemporaryDirectory() as d, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cfg["run_name"] = Path(d).name
        trainer = Trainer(cfg, Path(d) / "run")
        trainer.run_dir.mkdir(parents=True)
        torch.cuda.synchronize()
        rows, times = [], []
        for _ in range(steps):
            t = time.time()
            values, info = trainer.train_step()
            torch.cuda.synchronize()
            times.append(time.time() - t)
            trainer.step += 1
            rows.append({**values, "grad_norm": info["grad_norm"]})
        # every 101st weight: enough to see any divergence, without 6 GB per run
        params = torch.cat([p.detach().float().flatten()[::101] for p in trainer.model.parameters()]).cpu()
        del trainer
        gc.collect()
        torch.cuda.empty_cache()
    msgs = sorted({str(w.message).split("\n")[0][:300] for w in caught
                   if "deterministic" in str(w.message).lower()})
    return {"rows": rows, "s_per_step": sum(times[1:]) / max(len(times) - 1, 1), "params": params,
            "nondeterministic_ops": msgs}


def max_diff(a: dict, b: dict) -> dict:
    keys = [k for k in a["rows"][0] if k in b["rows"][0]]
    return {k: max(abs(x[k] - y[k]) for x, y in zip(a["rows"], b["rows"])) for k in keys} | {
        "params": float((a["params"] - b["params"]).abs().max())}


def zero_at_init(steps_cfgs=("configs/train/cka.yaml", "configs/train/cka_mid.yaml", "configs/train/mse.yaml")):
    """Real model vs its frozen copy before any update: anchor value and gradient."""
    out = {}
    cfg = load_config(ROOT / steps_cfgs[0], [o.replace("STEPS", "1") for o in SMOKE])
    tok = load_tokenizer_from_spec(cfg["model"]["init"])
    train, _, _ = load_dataset(load_config(ROOT / "configs/data/tulu3_sft_smoke.yaml"), tok, build=False)
    model = load_model_from_spec(cfg["model"]["init"], "float32").cuda().train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    teacher = load_model_from_spec(cfg["model"]["init"], "float32").cuda().eval().requires_grad_(False)
    specs = [{**s, "name": Path(c).stem} for c in steps_cfgs for s in load_config(ROOT / c)["losses"] if s["type"] != "ce"]
    losses = build_losses(specs, num_layers=model.config.num_hidden_layers)
    batch = {k: v.cuda() for k, v in next(MicroBatchStream(train, 4, PadCollator(tok.pad_token_id, 64), seed=0)).items()}
    params = [p for _, p in subset_params(model, "blocks")]
    acc = GradAccumulator(params, [l.name for l in losses])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        s = forward(model, batch, True)
        with torch.no_grad():
            t = forward(teacher, batch, True)
        for loss in losses:
            v = loss(batch, s, t) / loss.count(batch)
            out[loss.name] = {"value": float(v)}
            acc.add(loss.name, v, retain_graph=True)
    for name, norm in acc.norms().items():
        out[name]["grad_norm_blocks"] = norm
    return out


def _cka64(x, y):
    """Reference linear CKA in float64 (masked_linear_cka computes in float32)."""
    x, y = x.double() - x.double().mean(0), y.double() - y.double().mean(0)
    xy, xx, yy = (x.T @ y).square().sum(), (x.T @ x).square().sum(), (y.T @ y).square().sum()
    return xy / torch.sqrt(xx * yy)


def cka_precision(student_dir: Path, sequences: int = 8) -> dict:
    """1 - CKA per layer: float64 reference vs float32 and TF32 matmuls."""
    tok = load_tokenizer_from_spec("configs/models/olmo2_1b_base.yaml")
    _, val, _ = load_dataset(load_config(ROOT / "configs/data/tulu3_sft_100k.yaml"), tok, build=False)
    base = load_model_from_spec("configs/models/olmo2_1b_base.yaml", "float32").cuda().eval()
    student = load_model_from_spec({"path": str(student_dir)}, "float32").cuda().eval()
    stream = MicroBatchStream(val, 4, PadCollator(tok.pad_token_id, 64), seed=0)
    errs = {"fp32": [], "tf32": [], "bf16_autocast_old": []}
    ref_vals = []
    with torch.no_grad():
        for _ in range(sequences // 4):
            batch = {k: v.cuda() for k, v in next(stream).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hs, ht = forward(student, batch, True).hidden_states, forward(base, batch, True).hidden_states
            mask = batch["attention_mask"].bool()
            for a, b in zip(hs[1:], ht[1:]):
                ref = 1 - torch.stack([_cka64(a[i][mask[i]], b[i][mask[i]]) for i in range(a.shape[0])])
                ref_vals.append(ref)
                for mode, tf32 in (("fp32", False), ("tf32", True)):
                    torch.backends.cuda.matmul.allow_tf32 = tf32
                    errs[mode].append((1 - masked_linear_cka(a.float(), b.float(), mask)).double() - ref)
                with torch.autocast("cuda", dtype=torch.bfloat16):   # the code before 2026-11-16
                    errs["bf16_autocast_old"].append((1 - _masked_linear_cka(a, b, mask)).double() - ref)
    torch.backends.cuda.matmul.allow_tf32 = True
    ref = torch.cat(ref_vals)
    return {"student": str(student_dir.relative_to(ROOT)), "one_minus_cka_median": float(ref.median()),
            **{f"{m}_max_abs_error": float(torch.cat(e).abs().max()) for m, e in errs.items()},
            **{f"{m}_max_rel_error": float((torch.cat(e).abs() / ref.clamp_min(1e-12)).max()) for m, e in errs.items()}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--student", default="lam-cka-c1-s0", help="adapted run for the CKA precision check")
    p.add_argument("--out", default="results/checks/determinism.json")
    args = p.parse_args()
    t0 = time.time()

    det_a = run("configs/train/cka.yaml", args.steps)
    det_b = run("configs/train/cka.yaml", args.steps)
    fast_a = run("configs/train/cka.yaml", args.steps, deterministic=False)
    fast_b = run("configs/train/cka.yaml", args.steps, deterministic=False)
    sft = run("configs/train/sft.yaml", args.steps)
    cka0 = run("configs/train/cka.yaml", args.steps, ["losses.1.weight=0.0"])
    result = {
        "steps": args.steps, "setup": "smoke data, global batch 16 (4 x 4), bf16, one H200",
        "deterministic": {"max_abs_diff_between_repeats": max_diff(det_a, det_b),
                          "s_per_step": det_a["s_per_step"], "nondeterministic_ops": det_a["nondeterministic_ops"]},
        "default": {"max_abs_diff_between_repeats": max_diff(fast_a, fast_b), "s_per_step": fast_a["s_per_step"]},
        "deterministic_vs_default": max_diff(det_a, fast_a),
        "lambda0_vs_sft": {"max_abs_diff": max_diff(sft, cka0), "s_per_step_sft": sft["s_per_step"],
                           "s_per_step_cka0": cka0["s_per_step"]},
        "first_step_losses": {"cka": det_a["rows"][0], "sft": sft["rows"][0]},
    }
    print(json.dumps(result, indent=1), flush=True)
    result["zero_at_init"] = zero_at_init()
    print(json.dumps(result["zero_at_init"], indent=1), flush=True)
    student = CHECKPOINTS / args.student / "final"
    if (student / "config.json").exists():
        result["cka_precision"] = cka_precision(student)
        print(json.dumps(result["cka_precision"], indent=1), flush=True)
    env = environment()
    result["environment"] = {"libraries": env["libraries"], "hardware": env["hardware"], "git_commit": env["git"]["commit"]}
    result["seconds"] = round(time.time() - t0)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, default=str) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
