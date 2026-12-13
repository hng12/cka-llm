# Results

Everything here is an output of the code in this repository. The summary to read first is
[`docs/RESULTS.md`](../docs/RESULTS.md).

| Folder | Contents | Written by |
|---|---|---|
| `olmes/<model>/<suite>/` | raw OLMES output for every scored model: `metrics.json`, per-task metrics, `run_info.json` | `scripts/run_olmes.py` |
| `olmes/summary.md` | Ai2's released models against their reported scores | `scripts/compare_olmes.py` |
| `experiments/main/` | the main experiment: `PROCEDURE.md` (written before the runs), `report.md`, `addendum.md`, the tables behind them (`runs.csv`, `addendum.csv`) and `plots/` | `scripts/report.py`, `scripts/addendum_report.py` |
| `experiments/dip/` | the drop and recovery of retention along training, and the repetition experiment | `scripts/dip_report.py` |
| `calibration/` | gradient-norm ratios behind the reference weights, anchor-to-loss ratios along the CKA runs, and the drift of Ai2's SFT model from the base | `scripts/calibrate_lambda.py`, `scripts/loss_ratio.py`, `scripts/measure_losses.py` |
| `figures/` | the paper's figures (PDF and PNG) | `scripts/paper_figures.py` |
| `checks/` | pipeline checks on the real model: determinism, exact resume, pre-launch runs of each arm, and a hardware check of the evaluation | `scripts/check_determinism.py`, `scripts/gpu_smoke.sh`, `scripts/jobs/check_*.sh` |
| `overlap/` | benchmark instances that share a 13-token span with the SFT data | `scripts/audit_overlap.py` |

## Names

A model under `olmes/` is a registry entry (`base`, `sft`, `dpo`, `rlvr1`, `instruct`,
`base_stage1`, `base_hf_main`), `base-chat` (the base model exported with the chat template, the
step-0 reference of every run), or a training run:

```
main-cka-lr3e-05-c0.03-s1          experiment, arm, peak learning rate, relative weight c, seed: the final model
main-cka-lr3e-05-c0.03-s1@6717     the same run's snapshot at step 6,717 (50% of training)
dip-sft_rep-lr3e-05-s0@3778        the repetition experiment: sft_new (new data throughout), sft_rep (a half seen twice)
```

| In the paper | In the files |
|---|---|
| SFT, CKA, CKA-mid, MSE | `sft`, `cka`, `cka_mid`, `mse` |
| dynamic CKA, CKA-PT, replay, KL-PT | `cka_dynamic`, `cka_pt`, `replay`, `kl_pt` |
| learning *L*, retention *R*, held-out retention | `learning`, `retention`, `retention_heldout` (`heldout` in `addendum.csv`) |
| similarity to the base model | `drift` (mean linear CKA over the layers) |
| noise floor, sweeps, final comparison | stages I, III and IV: `noise_floor`; `curve_sft`, `curve_weight`, `curve_lr`; `final` |
| repetition experiment | `experiments/dip/`, runs `dip-*` |

Scores are OLMES primary scores in points, on every test instance. Suite folders ending in
`_full` hold those runs.

## Which file backs which result

| Result | Files |
|---|---|
| Reference weights `λ_ref` | `calibration/grad_ratio_lam-sft-s0.json` (CKA, CKA-mid, MSE), `..._cka_pt.json` (CKA-PT), `..._replay.json` (replay, KL-PT) |
| Base model and Ai2's released checkpoints | `olmes/{base,base-chat,sft,dpo,rlvr1,instruct}/`, [`docs/OLMO2_REPRODUCTION.md`](../docs/OLMO2_REPRODUCTION.md) |
| Noise floor, sweeps, matched learning level, selected settings | `experiments/main/report.md`, `experiments/main/runs.csv` |
| Final comparison, dynamic CKA, CKA-PT and its controls | `experiments/main/addendum.md`, `experiments/main/addendum.csv` |
| Scores along training, the repetition experiment | `experiments/dip/report.md`, `experiments/dip/runs.csv`, `experiments/main/mc_dip.csv` |
| Figures | `figures/`, rebuilt from `runs.csv`, `addendum.csv` and `dip/runs.csv` |

Every benchmark score in the tables can be recomputed from `olmes/*/*/metrics.json`. The
cross-entropy and similarity columns come from the trainer logs, and the bootstrap intervals
need the per-instance predictions; neither is in git
([`docs/RUNNING.md`](../docs/RUNNING.md#tables-and-figures)).
