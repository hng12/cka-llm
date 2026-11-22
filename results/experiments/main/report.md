# Experiment `main`: learning vs retention

Generated 2026-11-22 02:22 from `configs/experiments/cka_main.yaml`. All numbers are measured (our runs), on every instance. Benchmark scores in points; cross-entropies in nats. Tuning sets (used to choose lr and λ): learning = mean(ifeval::tulu, gsm8k::tulu); retention = mean(mmlu:mc::olmes, arc_challenge:mc::olmes, hellaswag:rc::olmes, naturalqs::olmes); held-out SFT and C4 CE. Held-out retention = mean(triviaqa::olmes, agi_eval_english:1shot::olmes, mmlu_pro:mc::none): reported only.

## Stage `noise_floor` (final models)

| run | arm | lr | c | λ | seed | learning | retention | held-out ret. | ifeval | gsm8k | mmlu | arc_challenge | hellaswag | naturalqs | triviaqa | agi_eval | mmlu_pro | SFT CE | C4 CE | drift |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | - | - | - | - | - | 27.1 | 46.7 | 35.4 | 24.4 | 29.7 | 44.4 | 51.3 | 69.0 | 22.0 | 54.6 | 36.0 | 15.4 | 1.182 | 2.750 | 1 |
| main-cka-lr3e-05-c0.3-s0 | cka | 3e-05 | 0.30 | 1.65 | 0 | 48.0 | 45.3 | 33.9 | 44.5 | 51.5 | 43.9 | 50.6 | 68.4 | 18.2 | 49.5 | 36.0 | 16.1 | 0.869 | 2.909 | 0.9923 |
| main-sft-lr3e-05-s0 | sft | 3e-05 | - | - | 0 | 50.6 | 45.2 | 33.4 | 49.4 | 51.8 | 43.9 | 50.8 | 68.3 | 17.7 | 48.2 | 35.7 | 16.4 | 0.867 | 2.929 | 0.9581 |
| main-cka-lr3e-05-c0.3-s1 | cka | 3e-05 | 0.30 | 1.65 | 1 | 48.0 | 45.4 | 33.5 | 44.9 | 51.1 | 44.2 | 51.3 | 68.2 | 17.8 | 49.4 | 35.3 | 15.9 | 0.868 | 2.902 | 0.9923 |
| main-sft-lr3e-05-s1 | sft | 3e-05 | - | - | 1 | 50.2 | 45.2 | 33.4 | 49.7 | 50.7 | 44.4 | 51.0 | 67.9 | 17.4 | 48.0 | 35.8 | 16.5 | 0.866 | 2.928 | 0.9593 |
| main-cka-lr3e-05-c0.3-s2 | cka | 3e-05 | 0.30 | 1.65 | 2 | 48.1 | 45.0 | 33.7 | 43.8 | 52.4 | 43.6 | 49.8 | 68.3 | 18.1 | 49.2 | 35.9 | 15.9 | 0.869 | 2.914 | 0.9923 |
| main-sft-lr3e-05-s2 | sft | 3e-05 | - | - | 2 | 51.2 | 45.2 | 33.8 | 48.8 | 53.6 | 44.1 | 51.3 | 68.1 | 17.3 | 48.5 | 36.6 | 16.4 | 0.867 | 2.925 | 0.9596 |

Seed variability (mean ± sample sd over seeds):

| arm | seeds | learning | retention | IFEval | SFT CE | C4 CE | drift |
|---|---|---|---|---|---|---|---|
| cka | 0,1,2 | 48.0 ± 0.1 | 45.2 ± 0.2 | 44.4 ± 0.6 | 0.8685 ± 0.0006 | 2.9084 ± 0.0058 | 0.9923 ± 0.0000 |
| sft | 0,1,2 | 50.7 ± 0.5 | 45.2 ± 0.0 | 49.3 ± 0.5 | 0.8667 ± 0.0007 | 2.9271 ± 0.0022 | 0.9590 ± 0.0008 |

## Stage `lr` (final models)

| run | arm | lr | c | λ | seed | learning | retention | held-out ret. | ifeval | gsm8k | mmlu | arc_challenge | hellaswag | naturalqs | triviaqa | agi_eval | mmlu_pro | SFT CE | C4 CE | drift |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | - | - | - | - | - | 27.1 | 46.7 | 35.4 | 24.4 | 29.7 | 44.4 | 51.3 | 69.0 | 22.0 | 54.6 | 36.0 | 15.4 | 1.182 | 2.750 | 1 |
| main-cka-lr3e-05-c0.3-s0 | cka | 3e-05 | 0.30 | 1.65 | 0 | 48.0 | 45.3 | 33.9 | 44.5 | 51.5 | 43.9 | 50.6 | 68.4 | 18.2 | 49.5 | 36.0 | 16.1 | 0.869 | 2.909 | 0.9923 |
| main-sft-lr3e-05-s0 | sft | 3e-05 | - | - | 0 | 50.6 | 45.2 | 33.4 | 49.4 | 51.8 | 43.9 | 50.8 | 68.3 | 17.7 | 48.2 | 35.7 | 16.4 | 0.867 | 2.929 | 0.9581 |
| main-cka-lr1.5e-05-c0.3-s0 | cka | 1.5e-05 | 0.30 | 1.65 | 0 | 48.3 | 45.8 | 34.6 | 43.1 | 53.4 | 44.1 | 50.9 | 68.7 | 19.6 | 51.8 | 36.1 | 16.0 | 0.885 | 2.831 | 0.9940 |
| main-cka-lr6e-05-c0.3-s0 | cka | 6e-05 | 0.30 | 1.65 | 0 | 48.7 | 43.5 | 31.8 | 46.6 | 50.8 | 42.9 | 48.5 | 66.0 | 16.6 | 44.1 | 34.9 | 16.4 | 0.866 | 3.034 | 0.9897 |
| main-sft-lr1.5e-05-s0 | sft | 1.5e-05 | - | - | 0 | 48.5 | 45.8 | 34.3 | 45.3 | 51.8 | 44.1 | 51.4 | 68.7 | 19.0 | 51.1 | 35.5 | 16.3 | 0.882 | 2.846 | 0.9721 |
| main-sft-lr6e-05-s0 | sft | 6e-05 | - | - | 0 | 49.6 | 42.2 | 31.3 | 50.3 | 48.8 | 40.9 | 47.5 | 65.2 | 15.0 | 42.3 | 35.0 | 16.5 | 0.867 | 3.090 | 0.9410 |

## Stage `curve_sft` (final models)

| run | arm | lr | c | λ | seed | learning | retention | held-out ret. | ifeval | gsm8k | mmlu | arc_challenge | hellaswag | naturalqs | triviaqa | agi_eval | mmlu_pro | SFT CE | C4 CE | drift |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | - | - | - | - | - | 27.1 | 46.7 | 35.4 | 24.4 | 29.7 | 44.4 | 51.3 | 69.0 | 22.0 | 54.6 | 36.0 | 15.4 | 1.182 | 2.750 | 1 |
| main-sft-lr3e-05-s0 | sft | 3e-05 | - | - | 0 | 50.6 | 45.2 | 33.4 | 49.4 | 51.8 | 43.9 | 50.8 | 68.3 | 17.7 | 48.2 | 35.7 | 16.4 | 0.867 | 2.929 | 0.9581 |
| main-sft-lr1.5e-05-s0 | sft | 1.5e-05 | - | - | 0 | 48.5 | 45.8 | 34.3 | 45.3 | 51.8 | 44.1 | 51.4 | 68.7 | 19.0 | 51.1 | 35.5 | 16.3 | 0.882 | 2.846 | 0.9721 |
| main-sft-lr6e-05-s0 | sft | 6e-05 | - | - | 0 | 49.6 | 42.2 | 31.3 | 50.3 | 48.8 | 40.9 | 47.5 | 65.2 | 15.0 | 42.3 | 35.0 | 16.5 | 0.867 | 3.090 | 0.9410 |
| main-sft-lr5e-06-s0 | sft | 5e-06 | - | - | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| main-sft-lr1e-05-s0 | sft | 1e-05 | - | - | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| main-sft-lr2e-05-s0 | sft | 2e-05 | - | - | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| main-sft-lr4e-05-s0 | sft | 4e-05 | - | - | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |

## Stage `curve_weight` (final models)

| run | arm | lr | c | λ | seed | learning | retention | held-out ret. | ifeval | gsm8k | mmlu | arc_challenge | hellaswag | naturalqs | triviaqa | agi_eval | mmlu_pro | SFT CE | C4 CE | drift |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | - | - | - | - | - | 27.1 | 46.7 | 35.4 | 24.4 | 29.7 | 44.4 | 51.3 | 69.0 | 22.0 | 54.6 | 36.0 | 15.4 | 1.182 | 2.750 | 1 |
| main-cka-lr3e-05-c0.3-s0 | cka | 3e-05 | 0.30 | 1.65 | 0 | 48.0 | 45.3 | 33.9 | 44.5 | 51.5 | 43.9 | 50.6 | 68.4 | 18.2 | 49.5 | 36.0 | 16.1 | 0.869 | 2.909 | 0.9923 |
| main-cka-lr3e-05-c0.03-s0 | cka | 3e-05 | 0.03 | 0.165 | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| main-cka-lr3e-05-c0.1-s0 | cka | 3e-05 | 0.10 | 0.549 | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| main-cka-lr3e-05-c1-s0 | cka | 3e-05 | 1.00 | 5.49 | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| main-cka-lr3e-05-c3-s0 | cka | 3e-05 | 3.00 | 16.5 | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| main-cka_mid-lr3e-05-c0.03-s0 | cka_mid | 3e-05 | 0.03 | 0.0927 | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| main-cka_mid-lr3e-05-c0.1-s0 | cka_mid | 3e-05 | 0.10 | 0.309 | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| main-cka_mid-lr3e-05-c0.3-s0 | cka_mid | 3e-05 | 0.30 | 0.927 | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| main-cka_mid-lr3e-05-c1-s0 | cka_mid | 3e-05 | 1.00 | 3.09 | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| main-cka_mid-lr3e-05-c3-s0 | cka_mid | 3e-05 | 3.00 | 9.27 | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| main-mse-lr3e-05-c0.03-s0 | mse | 3e-05 | 0.03 | 0.0537 | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| main-mse-lr3e-05-c0.1-s0 | mse | 3e-05 | 0.10 | 0.179 | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| main-mse-lr3e-05-c0.3-s0 | mse | 3e-05 | 0.30 | 0.537 | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| main-mse-lr3e-05-c1-s0 | mse | 3e-05 | 1.00 | 1.79 | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| main-mse-lr3e-05-c3-s0 | mse | 3e-05 | 3.00 | 5.37 | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |

## Stage `curve_lr` (final models)

| run | arm | lr | c | λ | seed | learning | retention | held-out ret. | ifeval | gsm8k | mmlu | arc_challenge | hellaswag | naturalqs | triviaqa | agi_eval | mmlu_pro | SFT CE | C4 CE | drift |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | - | - | - | - | - | 27.1 | 46.7 | 35.4 | 24.4 | 29.7 | 44.4 | 51.3 | 69.0 | 22.0 | 54.6 | 36.0 | 15.4 | 1.182 | 2.750 | 1 |
| main-cka-lr1.5e-05-c0.3-s0 | cka | 1.5e-05 | 0.30 | 1.65 | 0 | 48.3 | 45.8 | 34.6 | 43.1 | 53.4 | 44.1 | 50.9 | 68.7 | 19.6 | 51.8 | 36.1 | 16.0 | 0.885 | 2.831 | 0.9940 |
| main-cka-lr6e-05-c0.3-s0 | cka | 6e-05 | 0.30 | 1.65 | 0 | 48.7 | 43.5 | 31.8 | 46.6 | 50.8 | 42.9 | 48.5 | 66.0 | 16.6 | 44.1 | 34.9 | 16.4 | 0.866 | 3.034 | 0.9897 |
| main-cka_mid-lr1.5e-05-c0.3-s0 | cka_mid | 1.5e-05 | 0.30 | 0.927 | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| main-cka_mid-lr6e-05-c0.3-s0 | cka_mid | 6e-05 | 0.30 | 0.927 | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| main-mse-lr1.5e-05-c0.3-s0 | mse | 1.5e-05 | 0.30 | 0.537 | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| main-mse-lr6e-05-c0.3-s0 | mse | 6e-05 | 0.30 | 0.537 | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |

## Curves (stage III): learning vs retention per arm

Each arm's runs at seed 0 (final models), tuning sets. A run is on the arm's frontier when no other run of the same arm has both more learning and more retention. One arm beats another when its frontier retains more at the same learning. Seed sd (stage I): learning ≤ 0.5, retention ≤ 0.2 points, so single-run differences below ~0.5 point are noise.

Runs with results: sft 3/7, cka 3/7, cka_mid 0/7, mse 0/7 (incomplete: everything below is provisional)

| arm | lr | c | λ | learning | retention | held-out ret. | frontier |
|---|---|---|---|---|---|---|---|
| sft | 1.5e-05 | - | - | 48.5 | 45.8 | 34.3 | ✓ |
| sft | 6e-05 | - | - | 49.6 | 42.2 | 31.3 |  |
| sft | 3e-05 | - | - | 50.6 | 45.2 | 33.4 | ✓ |
| cka | 3e-05 | 0.30 | 1.65 | 48.0 | 45.3 | 33.9 |  |
| cka | 1.5e-05 | 0.30 | 1.65 | 48.3 | 45.8 | 34.6 | ✓ |
| cka | 6e-05 | 0.30 | 1.65 | 48.7 | 43.5 | 31.8 | ✓ |

10/32 runs have a final model.

