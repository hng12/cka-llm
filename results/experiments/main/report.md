# Experiment `main`: learning vs retention

Generated 2026-12-05 12:35 from `configs/experiments/cka_main.yaml`. All numbers are measured (our runs), on every instance. Benchmark scores in points; cross-entropies in nats. Tuning sets (used to choose lr and λ): learning = mean(ifeval::tulu, gsm8k::tulu); retention = mean(mmlu:mc::olmes, arc_challenge:mc::olmes, hellaswag:rc::olmes, naturalqs::olmes); held-out SFT and C4 CE. Held-out retention = mean(triviaqa::olmes, agi_eval_english:1shot::olmes, mmlu_pro:mc::none): reported only.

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
| main-sft-lr5e-06-s0 | sft | 5e-06 | - | - | 0 | 47.9 | 45.9 | 35.0 | 42.9 | 53.0 | 43.9 | 51.1 | 68.4 | 20.2 | 53.5 | 35.4 | 16.0 | 0.919 | 2.791 | 0.9798 |
| main-sft-lr1e-05-s0 | sft | 1e-05 | - | - | 0 | 48.6 | 45.8 | 34.8 | 44.4 | 52.8 | 43.9 | 51.5 | 68.6 | 19.5 | 52.5 | 35.7 | 16.3 | 0.894 | 2.817 | 0.9749 |
| main-sft-lr2e-05-s0 | sft | 2e-05 | - | - | 0 | 50.4 | 45.5 | 34.0 | 49.2 | 51.6 | 44.0 | 51.0 | 68.6 | 18.5 | 50.1 | 35.7 | 16.1 | 0.874 | 2.873 | 0.9680 |
| main-sft-lr4e-05-s0 | sft | 4e-05 | - | - | 0 | 48.7 | 44.2 | 32.7 | 48.6 | 48.7 | 43.4 | 49.0 | 67.3 | 16.9 | 46.6 | 34.9 | 16.5 | 0.866 | 2.981 | 0.9465 |

## Stage `curve_weight` (final models)

| run | arm | lr | c | λ | seed | learning | retention | held-out ret. | ifeval | gsm8k | mmlu | arc_challenge | hellaswag | naturalqs | triviaqa | agi_eval | mmlu_pro | SFT CE | C4 CE | drift |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | - | - | - | - | - | 27.1 | 46.7 | 35.4 | 24.4 | 29.7 | 44.4 | 51.3 | 69.0 | 22.0 | 54.6 | 36.0 | 15.4 | 1.182 | 2.750 | 1 |
| main-cka-lr3e-05-c0.3-s0 | cka | 3e-05 | 0.30 | 1.65 | 0 | 48.0 | 45.3 | 33.9 | 44.5 | 51.5 | 43.9 | 50.6 | 68.4 | 18.2 | 49.5 | 36.0 | 16.1 | 0.869 | 2.909 | 0.9923 |
| main-cka-lr3e-05-c0.03-s0 | cka | 3e-05 | 0.03 | 0.165 | 0 | 50.5 | 45.2 | 33.5 | 49.4 | 51.6 | 43.9 | 50.8 | 68.2 | 17.7 | 48.2 | 36.0 | 16.5 | 0.868 | 2.932 | 0.9844 |
| main-cka-lr3e-05-c0.1-s0 | cka | 3e-05 | 0.10 | 0.549 | 0 | 50.1 | 45.1 | 33.5 | 48.4 | 51.8 | 43.5 | 50.3 | 68.3 | 18.2 | 48.9 | 35.2 | 16.3 | 0.868 | 2.922 | 0.9888 |
| main-cka-lr3e-05-c1-s0 | cka | 3e-05 | 1.00 | 5.49 | 0 | 47.2 | 45.1 | 34.1 | 43.1 | 51.3 | 43.7 | 49.4 | 68.5 | 18.6 | 50.2 | 35.8 | 16.3 | 0.873 | 2.878 | 0.9955 |
| main-cka-lr3e-05-c3-s0 | cka | 3e-05 | 3.00 | 16.5 | 0 | 42.7 | 45.3 | 34.4 | 36.6 | 48.8 | 44.2 | 50.3 | 68.0 | 18.9 | 50.7 | 36.2 | 16.2 | 0.883 | 2.920 | 0.9976 |
| main-cka_mid-lr3e-05-c0.03-s0 | cka_mid | 3e-05 | 0.03 | 0.0927 | 0 | 50.3 | 45.1 | 33.6 | 49.5 | 51.1 | 44.1 | 50.5 | 68.2 | 17.5 | 48.6 | 36.0 | 16.2 | 0.868 | 2.926 | 0.9763 |
| main-cka_mid-lr3e-05-c0.1-s0 | cka_mid | 3e-05 | 0.10 | 0.309 | 0 | 50.4 | 45.0 | 33.5 | 48.8 | 51.9 | 43.4 | 50.3 | 68.7 | 17.7 | 49.0 | 35.3 | 16.1 | 0.868 | 2.923 | 0.9792 |
| main-cka_mid-lr3e-05-c0.3-s0 | cka_mid | 3e-05 | 0.30 | 0.927 | 0 | 48.3 | 44.9 | 33.4 | 46.2 | 50.4 | 43.7 | 49.0 | 68.8 | 18.2 | 49.3 | 34.9 | 15.9 | 0.869 | 2.918 | 0.9816 |
| main-cka_mid-lr3e-05-c1-s0 | cka_mid | 3e-05 | 1.00 | 3.09 | 0 | 46.7 | 45.2 | 33.6 | 44.2 | 49.3 | 44.0 | 49.7 | 68.9 | 18.0 | 49.8 | 34.9 | 16.1 | 0.871 | 2.910 | 0.9840 |
| main-cka_mid-lr3e-05-c3-s0 | cka_mid | 3e-05 | 3.00 | 9.27 | 0 | 45.4 | 45.5 | 33.9 | 44.7 | 46.1 | 44.1 | 50.6 | 69.1 | 18.2 | 49.9 | 35.4 | 16.3 | 0.876 | 2.896 | 0.9857 |
| main-mse-lr3e-05-c0.03-s0 | mse | 3e-05 | 0.03 | 0.0537 | 0 | 50.8 | 45.2 | 33.4 | 48.4 | 53.1 | 44.2 | 49.8 | 68.3 | 18.5 | 48.9 | 35.0 | 16.2 | 0.867 | 2.924 | 0.9794 |
| main-mse-lr3e-05-c0.1-s0 | mse | 3e-05 | 0.10 | 0.179 | 0 | 49.5 | 45.2 | 33.5 | 46.8 | 52.2 | 43.8 | 50.3 | 68.2 | 18.5 | 49.2 | 35.2 | 16.2 | 0.868 | 2.897 | 0.9860 |
| main-mse-lr3e-05-c0.3-s0 | mse | 3e-05 | 0.30 | 0.537 | 0 | 46.0 | 45.1 | 34.1 | 43.6 | 48.4 | 44.0 | 49.6 | 68.3 | 18.7 | 50.3 | 35.7 | 16.3 | 0.871 | 2.863 | 0.9914 |
| main-mse-lr3e-05-c1-s0 | mse | 3e-05 | 1.00 | 1.79 | 0 | 45.7 | 45.8 | 34.6 | 42.3 | 49.1 | 44.3 | 51.0 | 68.5 | 19.3 | 51.3 | 36.4 | 16.2 | 0.882 | 2.843 | 0.9958 |
| main-mse-lr3e-05-c3-s0 | mse | 3e-05 | 3.00 | 5.37 | 0 | 40.1 | 45.8 | 34.5 | 36.6 | 43.5 | 43.7 | 51.2 | 68.9 | 19.4 | 51.8 | 35.6 | 16.0 | 0.906 | 2.829 | 0.9983 |

## Stage `curve_lr` (final models)

| run | arm | lr | c | λ | seed | learning | retention | held-out ret. | ifeval | gsm8k | mmlu | arc_challenge | hellaswag | naturalqs | triviaqa | agi_eval | mmlu_pro | SFT CE | C4 CE | drift |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | - | - | - | - | - | 27.1 | 46.7 | 35.4 | 24.4 | 29.7 | 44.4 | 51.3 | 69.0 | 22.0 | 54.6 | 36.0 | 15.4 | 1.182 | 2.750 | 1 |
| main-cka-lr1.5e-05-c0.3-s0 | cka | 1.5e-05 | 0.30 | 1.65 | 0 | 48.3 | 45.8 | 34.6 | 43.1 | 53.4 | 44.1 | 50.9 | 68.7 | 19.6 | 51.8 | 36.1 | 16.0 | 0.885 | 2.831 | 0.9940 |
| main-cka-lr6e-05-c0.3-s0 | cka | 6e-05 | 0.30 | 1.65 | 0 | 48.7 | 43.5 | 31.8 | 46.6 | 50.8 | 42.9 | 48.5 | 66.0 | 16.6 | 44.1 | 34.9 | 16.4 | 0.866 | 3.034 | 0.9897 |
| main-cka_mid-lr1.5e-05-c0.3-s0 | cka_mid | 1.5e-05 | 0.30 | 0.927 | 0 | 47.6 | 45.7 | 34.4 | 42.5 | 52.8 | 44.1 | 50.4 | 68.8 | 19.5 | 51.9 | 35.2 | 16.0 | 0.884 | 2.838 | 0.9860 |
| main-cka_mid-lr6e-05-c0.3-s0 | cka_mid | 6e-05 | 0.30 | 0.927 | 0 | 47.9 | 43.3 | 31.6 | 46.2 | 49.5 | 43.3 | 47.0 | 66.4 | 16.3 | 43.7 | 34.9 | 16.3 | 0.867 | 3.058 | 0.9738 |
| main-mse-lr1.5e-05-c0.3-s0 | mse | 1.5e-05 | 0.30 | 0.537 | 0 | 45.8 | 45.7 | 34.8 | 42.9 | 48.7 | 44.5 | 50.0 | 68.6 | 19.8 | 52.2 | 36.0 | 16.3 | 0.888 | 2.814 | 0.9929 |
| main-mse-lr6e-05-c0.3-s0 | mse | 6e-05 | 0.30 | 0.537 | 0 | 46.5 | 44.2 | 32.3 | 44.5 | 48.4 | 43.5 | 49.7 | 66.4 | 17.4 | 46.0 | 34.6 | 16.2 | 0.864 | 2.964 | 0.9887 |

## Stage `curve_pt` (final models)

| run | arm | lr | c | λ | seed | learning | retention | held-out ret. | ifeval | gsm8k | mmlu | arc_challenge | hellaswag | naturalqs | triviaqa | agi_eval | mmlu_pro | SFT CE | C4 CE | drift |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | - | - | - | - | - | 27.1 | 46.7 | 35.4 | 24.4 | 29.7 | 44.4 | 51.3 | 69.0 | 22.0 | 54.6 | 36.0 | 15.4 | 1.182 | 2.750 | 1 |
| main-cka_pt-lr3e-05-c0.3-s0 | cka_pt | 3e-05 | 0.30 | 2.35 | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| main-cka_pt-lr3e-05-c1-s0 | cka_pt | 3e-05 | 1.00 | 7.83 | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |

## Curves (stage III): learning vs retention per arm

Each arm's runs at seed 0 (final models), tuning sets. A run is on the arm's frontier when no other run of the same arm has both more learning and more retention. One arm beats another when its frontier retains more at the same learning. Seed sd (stage I): learning ≤ 0.5, retention ≤ 0.2 points, so single-run differences below ~0.5 point are noise.

Runs with results: sft 7/7, cka 7/7, cka_mid 7/7, mse 7/7

| arm | lr | c | λ | learning | retention | held-out ret. | frontier |
|---|---|---|---|---|---|---|---|
| sft | 5e-06 | - | - | 47.9 | 45.9 | 35.0 | ✓ |
| sft | 1.5e-05 | - | - | 48.5 | 45.8 | 34.3 |  |
| sft | 1e-05 | - | - | 48.6 | 45.8 | 34.8 | ✓ |
| sft | 4e-05 | - | - | 48.7 | 44.2 | 32.7 |  |
| sft | 6e-05 | - | - | 49.6 | 42.2 | 31.3 |  |
| sft | 2e-05 | - | - | 50.4 | 45.5 | 34.0 | ✓ |
| sft | 3e-05 | - | - | 50.6 | 45.2 | 33.4 | ✓ |
| cka | 3e-05 | 3.00 | 16.5 | 42.7 | 45.3 | 34.4 |  |
| cka | 3e-05 | 1.00 | 5.49 | 47.2 | 45.1 | 34.1 |  |
| cka | 3e-05 | 0.30 | 1.65 | 48.0 | 45.3 | 33.9 |  |
| cka | 1.5e-05 | 0.30 | 1.65 | 48.3 | 45.8 | 34.6 | ✓ |
| cka | 6e-05 | 0.30 | 1.65 | 48.7 | 43.5 | 31.8 |  |
| cka | 3e-05 | 0.10 | 0.549 | 50.1 | 45.1 | 33.5 |  |
| cka | 3e-05 | 0.03 | 0.165 | 50.5 | 45.2 | 33.5 | ✓ |
| cka_mid | 3e-05 | 3.00 | 9.27 | 45.4 | 45.5 | 33.9 |  |
| cka_mid | 3e-05 | 1.00 | 3.09 | 46.7 | 45.2 | 33.6 |  |
| cka_mid | 1.5e-05 | 0.30 | 0.927 | 47.6 | 45.7 | 34.4 | ✓ |
| cka_mid | 6e-05 | 0.30 | 0.927 | 47.9 | 43.3 | 31.6 |  |
| cka_mid | 3e-05 | 0.30 | 0.927 | 48.3 | 44.9 | 33.4 |  |
| cka_mid | 3e-05 | 0.03 | 0.0927 | 50.3 | 45.1 | 33.6 | ✓ |
| cka_mid | 3e-05 | 0.10 | 0.309 | 50.4 | 45.0 | 33.5 | ✓ |
| mse | 3e-05 | 3.00 | 5.37 | 40.1 | 45.8 | 34.5 | ✓ |
| mse | 3e-05 | 1.00 | 1.79 | 45.7 | 45.8 | 34.6 | ✓ |
| mse | 1.5e-05 | 0.30 | 0.537 | 45.8 | 45.7 | 34.8 | ✓ |
| mse | 3e-05 | 0.30 | 0.537 | 46.0 | 45.1 | 34.1 |  |
| mse | 6e-05 | 0.30 | 0.537 | 46.5 | 44.2 | 32.3 |  |
| mse | 3e-05 | 0.10 | 0.179 | 49.5 | 45.2 | 33.5 |  |
| mse | 3e-05 | 0.03 | 0.0537 | 50.8 | 45.2 | 33.4 | ✓ |

**Matched learning level L\* = 50.4**: the highest learning score every arm reaches (the lowest of the arms' best learning scores).

Retention read off each frontier (linear between neighbouring frontier runs; - outside an arm's range), and the difference from SFT:

| learning level | sft | cka | cka_mid | mse | cka − SFT | cka_mid − SFT | mse − SFT |
|---|---|---|---|---|---|---|---|
| retention (tuning) at 50.4 (L*) | 45.5 | 45.2 | 45.0 | 45.2 | -0.3 | -0.5 | -0.3 |
| retention (tuning) at 49.4 | 45.7 | 45.5 | 45.3 | 45.3 | -0.2 | -0.4 | -0.4 |
| retention (tuning) at 48.4 | 45.9 | 45.8 | 45.5 | 45.5 | -0.1 | -0.3 | -0.4 |
| retention (tuning) at 47.4 | - | - | - | 45.6 | - | - | - |
| held-out retention at 50.4 (L*) | 34.0 | 33.6 | 33.5 | 33.5 | -0.4 | -0.5 | -0.5 |
| held-out retention at 49.4 | 34.4 | 34.1 | 33.9 | 33.8 | -0.3 | -0.6 | -0.6 |
| held-out retention at 48.4 | 34.9 | 34.6 | 34.2 | 34.1 | -0.3 | -0.7 | -0.8 |
| held-out retention at 47.4 | - | - | - | 34.4 | - | - | - |

### Stage IV choice (pre-registered: highest retention among an arm's runs with learning ≥ L* − 0.5)

- **sft**: `selected.lr.sft: 2e-05` (learning 50.4, retention 45.5)
- **cka**: `selected.lr.cka: 3e-05`, `selected.c.cka: 0.03` (learning 50.5, retention 45.2)
- **cka_mid**: `selected.lr.cka_mid: 3e-05`, `selected.c.cka_mid: 0.03` (learning 50.3, retention 45.1)
- **mse**: `selected.lr.mse: 3e-05`, `selected.c.mse: 0.03` (learning 50.8, retention 45.2)

Recommendations only: stage IV starts once they are copied into `selected:`.

## Per-layer drift (stage III, seed 0, final models)

Linear CKA between each layer's hidden states and the base model's on the held-out SFT conversations (1 = unchanged; per sequence, averaged), from the trainer's last evaluation. Layer 0 = embeddings, 16 = the final normed output; the middle third (6-10) is what CKA-mid anchors. Plot: plots/drift_layers.png.

| arm | lr | c | last layer | middle third | mean | learning | retention | held-out ret. |
|---|---|---|---|---|---|---|---|---|
| sft | 5e-06 | - | 0.930 | 0.982 | 0.980 | 47.9 | 45.9 | 35.0 |
| sft | 1e-05 | - | 0.920 | 0.976 | 0.975 | 48.6 | 45.8 | 34.8 |
| sft | 1.5e-05 | - | 0.913 | 0.974 | 0.972 | 48.5 | 45.8 | 34.3 |
| sft | 2e-05 | - | 0.907 | 0.969 | 0.968 | 50.4 | 45.5 | 34.0 |
| sft | 3e-05 | - | 0.897 | 0.958 | 0.958 | 50.6 | 45.2 | 33.4 |
| sft | 4e-05 | - | 0.892 | 0.937 | 0.946 | 48.7 | 44.2 | 32.7 |
| sft | 6e-05 | - | 0.875 | 0.941 | 0.941 | 49.6 | 42.2 | 31.3 |
| cka | 1.5e-05 | 0.30 | 0.983 | 0.995 | 0.994 | 48.3 | 45.8 | 34.6 |
| cka | 3e-05 | 0.03 | 0.960 | 0.986 | 0.984 | 50.5 | 45.2 | 33.5 |
| cka | 3e-05 | 0.10 | 0.971 | 0.990 | 0.989 | 50.1 | 45.1 | 33.5 |
| cka | 3e-05 | 0.30 | 0.980 | 0.993 | 0.992 | 48.0 | 45.3 | 33.9 |
| cka | 3e-05 | 1.00 | 0.988 | 0.996 | 0.995 | 47.2 | 45.1 | 34.1 |
| cka | 3e-05 | 3.00 | 0.993 | 0.998 | 0.998 | 42.7 | 45.3 | 34.4 |
| cka | 6e-05 | 0.30 | 0.976 | 0.991 | 0.990 | 48.7 | 43.5 | 31.8 |
| cka_mid | 1.5e-05 | 0.30 | 0.930 | 0.995 | 0.986 | 47.6 | 45.7 | 34.4 |
| cka_mid | 3e-05 | 0.03 | 0.910 | 0.986 | 0.976 | 50.3 | 45.1 | 33.6 |
| cka_mid | 3e-05 | 0.10 | 0.914 | 0.990 | 0.979 | 50.4 | 45.0 | 33.5 |
| cka_mid | 3e-05 | 0.30 | 0.916 | 0.993 | 0.982 | 48.3 | 44.9 | 33.4 |
| cka_mid | 3e-05 | 1.00 | 0.919 | 0.996 | 0.984 | 46.7 | 45.2 | 33.6 |
| cka_mid | 3e-05 | 3.00 | 0.921 | 0.998 | 0.986 | 45.4 | 45.5 | 33.9 |
| cka_mid | 6e-05 | 0.30 | 0.894 | 0.991 | 0.974 | 47.9 | 43.3 | 31.6 |
| mse | 1.5e-05 | 0.30 | 0.974 | 0.995 | 0.993 | 45.8 | 45.7 | 34.8 |
| mse | 3e-05 | 0.03 | 0.942 | 0.981 | 0.979 | 50.8 | 45.2 | 33.4 |
| mse | 3e-05 | 0.10 | 0.957 | 0.989 | 0.986 | 49.5 | 45.2 | 33.5 |
| mse | 3e-05 | 0.30 | 0.971 | 0.994 | 0.991 | 46.0 | 45.1 | 34.1 |
| mse | 3e-05 | 1.00 | 0.984 | 0.998 | 0.996 | 45.7 | 45.8 | 34.6 |
| mse | 3e-05 | 3.00 | 0.993 | 0.999 | 0.998 | 40.1 | 45.8 | 34.5 |
| mse | 6e-05 | 0.30 | 0.967 | 0.991 | 0.989 | 46.5 | 44.2 | 32.3 |

The last layer drifts the most in 28 of 28 runs. Correlation across these runs (Pearson r) with retention / held-out retention: last layer 0.38 / 0.41; middle third 0.45 / 0.41; mean 0.52 / 0.50.

32/34 runs have a final model.

