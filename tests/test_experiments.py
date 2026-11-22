"""Experiment manifests (stages, run names, weights, prerequisites) and the analysis
helpers (dev/test halves, OLMES-style aggregation, clean-instance scoring, bootstrap)."""

import json

import pytest
import yaml

from ckallm import analysis
from ckallm.experiments import check_controlled, load_manifest, stage_runs, to_yaml
from ckallm.paths import ROOT


@pytest.fixture
def manifest(tmp_path):
    m = load_manifest("configs/experiments/cka_main.yaml")
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"regularizers": {"cka": {"lambda_ref": 12.3}, "cka_mid": {"lambda_ref": 4.5},
                                                "mse": {"lambda_ref": 0.8}}}))
    m["lambda_ref_file"] = str(cal)
    return m


def test_stages_expand_to_controlled_runs(manifest):
    runs = stage_runs(manifest, "noise_floor") + stage_runs(manifest, "lr")
    names = {r["name"] for r in runs}
    assert "main-cka-lr3e-05-c0.3-s1" in names and "main-sft-lr6e-05-s0" in names
    assert len(names) == 10                        # the 3e-5 seed-0 runs are shared by both stages
    cka = next(r for r in runs if r["name"] == "main-cka-lr3e-05-c0.3-s0")
    assert cka["weight"] == pytest.approx(3.69) and cka["cfg"]["losses"][1]["weight"] == pytest.approx(3.69)
    assert isinstance(cka["cfg"]["optim"]["lr"], float) and cka["cfg"]["train"]["epochs"] == 2
    check_controlled(runs)


def test_later_stages_need_their_selections(manifest):
    with pytest.raises(SystemExit, match="selected.lr"):
        stage_runs(manifest, "lambda")
    manifest["selected"]["lr"] = 3e-5
    grid = stage_runs(manifest, "lambda")
    assert len(grid) == 15 and {r["c"] for r in grid} == {0.03, 0.1, 0.3, 1.0, 3.0}
    assert {r["weight"] for r in grid if r["method"] == "mse"} == {0.024, 0.08, 0.24, 0.8, 2.4}
    with pytest.raises(SystemExit, match="selected.c"):
        stage_runs(manifest, "final")


def test_implausible_calibration_is_rejected(manifest, tmp_path):
    for bad in (float("nan"), 0.0, 1e9):
        (tmp_path / "cal.json").write_text(json.dumps({"regularizers": {"cka": {"lambda_ref": bad}}}))
        with pytest.raises(SystemExit, match="implausible"):
            stage_runs(manifest, "noise_floor")


def test_overrides_round_trip_through_yaml():
    for v in [3e-5, 1.5e-05, 0.024, None, "a b", {"jobs": ["--group retention --full"]}, [1, 2]]:
        assert yaml.safe_load(to_yaml(v)) == v


def _fake_olmes(root, model, task, scores, suite="suite_full"):
    d = root / model / suite
    d.mkdir(parents=True)
    (d / "task-000-x-metrics.json").write_text(json.dumps(
        {"task_config": {"primary_metric": "acc", "metadata": {"alias": task}}}))
    (d / "task-000-x-predictions.jsonl").write_text(
        "\n".join(json.dumps({"doc_id": i, "metrics": {"acc": s}}) for i, s in enumerate(scores)))


def test_halves_scores_and_bootstrap(tmp_path):
    analysis._read_suite.cache_clear()
    _fake_olmes(tmp_path, "m", "arc_challenge:mc::olmes", [1, 0, 1, 1, 0, 1, 1, 1] * 25)
    _fake_olmes(tmp_path, "b", "arc_challenge:mc::olmes", [0, 0, 1, 1, 0, 1, 0, 1] * 25)
    a, b = analysis.instances("m", tmp_path), analysis.instances("b", tmp_path)
    halves = [analysis.half_of("arc_challenge:mc::olmes", i) for i in range(200)]
    assert halves == [analysis.half_of("arc_challenge:mc::olmes", i) for i in range(200)]   # fixed
    assert 70 < halves.count("dev") < 130
    t = "arc_challenge:mc::olmes"
    assert analysis.task_score(a, t) == pytest.approx(75.0)
    dev, test = analysis.task_score(a, t, "dev"), analysis.task_score(a, t, "test")
    n_dev = halves.count("dev")
    assert (dev * n_dev + test * (200 - n_dev)) / 200 == pytest.approx(75.0)
    assert analysis.task_score(a, t, exclude={t: {i for i in range(200) if i % 8 in (1, 4)}}) == pytest.approx(100.0)
    lo, hi = analysis.bootstrap(a, [t], "test", other=b, n=500)
    diff = analysis.task_score(a, t, "test") - analysis.task_score(b, t, "test")
    assert lo <= diff <= hi and lo > 0                       # a beats b on paired instances
    stats = analysis.seed_stats([1.0, 2.0, None, 3.0])
    assert stats["n"] == 3 and stats["mean"] == 2.0 and stats["sd"] == pytest.approx(1.0)


def test_suites_average_like_olmes(tmp_path):
    """Suites average their subtasks as OLMES's primary score does: AGIEval per subtask,
    MMLU-Pro over the pooled instances."""
    analysis._read_suite.cache_clear()
    for task, scores in (("lsat-ar", [1, 0] * 10), ("sat-en", [1] * 60)):
        _fake_olmes(tmp_path, "m", f"agi_eval_{task}:1shot::olmes", scores, f"agi_{task}_full")
        _fake_olmes(tmp_path, "m", f"mmlu_pro_{task}:mc::none", scores, f"pro_{task}_full")
    inst = analysis.instances("m", tmp_path)
    assert analysis.task_score(inst, "agi_eval_english:1shot::olmes") == pytest.approx(75.0)    # (50 + 100) / 2
    assert analysis.task_score(inst, "mmlu_pro:mc::none") == pytest.approx(87.5)               # 70 / 80
    widths = []
    for task, centre in (("agi_eval_english:1shot::olmes", 75.0), ("mmlu_pro:mc::none", 87.5)):
        lo, hi = analysis.bootstrap(inst, [task], None, n=500)
        assert lo < centre < hi
        widths.append(hi - lo)
    assert widths[1] < 0.7 * widths[0]   # pooled: the noisy 20-instance subtask weighs 1/4, not 1/2
