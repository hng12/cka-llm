"""OLMES helpers: model lookup and every-instance score selection (no GPU, no OLMES env)."""

import json

import pytest

from ckallm.benchmarks import olmes


def test_model_entry_registry_and_finished_runs(tmp_path, monkeypatch):
    assert olmes.model_entry("base")["revision"].startswith("f83cd641")
    monkeypatch.setattr(olmes, "CHECKPOINTS", tmp_path)
    with pytest.raises(KeyError):
        olmes.model_entry("lam-cka-c1-s0")                     # not finished yet
    (tmp_path / "lam-cka-c1-s0" / "final").mkdir(parents=True)
    (tmp_path / "lam-cka-c1-s0" / "final" / "config.json").write_text("{}")
    entry = olmes.model_entry("lam-cka-c1-s0")
    args = olmes.launch_args("lam-cka-c1-s0", "ifeval::tulu", tmp_path / "out")
    assert args[:2] == ["--model", str(tmp_path / "lam-cka-c1-s0" / "final")] and entry["role"] == "ours"


def test_full_scores_never_mix_in_subsamples(tmp_path):
    def suite(name, alias, score):
        (tmp_path / "m" / name).mkdir(parents=True)
        (tmp_path / "m" / name / "metrics.json").write_text(json.dumps(
            {"tasks": [{"alias": alias, "metrics": {"primary_score": score}, "num_instances": 1}]}))
    suite("core_9mcqa__olmes", "arc_easy::olmes", 0.70)           # 1000-instance subsample
    suite("mmlu_mc__olmes", "mmlu:mc::olmes", 0.44)               # never subsampled
    suite("olmo_2_generative__olmes", "naturalqs::olmes", 0.20)   # subsample, no --full run
    suite("core_9mcqa__olmes_full", "arc_easy::olmes", 0.76)
    scores = olmes.full_scores("m", root=tmp_path)
    assert {k: round(v["score"], 1) for k, v in scores.items()} == {"arc_easy::olmes": 76.0, "mmlu:mc::olmes": 44.0}
