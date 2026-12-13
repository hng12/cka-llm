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


def test_curves_give_every_arm_the_same_budget(manifest):
    curves = {r["name"]: r for st in ("curve_sft", "curve_weight", "curve_lr") for r in stage_runs(manifest, st)}
    per_arm = {m: sum(r["method"] == m for r in curves.values()) for m in ("sft", "cka", "cka_mid", "mse")}
    assert per_arm == {"sft": 7, "cka": 7, "cka_mid": 7, "mse": 7}
    assert {r["weight"] for r in curves.values() if r["method"] == "mse" and r["lr"] == 3e-5} == \
        {0.024, 0.08, 0.24, 0.8, 2.4}
    earlier = {r["name"] for st in ("noise_floor", "lr") for r in stage_runs(manifest, st)}
    assert len(earlier & set(curves)) == 6       # stage I-II seed-0 runs are reused, not retrained
    check_controlled(list(curves.values()))


def test_anchor_stream_is_part_of_the_method_but_the_sft_data_stays_controlled(manifest):
    manifest["methods"]["cka_pt"].pop("lambda_ref", None)
    with pytest.raises(SystemExit, match="no lambda_ref for cka_pt"):   # skipped until calibrated
        stage_runs(manifest, "curve_pt")
    manifest["methods"]["cka_pt"]["lambda_ref"] = 5.0
    pt = stage_runs(manifest, "curve_pt")
    assert [(r["c"], r["weight"]) for r in pt] == [(0.03, 0.15), (0.1, 0.5), (0.3, 1.5), (1, 5.0), (3, 15.0)]
    assert pt[0]["cfg"]["losses"][1]["stream"] == "anchor" and pt[0]["cfg"]["data"]["anchor"].endswith("c4_train.yaml")
    sft = stage_runs(manifest, "curve_sft")
    check_controlled(sft + pt)
    pt[0]["cfg"]["data"]["train"] = "configs/data/tulu3_sft_100k.yaml"
    with pytest.raises(SystemExit, match="differs"):
        check_controlled(sft + pt)


def test_final_stage_needs_per_arm_selections(manifest):
    manifest["selected"] = {}    # no choices yet (the committed manifest holds the ones made after stage III)
    with pytest.raises(SystemExit, match=r"selected.lr \(sft, cka, cka_mid, mse\)"):
        stage_runs(manifest, "final")
    manifest["selected"]["lr"] = {"sft": 2e-5, "cka": 3e-5, "cka_mid": 3e-5, "mse": 1.5e-5}
    with pytest.raises(SystemExit, match=r"selected.c \(cka, cka_mid, mse\)"):
        stage_runs(manifest, "final")
    manifest["selected"]["c"] = {"cka": 0.1, "cka_mid": 0.3, "mse": 1}
    final = stage_runs(manifest, "final")
    assert len(final) == 12
    assert {(r["method"], r["lr"]) for r in final} == {("sft", 2e-5), ("cka", 3e-5), ("cka_mid", 3e-5), ("mse", 1.5e-5)}
    # selections never change what the finished stages were
    assert {r["lr"] for r in stage_runs(manifest, "noise_floor")} == {3e-5}


def _script(name):
    import importlib.util
    spec_ = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(module)
    return module


def test_resume_relaunches_died_runs_a_bounded_number_of_times(manifest, tmp_path, monkeypatch, capsys):
    exp = _script("experiment")
    ckpts, results = tmp_path / "ckpts", tmp_path / "results"
    for attr, value in (("CHECKPOINTS", ckpts), ("RESULTS", results), ("ROOT", tmp_path), ("MIN_FREE_GB", 0),
                        ("MIN_FREE_FILES", 0)):
        monkeypatch.setattr(exp, attr, value)
    submitted, queue = [], set()
    monkeypatch.setattr(exp, "sbatch", lambda args: submitted.append(args[0]) or str(len(submitted)))
    monkeypatch.setattr(exp, "queued", lambda: set(queue))
    path = tmp_path / "m.yaml"
    path.write_text(yaml.safe_dump(manifest))
    done, died, never, running = [r["name"] for r in stage_runs(manifest, "curve_weight") if r["method"] == "mse"][:4]
    (ckpts / done / "final").mkdir(parents=True)
    (ckpts / done / "final" / "ckallm_run.json").write_text("{}")
    (ckpts / died / "checkpoints" / "step_0001000").mkdir(parents=True)
    (ckpts / died / "checkpoints" / "step_0002000.partial").mkdir()     # a save the job died in
    (ckpts / died / "metrics.jsonl").write_text(json.dumps({"step": 1010}) + "\n")
    queue.add(f"train-{running}")
    record = results / "experiments" / "main" / "submissions.jsonl"
    record.parent.mkdir(parents=True)
    record.write_text("".join(json.dumps({"run": n, "stage": "curve_weight"}) + "\n" for n in (done, died, never, running)))

    def resume():
        monkeypatch.setattr("sys.argv", ["experiment.py", str(path), "resume"])
        exp.main()
        return capsys.readouterr().out

    resume()
    assert submitted == [f"--job-name=train-{died}", f"--job-name=train-{never}"]   # not the finished or queued
    assert json.loads((record.parent / "resume_attempts.json").read_text()) == {f"{died}@1000": 1, f"{never}@0": 1}
    assert json.loads(record.read_text().splitlines()[-1])["resumed_from"] == f"{never}@0"
    resume()
    assert len(submitted) == 4                                         # second attempt
    out = resume()
    assert len(submitted) == 4 and out.count("NEEDS ATTENTION") == 2   # no third attempt from the same checkpoint
    (ckpts / died / "checkpoints" / "step_0003000").mkdir()           # it progressed: a new budget
    resume()
    assert submitted[-1] == f"--job-name=train-{died}"
    monkeypatch.setattr(exp, "MIN_FREE_GB", 10**9)
    (ckpts / died / "checkpoints" / "step_0004000").mkdir()
    n = len(submitted)
    assert "GB and" in resume() and len(submitted) == n               # never resumes onto a full disk
    monkeypatch.setattr(exp, "MIN_FREE_GB", 0)
    monkeypatch.setattr(exp, "MIN_FREE_FILES", 10**12)
    assert "files free" in resume() and len(submitted) == n           # nor onto a full file quota
    monkeypatch.setattr(exp, "MIN_FREE_FILES", 0)
    (tmp_path / "HOLD").touch()
    assert "HOLD" in resume() and len(submitted) == n


def test_paused_runs_wait_until_continued(manifest, tmp_path, monkeypatch, capsys):
    exp = _script("experiment")
    ckpts = tmp_path / "ckpts"
    for attr, value in (("CHECKPOINTS", ckpts), ("RESULTS", tmp_path / "results"), ("ROOT", tmp_path),
                        ("MIN_FREE_GB", 0), ("MIN_FREE_FILES", 0)):
        monkeypatch.setattr(exp, attr, value)
    submitted, queue = [], set()
    monkeypatch.setattr(exp, "sbatch", lambda args: submitted.append(args[0]) or str(len(submitted)))
    monkeypatch.setattr(exp, "queued", lambda: set(queue))
    path = tmp_path / "m.yaml"
    path.write_text(yaml.safe_dump(manifest))

    def run(*argv):
        monkeypatch.setattr("sys.argv", ["experiment.py", str(path), *argv])
        exp.main()
        return capsys.readouterr().out

    run("submit", "curve_weight", "--only", "mse", "--pause-at", "3358")
    names = [r["name"] for r in stage_runs(manifest, "curve_weight") if r["method"] == "mse"]
    assert len(submitted) == 5 and all((ckpts / n / "PAUSE_AT").read_text() == "3358\n" for n in names)
    paused, died = names[:2]
    (ckpts / paused / "checkpoints" / "step_0003358").mkdir(parents=True)
    (ckpts / died / "checkpoints" / "step_0001000").mkdir(parents=True)     # died before its pause step
    assert exp.status(paused, set()).startswith("paused 3358")
    run("resume")
    assert submitted[5:] == [f"--job-name=train-{n}" for n in names if n != paused]   # not the paused one
    with pytest.raises(SystemExit, match="not paused"):
        run("continue", died)
    run("continue", paused, "--pause-at", "6717")
    assert submitted[-2:] == [f"--job-name=train-{paused}", "slurm/keeper.sbatch"]   # + a keeper if none queued
    assert (ckpts / paused / "PAUSE_AT").read_text() == "6717\n"
    assert not exp.status(paused, set()).startswith("paused")    # its checkpoint is short of the new step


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


def test_curve_frontier_matched_level_and_final_choice():
    """The pre-registered stage III analysis (scripts/report.py) on hand-made curves."""
    import importlib.util
    spec_ = importlib.util.spec_from_file_location("report", ROOT / "scripts" / "report.py")
    report = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(report)
    pts = [(48.5, 45.8, "a"), (49.6, 42.2, "b"), (50.6, 45.2, "c"), (47.0, 45.5, "d")]
    assert [p[2] for p in report.frontier(pts)] == ["a", "c"]          # b and d are beaten on both
    assert report.interpolate(report.frontier(pts), 49.55) == pytest.approx(45.5)
    assert report.interpolate(report.frontier(pts), 51.0) is None

    manifest = {"methods": {"sft": {}, "cka": {}}}
    runs, final = [], {}
    for name, method, lr, c, learning, retention in [
            ("s1", "sft", 1e-5, None, 46.0, 46.5), ("s2", "sft", 2e-5, None, 49.0, 45.6),
            ("s3", "sft", 3e-5, None, 50.7, 45.2), ("k1", "cka", 3e-5, 1.0, 45.0, 46.9),
            ("k2", "cka", 3e-5, 0.1, 48.8, 46.0), ("k3", "cka", 3e-5, 0.03, 49.6, 45.4),
            ("p1", "cka_pt", 3e-5, 0.3, 47.0, 46.2)]:
        stage = "curve_pt" if method == "cka_pt" else "curve_weight" if c else "curve_sft"
        runs.append({"name": name, "method": method, "lr": lr, "c": c, "weight": c, "seed": 0, "stages": [stage]})
        final[name] = {"learning": learning, "retention": retention, "retention_heldout": retention - 10}
    lines, (_, _, lstar, extra) = report.curve_section(manifest, runs, final)
    assert lstar == pytest.approx(49.6)          # CKA's best learning < SFT's; the extra arm's 47.0 is not counted
    assert [p[2]["name"] for p in extra["cka_pt"]] == ["p1"]
    text = "\n".join(lines)
    # learning >= 49.1: SFT's best retention is s3 (s2 learns 49.0); CKA's is k3 (k2 learns 48.8)
    assert "`selected.lr.sft: 3e-05`" in text and "`selected.c.cka: 0.03`" in text
    assert "| cka_pt (extra) | 3e-05 | 0.30 |" in text and "selected.c.cka_pt" not in text


def test_extra_evaluations_start_at_a_step_and_kept_snapshots_survive_prune(tmp_path, monkeypatch, capsys):
    exp = _script("experiment")
    m = {"common": {"auto_eval": {"jobs": ["--group retention"], "jobs_from_step": {3358: ["--group learning"]}}}}
    assert exp.eval_jobs(m, final=False, step=2939) == [["--group", "retention"]]
    assert exp.eval_jobs(m, final=False, step=3358) == [["--group", "retention"], ["--group", "learning"]]
    assert exp.eval_jobs(m, final=True) == [["--group", "retention"], ["--group", "learning"]]
    # The repetition experiment keeps its midpoint weights (configs/experiments/dip.yaml: keep_snapshots).
    ckpts = tmp_path / "ckpts"
    for step in (2939, 3358):
        d = ckpts / "dip-sft_rep-lr3e-05-s0" / "snapshots" / f"step_{step:07d}"
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}")
        (d / "model.safetensors").write_text("")
    monkeypatch.setattr(exp, "CHECKPOINTS", ckpts)
    monkeypatch.setattr(exp, "checkpoint_dir",
                        lambda model: ckpts / model.split("@")[0] / "snapshots" / f"step_{int(model.split('@')[1]):07d}")
    monkeypatch.setattr(exp, "queued", lambda: set())
    monkeypatch.setattr(exp, "eval_done", lambda model, args: True)
    monkeypatch.setattr("sys.argv", ["experiment.py", "configs/experiments/dip.yaml", "prune", "--dry-run"])
    exp.main()
    out = capsys.readouterr().out
    assert "would delete weights of dip-sft_rep-lr3e-05-s0@2939" in out
    assert "@3358" not in out
