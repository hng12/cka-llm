"""scripts/train_pack.py with a stand-in for scripts/train.py: signal forwarding,
exit-code aggregation, failure bookkeeping and finished runs (the HOLD switch is
tested in test_sanity.py: creating the real ROOT/HOLD here would pause live jobs)."""

import json
import os
import signal
import subprocess
import sys
import time

import pytest

from ckallm.paths import CHECKPOINTS, ROOT

FAKE = '''
import signal, sys, time, pathlib
name, mode = sys.argv[1], sys.argv[2]
pathlib.Path(sys.argv[3]).joinpath(name).write_text("started")
signal.signal(signal.SIGUSR1, lambda *a: sys.exit(75))   # the trainer: checkpoint, exit 75
if mode == "fail":
    sys.exit(1)
if mode == "oom":
    print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB", flush=True)
    sys.exit(1)
if mode == "done":
    sys.exit(0)
time.sleep(60)
'''


def run_pack(tmp_path, runs, signal_after=None):
    fake = tmp_path / "fake_train.py"
    fake.write_text(FAKE)
    pack = tmp_path / "pack.json"
    pack.write_text(json.dumps({"runs": [{"name": n, "args": [n, mode, str(tmp_path)]} for n, mode in runs]}))
    env = {**os.environ, "CKALLM_TRAIN_SCRIPT": str(fake), "CKALLM_PACK_STAGGER": "0", "CKALLM_PACK_POLL": "0.2",
           "SLURM_JOB_ID": f"test{os.getpid()}"}
    proc = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "train_pack.py"), str(pack)], env=env, cwd=ROOT)
    if signal_after is not None:
        deadline = time.time() + 30
        while not all((tmp_path / n).exists() for n, _ in runs) and time.time() < deadline:
            time.sleep(0.1)
        time.sleep(signal_after)
        proc.send_signal(signal.SIGUSR1)
    rc = proc.wait(timeout=60)
    state = json.loads(pack.with_suffix(".state.json").read_text()) if pack.with_suffix(".state.json").exists() else {}
    return rc, state


@pytest.fixture(autouse=True)
def cleanup_logs():
    yield
    for f in (ROOT / "logs").glob(f"train-pack-unit-*-test{os.getpid()}.out"):
        f.unlink()


def test_signal_reaches_every_run_and_pack_asks_for_resubmission(tmp_path):
    rc, state = run_pack(tmp_path, [("pack-unit-a", "long"), ("pack-unit-b", "long")], signal_after=0.5)
    assert rc == 75 and state["history"][-1]["codes"] == {"pack-unit-a": 75, "pack-unit-b": 75}
    assert state["failed"] == {}


def test_failures_are_recorded_and_not_retried(tmp_path):
    rc, state = run_pack(tmp_path, [("pack-unit-a", "done"), ("pack-unit-b", "fail")])
    assert rc == 1 and list(state["failed"]) == ["pack-unit-b"]
    (tmp_path / "pack-unit-b").unlink()
    rc, state = run_pack(tmp_path, [("pack-unit-a", "done"), ("pack-unit-b", "fail")])   # resubmitted pack
    assert not (tmp_path / "pack-unit-b").exists()          # the failed run is not started again


def test_finished_runs_are_skipped(tmp_path):
    final = CHECKPOINTS / "pack-unit-a" / "final"
    final.mkdir(parents=True)
    (final / "ckallm_run.json").write_text("{}")
    try:
        rc, _ = run_pack(tmp_path, [("pack-unit-a", "long"), ("pack-unit-b", "done")])
        assert rc == 0 and not (tmp_path / "pack-unit-a").exists() and (tmp_path / "pack-unit-b").exists()
    finally:
        (final / "ckallm_run.json").unlink()
        final.rmdir()
        final.parent.rmdir()


def test_out_of_memory_is_retried_twice(tmp_path):
    runs = [("pack-unit-a", "done"), ("pack-unit-b", "oom")]
    rc, state = run_pack(tmp_path, runs)
    assert rc == 75 and list(state["failed"]) == ["pack-unit-b"]       # resubmit: the OOM run gets a retry
    for attempt in (1, 2):
        (tmp_path / "pack-unit-b").unlink()
        rc, state = run_pack(tmp_path, runs)
        assert (tmp_path / "pack-unit-b").exists() and state["oom_retries"]["pack-unit-b"] == attempt
    assert rc == 1                                                      # retries used up: a real failure
    (tmp_path / "pack-unit-b").unlink()
    run_pack(tmp_path, runs)
    assert not (tmp_path / "pack-unit-b").exists()
