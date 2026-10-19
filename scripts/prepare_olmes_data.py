"""Download every dataset the OLMES suites need and write a manifest of them.

Builds all task requests without a model (OLMES's "no model" mode), which
fetches the data into node-local staging; copies the result into the project
caches with parallel writers (this NFS creates files at ~2.5/s serially); and
writes data/eval/olmes_manifest.json describing every task's data.

    source envs/olmes/activate.sh
    python scripts/prepare_olmes_data.py
    python scripts/prepare_olmes_data.py --suites <tasks...> --manifest olmes_manifest_instruct.json
"""

import argparse
import json
import os
import shutil
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITES = ["core_9mcqa::olmes", "mmlu:mc::olmes", "olmo_2_generative::olmes", "olmo_2_heldout::olmes"]


def parallel_copy(src: Path, dst: Path, workers: int = 32) -> int:
    """Copy a tree (files, relative symlinks) into dst, skipping what exists."""
    dirs, leaves = [], []
    for d, subdirs, files in os.walk(src):
        rel = Path(d).relative_to(src)
        dirs.append(rel)
        for name in subdirs + files:
            p = Path(d) / name
            if p.is_symlink() or p.is_file():
                leaves.append(rel / name)
    by_depth = defaultdict(list)
    for rel in dirs:
        by_depth[len(rel.parts)].append(dst / rel)

    def copy(rel: Path) -> int:
        s, t = src / rel, dst / rel
        if t.exists() or t.is_symlink():
            return 0
        if s.is_symlink():
            os.symlink(os.readlink(s), t)
        else:
            shutil.copy2(s, t)
        return 1

    with ThreadPoolExecutor(workers) as ex:
        for depth in sorted(by_depth):  # parents before children
            list(ex.map(lambda p: p.mkdir(exist_ok=True), by_depth[depth]))
        return sum(ex.map(copy, leaves))


def dataset_commit(hub: Path, repo: str) -> str | None:
    ref = hub / f"datasets--{repo.replace('/', '--')}" / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--staging", default=f"/tmp/{os.environ['USER']}/olmes_data_staging")
    p.add_argument("--suites", nargs="+", default=SUITES)
    p.add_argument("--manifest", default="olmes_manifest.json", help="file name under data/eval/")
    args = p.parse_args()
    staging = Path(args.staging)
    requests = staging / "requests"
    shutil.rmtree(requests, ignore_errors=True)

    env = dict(os.environ, HF_HOME=str(staging / "hf_home"), HF_HUB_OFFLINE="0", HF_DATASETS_OFFLINE="0")
    for var in ("HF_HUB_CACHE", "HF_DATASETS_CACHE", "HF_MODULES_CACHE"):
        env.pop(var, None)
    subprocess.run(["python", "-m", "oe_eval.launch", "--task", *args.suites, "--output-dir", str(requests)],
                   env=env, check=True)

    # Raw dataset repos share the project hub cache with the model weights; the
    # prepared Arrow data gets its own cache because the training env's newer
    # `datasets` writes cache metadata that OLMES's datasets 3.x can't read.
    hf = staging / "hf_home"
    targets = {hf / "hub": Path(os.environ["HF_HUB_CACHE"]),
               hf / "datasets": Path(os.environ["HF_DATASETS_CACHE"]),
               hf / "modules": Path(os.environ["HF_MODULES_CACHE"])}
    for src, dst in targets.items():
        dst.mkdir(parents=True, exist_ok=True)
        print(f"copied {parallel_copy(src, dst)} new files {src} -> {dst}")

    tasks = {}
    for metrics in sorted(requests.glob("task-*-metrics.json")):
        cfg = json.loads(metrics.read_text())["task_config"]
        reqs = metrics.with_name(metrics.name.replace("-metrics.json", "-requests.jsonl"))
        docs = {json.loads(line)["doc_id"] for line in reqs.open()}
        repo = cfg.get("dataset_path")
        tasks[cfg["metadata"]["alias"]] = {
            "dataset": repo,
            "config": cfg.get("dataset_name"),
            "dataset_commit": dataset_commit(targets[hf / "hub"], repo) if repo else None,
            "split": cfg["split"],
            "instances": len(docs),
            "limit": cfg.get("limit"),
            "subsample_seed": cfg.get("random_subsample_seed"),
            "num_shots": cfg["num_shots"],
            "fewshot_source": cfg.get("fewshot_source"),
            "primary_metric": cfg.get("primary_metric"),
        }
    out = ROOT / "data" / "eval" / args.manifest
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"suites": args.suites, "tasks": tasks}, indent=1) + "\n")
    print(f"{len(tasks)} tasks -> {out}")


if __name__ == "__main__":
    main()
