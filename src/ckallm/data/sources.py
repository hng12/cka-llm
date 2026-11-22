"""Where raw examples come from. Add a source with @SOURCES.register("name")."""

import datasets

from ckallm.registry import Registry

SOURCES = Registry("data source")


@SOURCES.register("hf")
def hf_source(path: str, split: str = "train", name: str | None = None, revision: str | None = None,
              data_files=None):
    """A Hugging Face Hub dataset, pinned by commit `revision` for reproducibility.
    data_files picks files inside the repo (e.g. one shard of a large corpus)."""
    return datasets.load_dataset(path, name, split=split, revision=revision, data_files=data_files)


@SOURCES.register("files")
def files_source(data_files, builder: str | None = None, split: str = "train"):
    """Local json/jsonl/parquet/csv/text files (builder inferred from the extension)."""
    first = data_files if isinstance(data_files, str) else next(iter(
        data_files.values() if isinstance(data_files, dict) else data_files))
    ext = str(first).rsplit(".", 1)[-1]
    builder = builder or {"jsonl": "json", "txt": "text"}.get(ext, ext)
    return datasets.load_dataset(builder, data_files=data_files, split=split)


def select(ds, num_examples: int | None = None, seed: int = 0, where: dict | None = None):
    """Deterministic subset: optional column filter, then a seeded shuffle and head.

    where: {column: [allowed values]} or {column: {"not": [excluded values]}}
    """
    for col, allowed in (where or {}).items():
        if isinstance(allowed, dict):
            excluded = set(allowed["not"])
            ds = ds.filter(lambda v: v not in excluded, input_columns=col)
        else:
            allowed = set(allowed)
            ds = ds.filter(lambda v: v in allowed, input_columns=col)
    ds = ds.shuffle(seed=seed)
    if num_examples is not None:
        ds = ds.select(range(min(num_examples, len(ds))))
    return ds
