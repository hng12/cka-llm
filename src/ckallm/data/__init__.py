"""Data pipeline: sources -> formats -> tokenised, cached splits -> micro-batch streams.

Extend with @SOURCES.register / @FORMATS.register; datasets are described by
YAML files in configs/data/ and built with scripts/prepare_data.py.
"""

from ckallm.data.batching import MicroBatchStream, PadCollator
from ckallm.data.formats import FORMATS, IGNORE
from ckallm.data.pipeline import build_dataset, load_dataset, processed_dir
from ckallm.data.sources import SOURCES

__all__ = ["FORMATS", "IGNORE", "SOURCES", "MicroBatchStream", "PadCollator",
           "build_dataset", "load_dataset", "processed_dir"]
