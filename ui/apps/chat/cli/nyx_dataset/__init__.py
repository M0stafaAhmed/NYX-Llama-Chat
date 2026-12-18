"""Normalized NYX dataset: one representation, one adapter per source format.

Usage:

    from nyx_dataset import SplitOptions, load_sources
    dataset = load_sources(paths, SplitOptions(generate=True, seed=7, ratio=0.1))
    dataset.evaluation_status()   # {'status': 'not_evaluated', ...} when empty
"""

from .loader import SplitOptions, catalog_summary, load_one, load_sources
from .model import (
    EVALUATED,
    EVALUATION,
    NOT_EVALUATED,
    PARTIALLY_EVALUATED,
    QUARANTINE,
    TRAIN,
    DatasetError,
    Diagnostic,
    MethodReference,
    NormalizedDataset,
    NormalizedExample,
    Partition,
    Source,
)

__all__ = [
    "EVALUATED",
    "EVALUATION",
    "NOT_EVALUATED",
    "PARTIALLY_EVALUATED",
    "QUARANTINE",
    "TRAIN",
    "DatasetError",
    "Diagnostic",
    "MethodReference",
    "NormalizedDataset",
    "NormalizedExample",
    "Partition",
    "Source",
    "SplitOptions",
    "catalog_summary",
    "load_one",
    "load_sources",
]
