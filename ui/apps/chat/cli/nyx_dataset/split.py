"""Reproducible, group-level evaluation splits for Training-Lab JSONL datasets.

The assignment is a pure function of the seed, the grouping field and the record
ids: it does not depend on file order, on the machine or on the run. Two runs with
the same dataset, seed and configuration therefore produce the same split, and
the split a run used is written beside the dataset so a later run reuses it
instead of resampling.

Splitting is group-level by default. Every record sharing a ``task_group`` lands
in the same partition, so a generated holdout cannot leak a sibling record of a
training task. Record-level grouping exists only as an explicit experiment
setting and is recorded in the split metadata as such.
"""

from __future__ import annotations

import hashlib
import json

from .model import JSONL_PARTITION_KINDS, DatasetError

SCHEMA = "nyx.dataset.split.v1"
ALGORITHM = "sha256-order-v1"
DEFAULT_RATIO = 0.20
TARGET_HOLDOUT_GROUPS = 16
DEFAULT_GROUP_FIELD = "task_group"
HOLDOUT = "holdout"
TRAIN = "train"


def order_key(seed, value):
    return hashlib.sha256(f"{int(seed)}:{value}".encode("utf-8")).hexdigest()


def generate(entries, seed, ratio, strategy="group", group_field=DEFAULT_GROUP_FIELD, dataset=None):
    """Split ``entries`` (``[(example_id, group)]``) into train and holdout groups."""

    if strategy not in ("group", "record"):
        raise DatasetError(f"Unknown split strategy {strategy!r}; expected group or record.")
    if not 0 < ratio < 1:
        raise DatasetError(f"Holdout ratio must be greater than 0 and less than 1; got {ratio!r}.")

    groups = {}
    for example_id, group in entries:
        if group is None or not str(group).strip():
            raise DatasetError(
                "Leakage-safe grouping information is unavailable: record "
                f"{example_id!r} has no {group_field}. Supply {group_field} on every record, "
                "or choose record-level grouping explicitly as an experiment setting "
                "(--split-group record)."
            )
        groups.setdefault(str(group).strip(), []).append(example_id)

    names = sorted(groups)
    if len(names) < 2:
        raise DatasetError(
            f"A generated evaluation split needs at least two groups; this dataset has {len(names)}."
        )
    count = round(len(names) * ratio)
    count = max(1, min(len(names) - 1, count))
    ordered = sorted(names, key=lambda name: order_key(seed, name))
    holdout = set(ordered[:count])

    assignments = {}
    for group in names:
        partition = HOLDOUT if group in holdout else TRAIN
        for example_id in groups[group]:
            assignments[example_id] = partition

    holdout_records = sum(len(groups[group]) for group in holdout)
    record = {
        "schema": SCHEMA,
        "generated": True,
        "dataset": str(dataset) if dataset else None,
        "seed": int(seed),
        "strategy": strategy,
        "group_field": group_field if strategy == "group" else None,
        "algorithm": ALGORITHM,
        "parameters": {"holdout_ratio": ratio},
        "groups": {
            "total": len(names),
            "holdout": len(holdout),
            "train": len(names) - len(holdout),
            "target_holdout": TARGET_HOLDOUT_GROUPS,
            "limited_confidence": len(holdout) < TARGET_HOLDOUT_GROUPS,
        },
        "records": {
            "total": len(entries),
            "holdout": holdout_records,
            "train": len(entries) - holdout_records,
        },
        "assignments": assignments,
    }
    return assignments, record


def parse(document, example_ids, origin):
    """Read a companion split file and check it covers exactly these examples.

    The document is validated before it is used: the schema must be this
    version's, ``assignments`` must be an object mapping example ids to supported
    partition names. An unknown schema is refused rather than read as v1, because
    a newer document can mean something this build would silently misread.
    """

    if not isinstance(document, dict):
        raise DatasetError(
            f"Split file {origin} must contain a JSON object; got "
            f"{type(document).__name__}."
        )
    schema = document.get("schema")
    if schema != SCHEMA:
        raise DatasetError(
            f"Unsupported split schema in {origin}: {schema!r}. This build reads {SCHEMA} "
            "only, so a document with another schema is refused instead of being read as "
            "v1. Regenerate the split with --split-regenerate, or write a document with "
            f"schema {SCHEMA}."
        )
    raw = document.get("assignments")
    if not isinstance(raw, dict):
        raise DatasetError(
            f"Split file {origin} has no assignments object: 'assignments' must be a JSON "
            f"object mapping example id to partition; got {type(raw).__name__}."
        )
    if not raw:
        raise DatasetError(f"Split file {origin} assigns no records; 'assignments' is empty.")

    assignments = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise DatasetError(
                f"Split file {origin} has an invalid record id {key!r}; every assignment key "
                "must be a non-empty example id."
            )
        if not isinstance(value, str) or value.strip() not in JSONL_PARTITION_KINDS:
            raise DatasetError(
                f"Split file {origin} assigns {key!r} to unsupported partition {value!r}. "
                "Supported partitions: " + ", ".join(sorted(JSONL_PARTITION_KINDS)) + "."
            )
        assignments[key.strip()] = value.strip()

    missing = sorted(set(example_ids) - set(assignments))
    extra = sorted(set(assignments) - set(example_ids))
    if missing or extra:
        detail = []
        if missing:
            detail.append(
                f"{len(missing)} record(s) in the dataset have no partition: {missing[:5]}"
            )
        if extra:
            detail.append(
                f"{len(extra)} assignment(s) name a record the dataset does not contain: {extra[:5]}"
            )
        raise DatasetError(
            f"Split file {origin} does not match the dataset: " + "; ".join(detail)
            + ". The dataset changed underneath the split; generate a new split explicitly "
            "(--split-regenerate) or update the split file."
        )
    return assignments, {
        "schema": SCHEMA,
        "generated": bool(document.get("generated", False)),
        "dataset": document.get("dataset"),
        "seed": document.get("seed"),
        "strategy": document.get("strategy"),
        "group_field": document.get("group_field"),
        "parameters": document.get("parameters"),
        "groups": document.get("groups"),
        "records": document.get("records"),
        "algorithm": document.get("algorithm"),
        "source": str(origin),
        "assignments": assignments,
    }


def dump(document):
    return json.dumps(document, indent=2, sort_keys=True) + "\n"
