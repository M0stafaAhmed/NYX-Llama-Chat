"""Historical bundle adapter.

A bundle is an experiment package, not a flat training file: ``split.json`` names
the partitions, ``methods.json`` carries the method representations,
``review-log.json`` carries the review evidence and every row of
``reviewed.jsonl`` carries its reviewed-record fields and its
``source_revision``. All of that is preserved here.

Checks that make a bundle internally inconsistent still fail loudly. Checks that
are about *identity* (revision, declared counts, holdout size) are diagnostics:
they are reported and the partitions still load.
"""

from __future__ import annotations

import json

from .diagnostics import METHOD_IDENTIFIER, canonical_method
from .model import (
    BUNDLE_PARTITION_KINDS,
    DatasetError,
    Diagnostic,
    MethodReference,
    NormalizedDataset,
    NormalizedExample,
    Source,
    digest_file,
)

REQUIRED_FILES = ("reviewed.jsonl", "methods.json", "split.json", "review-log.json")
LABEL_FIELDS = ("required_methods", "optional_methods", "irrelevant_methods", "uncertain_methods")


def _rows(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def load(root):
    missing = [name for name in REQUIRED_FILES if not (root / name).is_file()]
    if missing:
        raise DatasetError(f"Dataset bundle {root} is missing: {', '.join(missing)}")

    manifest = json.loads((root / "split.json").read_text(encoding="utf-8-sig"))
    methods = json.loads((root / "methods.json").read_text(encoding="utf-8-sig"))
    review_log = json.loads((root / "review-log.json").read_text(encoding="utf-8-sig"))
    rows = _rows(root / "reviewed.jsonl")
    if not rows:
        raise DatasetError(f"Dataset bundle {root} has no reviewed records")

    for key in ("assignments", "permanent_holdout"):
        if key not in manifest:
            raise DatasetError(f"Split manifest in {root} has no {key}")

    assignment = {str(key): str(value) for key, value in manifest["assignments"].items()}
    held = set(manifest["permanent_holdout"])
    task_ids = [str(row.get("task_id", "")) for row in rows]
    if len(set(task_ids)) != len(task_ids):
        raise DatasetError(f"Duplicate task IDs in {root}")
    if set(assignment) != set(task_ids):
        raise DatasetError(
            f"Task ID mismatch in {root}: the split manifest and reviewed.jsonl disagree"
        )

    dataset = NormalizedDataset()
    dataset.methods = {
        str(method_id): MethodReference(
            method_id=str(method_id),
            label=str(value)[:120],
            content=canonical_method(value),
            source="bundle",
        )
        for method_id, value in methods.items()
    }
    source = Source(
        format="bundle",
        path=str(root),
        files={name: digest_file(root / name) for name in REQUIRED_FILES},
        revision=manifest.get("revision"),
        review_log=review_log,
        split={
            "schema": manifest.get("schema", manifest.get("schema_version")),
            "revision": manifest.get("revision"),
            "permanent_holdout": len(held),
            "declared_counts": manifest.get("counts"),
            "assignments": assignment,
        },
    )
    dataset.sources.append(source)

    if held & set(methods):
        raise DatasetError(f"Permanent holdout methods appear in methods.json in {root}")

    for row in rows:
        task_id = str(row.get("task_id", ""))
        for field_name in ("task", "routing_status", "source_revision") + LABEL_FIELDS:
            if field_name not in row:
                raise DatasetError(f"Reviewed record {task_id} has no {field_name}")
        flat = [method for field_name in LABEL_FIELDS for method in row[field_name]]
        if len(flat) != len(set(flat)):
            raise DatasetError(f"A method appears in two label fields: {task_id}")
        if not set(row["hard_negative_methods"]) <= set(row["irrelevant_methods"]):
            raise DatasetError(f"Hard negatives are not a subset of irrelevant methods: {task_id}")
        if bool(row["required_methods"]) != (row["routing_status"] == "IN_SCOPE"):
            raise DatasetError(f"Routing status disagrees with required methods: {task_id}")
        if set(flat) & held:
            raise DatasetError(f"A permanent holdout method carries a label: {task_id}")
        partition = assignment[task_id]
        if partition not in BUNDLE_PARTITION_KINDS:
            raise DatasetError(f"Unknown partition {partition!r} in {root}")
        if partition != "quarantine" and not set(flat) <= set(methods):
            raise DatasetError(f"Missing method representation for a labelled method: {task_id}")
        if partition == "train" and row["routing_status"] not in ("IN_SCOPE", "GENERAL"):
            raise DatasetError(f"A quarantined route is in the train partition: {task_id}")
        if row.get("anchor_method") and row["anchor_method"] not in row["required_methods"]:
            raise DatasetError(f"Anchor method is not required: {task_id}")

        example = NormalizedExample(
            task_id=task_id,
            task=str(row["task"]),
            required=[str(item) for item in row["required_methods"]],
            optional=[str(item) for item in row["optional_methods"]],
            irrelevant=[str(item) for item in row["irrelevant_methods"]],
            uncertain=[str(item) for item in row["uncertain_methods"]],
            partition=partition,
            scoring_universe=sorted(set(flat)),
            group=str(row.get("task_group")) if row.get("task_group") is not None else None,
            source_revision=str(row["source_revision"]),
            record=row,
        )
        dataset.add_example(example)

    # A bundle declares its experiment partitions even when one of them is empty,
    # so an empty holdout is visible as ``not_evaluated`` rather than absent.
    for name in BUNDLE_PARTITION_KINDS:
        dataset.partition(name)
    for part in dataset.partitions.values():
        part.kind = BUNDLE_PARTITION_KINDS.get(part.name, part.kind)

    # Identity findings. Reported, never a reason to refuse the bundle.
    declared_revision = manifest.get("revision")
    row_revisions = {example.source_revision for example in dataset.examples}
    if row_revisions != {declared_revision}:
        dataset.diagnostics.append(
            Diagnostic(
                code="bundle_revision_drift",
                message="Reviewed records carry a source_revision the manifest does not declare.",
                detail={
                    "manifest_revision": declared_revision,
                    "record_revisions": sorted(item for item in row_revisions if item),
                },
            )
        )
    declared_counts = manifest.get("counts")
    if declared_counts is not None:
        actual = dataset.partition_counts()
        comparable = {
            name: {key: value for key, value in counts.items() if key != "kind"}
            for name, counts in actual.items()
        }
        if comparable != declared_counts:
            dataset.diagnostics.append(
                Diagnostic(
                    code="bundle_count_drift",
                    message="The split manifest's declared counts differ from the reviewed records.",
                    detail={"declared": declared_counts, "actual": comparable},
                )
            )
    if len(held) != 32:
        dataset.diagnostics.append(
            Diagnostic(
                code="bundle_holdout_size",
                message="The permanent holdout does not contain 32 methods.",
                severity="info",
                detail={"permanent_holdout": len(held)},
            )
        )
    groups = manifest.get("groups") or {}
    if groups:
        if set(groups) != set(assignment):
            raise DatasetError(f"Group assignment mismatch in {root}")
        by_group = {}
        for task_id, group in groups.items():
            by_group.setdefault(str(group), set()).add(assignment[task_id])
        leaked = {
            group: sorted(partitions)
            for group, partitions in by_group.items()
            if "train" in partitions and len(partitions) > 1
        }
        if leaked:
            raise DatasetError(f"Group leakage in {root}: {sorted(leaked)}")
    for row in rows:
        if METHOD_IDENTIFIER.search(str(row["task"])):
            dataset.diagnostics.append(
                Diagnostic(
                    code="method_identifier_in_task",
                    message="A task text contains a method identifier.",
                    detail={"task_id": row["task_id"]},
                )
            )
            break
    for method_id, value in methods.items():
        if METHOD_IDENTIFIER.search(str(value)):
            dataset.diagnostics.append(
                Diagnostic(
                    code="method_identifier_in_representation",
                    message="A method representation contains a method identifier.",
                    detail={"method_id": method_id},
                )
            )
            break

    return dataset
