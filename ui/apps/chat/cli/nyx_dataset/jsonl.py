"""Training-Lab JSONL adapter.

The format has no ``split.json`` and must not be made to imitate one. Its
evaluation split is explicit, in this precedence:

1. a ``partition`` field on every record;
2. a companion ``<dataset>.split.json`` sidecar;
3. a seeded, group-level split generated as an explicit experiment choice.

If a record-level partition and a sidecar both exist, both are validated and must
agree for every referenced example; a disagreement fails with the affected ids.
If none of the three applies the adapter refuses and names all three options. It
never falls back to "everything is training": that fallback is the defect this
adapter exists to remove.

Candidate-method semantics are preserved: ``irrelevant_methods`` is derived only
from the record's own ``candidate_methods``, so a method outside that list is
never turned into a negative label, and the external method catalog is never used
to invent one.
"""

from __future__ import annotations

import json

from . import split as splits
from .diagnostics import canonical_method
from .model import (
    EVALUATION,
    JSONL_PARTITION_KINDS,
    TRAIN,
    DatasetError,
    Diagnostic,
    MethodReference,
    NormalizedDataset,
    NormalizedExample,
    Source,
    digest_file,
)

SCHEMA = "nyx.training.example.v1"
PARTITION_FIELD = "partition"


def split_path_for(path):
    return path.with_name(path.name + ".split.json")


def _read_rows(path):
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise DatasetError(f"{path} line {number} is not JSON: {error}") from error
    return rows


def _check_names(assignments, origin):
    for name in sorted(set(assignments.values())):
        if name not in JSONL_PARTITION_KINDS:
            raise DatasetError(
                f"Unknown partition {name!r} in {origin}. Supported: "
                + ", ".join(sorted(JSONL_PARTITION_KINDS))
            )


def _record_assignments(rows, path):
    declared = [row for row in rows if PARTITION_FIELD in row]
    if not declared:
        return None
    if len(declared) != len(rows):
        missing = [str(row.get("id", "?")) for row in rows if PARTITION_FIELD not in row]
        raise DatasetError(
            f"{path} uses a {PARTITION_FIELD} field on some records but not on "
            f"{missing[:5]}. Partial record-level partitioning is not combined with another "
            "authority: set the field on every record or on none."
        )
    assignments = {}
    for row in rows:
        assignments[str(row["id"])] = str(row[PARTITION_FIELD]).strip()
    _check_names(assignments, path)
    return assignments


def _companion(path, options, example_ids):
    companion = options.split_file or split_path_for(path)
    if not companion.is_file():
        return None, None
    document = json.loads(companion.read_text(encoding="utf-8-sig"))
    assignments, record = splits.parse(document, example_ids, companion)
    _check_names(assignments, companion)
    return assignments, record


def _generated(rows, path, options, diagnostics):
    entries = []
    for row in rows:
        example_id = str(row["id"])
        if options.strategy == "group":
            group = row.get(splits.DEFAULT_GROUP_FIELD)
            if group is None or not str(group).strip():
                diagnostics.append(
                    Diagnostic(
                        code="grouping_unavailable",
                        message=(
                            "Leakage-safe grouping information is unavailable: the dataset has "
                            f"no {splits.DEFAULT_GROUP_FIELD}. A record-level split was not "
                            "assumed."
                        ),
                        detail={"example_id": example_id},
                    )
                )
                raise DatasetError(
                    f"Leakage-safe grouping information is unavailable: record {example_id!r} in "
                    f"{path} has no {splits.DEFAULT_GROUP_FIELD}. Add "
                    f"{splits.DEFAULT_GROUP_FIELD} to every record, or choose record-level "
                    "grouping explicitly as an experiment setting (--split-group record)."
                )
            entries.append((example_id, str(group)))
        else:
            entries.append((example_id, example_id))
    assignments, record = splits.generate(
        entries,
        options.seed,
        options.ratio,
        strategy=options.strategy,
        group_field=splits.DEFAULT_GROUP_FIELD,
        dataset=path.name,
    )
    diagnostics.append(
        Diagnostic(
            code="generated_evaluation_split",
            message=(
                "No partition field and no companion split file; a reproducible "
                f"{options.strategy}-level split was generated with seed {options.seed} and "
                f"holdout ratio {options.ratio}."
            ),
            detail={
                "seed": options.seed,
                "strategy": options.strategy,
                "groups": record["groups"],
                "records": record["records"],
                "sidecar": str(split_path_for(path)),
            },
        )
    )
    return assignments, record


def _assignments(rows, path, options, diagnostics):
    example_ids = [str(row["id"]) for row in rows]
    from_records = _record_assignments(rows, path)
    try:
        companion_assignments, companion_record = _companion(path, options, example_ids)
    except DatasetError as error:
        if not options.regenerate:
            raise
        diagnostics.append(
            Diagnostic(
                code="stale_split_ignored",
                message="The existing split file no longer matches the dataset and was replaced.",
                detail={"reason": str(error)},
            )
        )
        companion_assignments, companion_record = None, None

    if from_records is not None and companion_assignments is not None:
        conflicts = sorted(
            example_id
            for example_id in example_ids
            if from_records[example_id] != companion_assignments[example_id]
        )
        if conflicts:
            raise DatasetError(
                f"Partition conflict in {path}: the record-level partition and "
                f"{companion_record['source']} disagree for {len(conflicts)} record(s): "
                f"{conflicts[:10]}. Resolve the split file or the record fields; neither "
                "source silently overrides the other."
            )
        diagnostics.append(
            Diagnostic(
                code="split_sources_agree",
                message="The record-level partitions and the companion split file agree.",
                severity="info",
                detail={"records": len(example_ids)},
            )
        )
        return from_records, companion_record

    if from_records is not None:
        return from_records, {
            "schema": splits.SCHEMA,
            "generated": False,
            "source": "record_field",
            "assignments": from_records,
        }

    if companion_assignments is not None:
        if options.regenerate:
            diagnostics.append(
                Diagnostic(
                    code="split_regenerated",
                    message="An existing split file was replaced because --split-regenerate was set.",
                    detail={"replaced": companion_record["source"]},
                )
            )
        else:
            if options.generate:
                diagnostics.append(
                    Diagnostic(
                        code="existing_split_reused",
                        message=(
                            "A companion split file already exists; it was reused instead of "
                            "generating a new split."
                        ),
                        severity="info",
                        detail={"split": companion_record["source"]},
                    )
                )
            return companion_assignments, companion_record

    if options.generate or options.regenerate:
        return _generated(rows, path, options, diagnostics)

    raise DatasetError(
        f"JSONL dataset {path} has no evaluation partition. Choose one of: "
        f"(1) a '{PARTITION_FIELD}' field on every record; "
        f"(2) a companion split file {split_path_for(path)}; "
        f"(3) generate a reproducible split (--split-generate, optionally --split-seed, "
        "--split-ratio, --split-group). "
        "Nothing was loaded: a JSONL dataset is not treated as 100% training data."
    )


def load(path, options):
    rows = _read_rows(path)
    if not rows:
        raise DatasetError(f"Training dataset {path} is empty")

    dataset = NormalizedDataset()
    diagnostics = dataset.diagnostics
    seen = set()
    for row in rows:
        if row.get("schema") != SCHEMA:
            raise DatasetError(f"Unsupported JSONL schema in {path}: expected {SCHEMA}")
        task_id = str(row.get("id", "")).strip()
        request = str(row.get("request", "")).strip()
        context = str(row.get("context", "")).strip()
        if not task_id or not request:
            raise DatasetError(f"Invalid training example in {path}: missing id or request")
        if task_id in seen:
            raise DatasetError(f"Duplicate training example id {task_id} in {path}")
        seen.add(task_id)

        candidates = row.get("candidate_methods")
        required = row.get("required_method_ids")
        optional = row.get("optional_method_ids")
        if not isinstance(candidates, list) or not isinstance(required, list) or not isinstance(optional, list):
            raise DatasetError(f"Invalid training example structure: {task_id}")
        if row.get("abstain") is True and required:
            raise DatasetError(f"Abstain example has required methods: {task_id}")

        candidate_ids = []
        for candidate in candidates:
            if not isinstance(candidate, dict):
                raise DatasetError(f"Invalid candidate method in {task_id}")
            method_id = str(candidate.get("id", "")).strip()
            title = str(candidate.get("title", "")).strip()
            if not method_id or not title:
                raise DatasetError(f"Candidate method missing id/title in {task_id}")
            candidate_ids.append(method_id)
            previous = dataset.methods.get(method_id)
            if previous is not None and previous.label != title:
                raise DatasetError(f"Conflicting title for {method_id} in {path}")
            dataset.methods[method_id] = MethodReference(
                method_id=method_id,
                label=title,
                content=canonical_method(candidate),
                source="candidate",
            )

        required = [str(item).strip() for item in required]
        optional = [str(item).strip() for item in optional]
        if any(not item for item in required + optional):
            raise DatasetError(f"Empty method id in {task_id}")
        if not set(required + optional) <= set(candidate_ids):
            raise DatasetError(f"Required/optional method missing from candidates in {task_id}")

        # Only the record's own candidate list can produce a negative label.
        irrelevant = [item for item in candidate_ids if item not in set(required) | set(optional)]
        group = row.get(splits.DEFAULT_GROUP_FIELD)
        dataset.add_example(
            NormalizedExample(
                task_id=task_id,
                task=request if not context else f"{context}\n\n{request}",
                required=required,
                optional=optional,
                irrelevant=irrelevant,
                uncertain=[],
                partition=TRAIN,
                scoring_universe=list(candidate_ids),
                abstain=bool(row.get("abstain")),
                group=str(group) if group is not None else None,
                record=row,
            )
        )

    assignments, record = _assignments(rows, path, options, diagnostics)
    for example in dataset.examples:
        example.partition = assignments[example.task_id]
    dataset.partitions = {}
    for example in dataset.examples:
        dataset.partition(example.partition).examples.append(example)
    for part in dataset.partitions.values():
        part.kind = JSONL_PARTITION_KINDS.get(part.name, TRAIN)

    dataset.sources.append(
        Source(
            format="jsonl",
            path=str(path),
            files={path.name: digest_file(path)},
            revision=None,
            review_log=None,
            split=record,
        )
    )
    if not any(part.kind == EVALUATION for part in dataset.partitions.values()):
        raise DatasetError(
            f"JSONL dataset {path} has no evaluation partition after applying its split."
        )
    if record.get("strategy") == "group":
        by_group = {}
        for example in dataset.examples:
            if example.group is None:
                continue
            by_group.setdefault(example.group, set()).add(
                "train" if dataset.partitions[example.partition].kind == TRAIN else "evaluation"
            )
        leaked = sorted(group for group, kinds in by_group.items() if len(kinds) > 1)
        if leaked:
            if record.get("generated"):
                raise DatasetError(
                    f"Group leakage in the generated split for {path}: {leaked[:5]}"
                )
            diagnostics.append(
                Diagnostic(
                    code="group_split_leakage",
                    message="A task_group spans a training and an evaluation partition.",
                    detail={"groups": leaked[:20], "count": len(leaked)},
                )
            )
    return dataset
