"""Synthetic datasets for the NYX adapter tests. Standard library only."""

import json
from pathlib import Path

REVISION = "94a38b7d5f879172ae0d47c8dc95347420270c19"

METHODS = {
    "M-01": "Method one: diagnose a failing local command.",
    "M-02": "Method two: verify a repair before reporting it.",
    "M-03": "Method three: summarise a log without inventing a cause.",
}

#: Permanent holdout method ids never appear in methods.json or in a label.
PERMANENT_HOLDOUT = ["H-01"]


def record(task_id, task, partition, required=(), optional=(), irrelevant=(), routing=None):
    if routing is None:
        routing = "IN_SCOPE" if required else "GENERAL"
    return {
        "task_id": task_id,
        "task_group": "group-" + task_id,
        "language": "en",
        "task": task,
        "required_methods": list(required),
        "optional_methods": list(optional),
        "irrelevant_methods": list(irrelevant),
        "uncertain_methods": [],
        "routing_status": routing,
        "hard_negative_methods": [],
        "label_rationale": "fixture",
        "difficulty": "normal",
        "source_revision": REVISION,
        "synthetic": False,
        "review_status": "approved",
    }


BUNDLE_ROWS = [
    ("t-1", "Diagnose a failing local command.", "train", ["M-01"], ["M-02"], ["M-03"]),
    ("t-2", "Confirm the saved configuration exists.", "train", [], [], ["M-01", "M-02"]),
    ("t-3", "Verify a repair after a reboot.", "regression", ["M-02"], [], ["M-01"]),
    ("t-4", "Summarise a log for a colleague.", "new_holdout", ["M-03"], [], ["M-02"]),
    ("t-5", "Quarantined example.", "quarantine", ["M-01"], [], ["M-02"]),
    ("t-6", "Explain why a command failed.", "expanded_holdout", ["M-01"], [], ["M-02"]),
]


def fixtures_permanent_holdout():
    return list(PERMANENT_HOLDOUT)


def write_bundle(root, rows=None, assignments=None, revision=REVISION, counts=None, groups=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rows = rows or [
        record(task_id, task, partition, required, optional, irrelevant)
        for task_id, task, partition, required, optional, irrelevant in BUNDLE_ROWS
    ]
    (root / "methods.json").write_text(json.dumps(METHODS, indent=2), encoding="utf-8")
    (root / "reviewed.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    (root / "review-log.json").write_text(
        json.dumps(
            [{"task_id": row["task_id"], "reviewer": "fixture", "status": "approved"} for row in rows]
        ),
        encoding="utf-8",
    )
    manifest = {
        "revision": revision,
        "permanent_holdout": fixtures_permanent_holdout(),
        "assignments": assignments
        or {
            row["task_id"]: next(
                item[2] for item in BUNDLE_ROWS if item[0] == row["task_id"]
            )
            for row in rows
        },
    }
    if counts is not None:
        manifest["counts"] = counts
    if groups is not None:
        manifest["groups"] = groups
    (root / "split.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


def jsonl_row(example_id, required=("M-01",), partition=None, candidates=None, task_group=None):
    row = {
        "schema": "nyx.training.example.v1",
        "id": example_id,
        "request": "Task " + example_id,
        "context": "Fixture context.",
        "candidate_methods": candidates
        if candidates is not None
        else [
            {"id": "M-01", "title": "Method one"},
            {"id": "M-02", "title": "Method two"},
            {"id": "M-03", "title": "Method three"},
        ],
        "required_method_ids": list(required),
        "optional_method_ids": [],
        "abstain": False,
        "notes": "fixture",
    }
    if partition is not None:
        row["partition"] = partition
    if task_group is not None:
        row["task_group"] = task_group
    return row


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def write_split(path, assignments, seed=None, ratio=None, schema="nyx.dataset.split.v1"):
    document = {"schema": schema, "assignments": assignments}
    if seed is not None:
        document.update({"generated": True, "seed": seed, "ratio": ratio})
    Path(path).write_text(json.dumps(document, indent=2), encoding="utf-8")
    return Path(path)
