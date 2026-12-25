"""The normalized NYX dataset every source format is converted into.

Both source formats stay supported on their own terms: a historical bundle keeps
its ``split.json`` partitions, and a Training-Lab JSONL file keeps its records and
its candidate-method semantics. What they share is this representation, and the
trainer only ever reads this.

A partition has a kind, not a fixed name, so the bundle's six historical
partitions are preserved exactly while a JSONL split can use its own names
(``validation``, ``holdout``) without being renamed into a bundle partition.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

TRAIN = "train"
EVALUATION = "evaluation"
QUARANTINE = "quarantine"

#: Partition names a historical bundle may assign, and what each one is for.
BUNDLE_PARTITION_KINDS = {
    "train": TRAIN,
    "regression": EVALUATION,
    "new_holdout": EVALUATION,
    "expanded_holdout": EVALUATION,
    "related_holdout": EVALUATION,
    "quarantine": QUARANTINE,
}

#: Partition names a Training-Lab JSONL split may assign. The generic adapter uses
#: train, validation, holdout, quarantine (plus regression when the author supplies
#: it); the historical names are accepted only because a source that knows those
#: semantics may encode them. They are never manufactured for generic JSONL.
JSONL_PARTITION_KINDS = {
    "train": TRAIN,
    "validation": EVALUATION,
    "regression": EVALUATION,
    "holdout": EVALUATION,
    "quarantine": QUARANTINE,
    "new_holdout": EVALUATION,
    "expanded_holdout": EVALUATION,
    "related_holdout": EVALUATION,
}

EVALUATED = "evaluated"
PARTIALLY_EVALUATED = "partially_evaluated"
NOT_EVALUATED = "not_evaluated"


class DatasetError(ValueError):
    """A dataset cannot be normalized. The message is meant for the operator."""


@dataclass
class Diagnostic:
    """A non-blocking finding about a dataset or a checkpoint."""

    code: str
    message: str
    severity: str = "warning"
    detail: dict = field(default_factory=dict)

    def as_dict(self):
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "detail": self.detail,
        }


@dataclass
class MethodReference:
    method_id: str
    label: str
    content: str | None = None
    source: str = "candidate"


@dataclass
class NormalizedExample:
    task_id: str
    task: str
    required: list[str]
    optional: list[str]
    irrelevant: list[str]
    uncertain: list[str]
    partition: str
    scoring_universe: list[str]
    abstain: bool = False
    group: str | None = None
    source_revision: str | None = None
    record: dict = field(default_factory=dict)
    #: Set when the evaluator catalog cannot score a label this example needs.
    #: An unscorable example is kept as historical evidence and excluded from the
    #: training and evaluation operation; it is never trained as a negative-only
    #: example and its labels are never rewritten.
    unscorable: bool = False
    unscorable_reason: str | None = None
    missing_required: list[str] = field(default_factory=list)


@dataclass
class Partition:
    name: str
    kind: str
    examples: list[NormalizedExample] = field(default_factory=list)

    def counts(self):
        return {
            "kind": self.kind,
            "tasks": len(self.examples),
            "positive": sum(len(example.required) for example in self.examples),
            "negative": sum(len(example.irrelevant) for example in self.examples),
        }


@dataclass
class Source:
    format: str
    path: str
    files: dict[str, str] = field(default_factory=dict)
    revision: str | None = None
    review_log: dict | None = None
    split: dict | None = None

    def as_dict(self):
        return {
            "format": self.format,
            "path": self.path,
            "files": dict(self.files),
            "revision": self.revision,
            "review_log_entries": (
                len(self.review_log) if isinstance(self.review_log, (list, dict)) else None
            ),
            "split": self.split,
        }


def partition_accounting(examples, methods, unscorable=()):
    """Compute WP-03 per-partition accounting and evaluation status."""

    loaded_examples = len(examples) + len(unscorable)
    eligible_examples = len(examples)
    abstention_examples = sum(1 for ex in examples if getattr(ex, "abstain", False))
    scored_examples = 0
    generated_pairs = 0
    scored_pairs = 0
    skip_reasons = {}
    if unscorable:
        skip_reasons["unscorable_missing_required"] = len(unscorable)
    for ex in examples:
        identifiers = [
            method
            for field in ("required", "irrelevant")
            for method in getattr(ex, field)
            if method in methods
        ]
        generated_pairs += len(identifiers)
        if identifiers:
            scored_examples += 1
            scored_pairs += len(identifiers)
        else:
            reason = (
                "abstention_no_candidates"
                if getattr(ex, "abstain", False)
                else "no_scorable_methods"
            )
            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
    skipped_examples = loaded_examples - scored_examples
    return {
        "tasks": len(examples),
        "status": EVALUATED if scored_pairs > 0 else NOT_EVALUATED,
        "loaded_examples": loaded_examples,
        "eligible_examples": eligible_examples,
        "scored_examples": scored_examples,
        "skipped_examples": skipped_examples,
        "skip_reasons": skip_reasons,
        "generated_pairs": generated_pairs,
        "scored_pairs": scored_pairs,
        "abstention_examples": abstention_examples,
    }


@dataclass
class NormalizedDataset:
    examples: list[NormalizedExample] = field(default_factory=list)
    methods: dict[str, MethodReference] = field(default_factory=dict)
    partitions: dict[str, Partition] = field(default_factory=dict)
    sources: list[Source] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)

    def partition(self, name):
        current = self.partitions.get(name)
        if current is None:
            current = Partition(name=name, kind=TRAIN)
            self.partitions[name] = current
        return current

    def add_example(self, example):
        self.examples.append(example)
        self.partition(example.partition).examples.append(example)

    def exclude_from_scoring(self, example, reason, missing_required=()):
        """Keep the record, drop it from the training and evaluation operation.

        Used when a label the example depends on cannot be scored: the example
        stays in the dataset as evidence, its labels stay as recorded, and it is
        removed from its partition so nothing trains or evaluates it.
        """

        example.unscorable = True
        example.unscorable_reason = reason
        example.missing_required = [str(item) for item in missing_required]
        part = self.partitions.get(example.partition)
        if part is not None:
            part.examples = [item for item in part.examples if item is not example]

    def scorable_examples(self):
        return [example for example in self.examples if not example.unscorable]

    def unscorable_examples(self):
        return [example for example in self.examples if example.unscorable]

    def partition_counts(self):
        return {name: part.counts() for name, part in sorted(self.partitions.items())}

    def evaluation_partitions(self):
        return [part for _, part in sorted(self.partitions.items()) if part.kind == EVALUATION]

    def evaluation_status(self):
        """What a report may say about the evaluation partitions.

        A partition is ``evaluated`` only if it actually scored pairs. A
        partition with zero tasks or zero scorable pairs is ``not_evaluated``.
        """

        partitions = {}
        unscorable_all = self.unscorable_examples()
        for part in self.evaluation_partitions():
            unscorable_in_part = [ex for ex in unscorable_all if ex.partition == part.name]
            partitions[part.name] = partition_accounting(
                part.examples, self.methods, unscorable_in_part
            )
        if not partitions:
            return {
                "status": NOT_EVALUATED,
                "reason": "the dataset declares no evaluation partition",
                "partitions": {},
            }
        evaluated = [name for name, item in partitions.items() if item["status"] == EVALUATED]
        if not evaluated:
            status = NOT_EVALUATED
            reason = (
                "every evaluation partition contains zero tasks"
                if all(item["tasks"] == 0 for item in partitions.values())
                else "every evaluation partition scored zero pairs"
            )
        elif len(evaluated) == len(partitions):
            status = EVALUATED
            reason = None
        else:
            status = PARTIALLY_EVALUATED
            reason = "partitions with zero scored pairs: " + ", ".join(
                name for name, item in partitions.items() if item["status"] != EVALUATED
            )
        return {"status": status, "reason": reason, "partitions": partitions}

    def describe(self):
        return {
            "partitions": self.partition_counts(),
            "evaluation": self.evaluation_status(),
            "methods": len(self.methods),
            "unscorable": {
                "total": len(self.unscorable_examples()),
                "examples": [
                    {
                        "task_id": example.task_id,
                        "partition": example.partition,
                        "missing_required": list(example.missing_required),
                        "reason": example.unscorable_reason,
                    }
                    for example in self.unscorable_examples()
                ],
            },
            "sources": [source.as_dict() for source in self.sources],
            "diagnostics": [item.as_dict() for item in self.diagnostics],
        }


def digest_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()
