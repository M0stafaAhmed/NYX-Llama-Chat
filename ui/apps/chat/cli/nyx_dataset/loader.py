"""Load any supported training source into the normalized dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import bundle as bundles
from . import jsonl as jsonls
from .diagnostics import canonical_method, method_content_hashes, method_set_hash
from .model import DatasetError, Diagnostic, MethodReference, NormalizedDataset, Source


@dataclass
class SplitOptions:
    """How a JSONL source obtains an evaluation split."""

    generate: bool = False
    regenerate: bool = False
    seed: int = 42
    ratio: float = 0.20
    strategy: str = "group"
    split_file: Path | None = None

    def describe(self):
        return {
            "generate": self.generate,
            "regenerate": self.regenerate,
            "seed": self.seed,
            "holdout_ratio": self.ratio,
            "strategy": self.strategy,
            "split_file": str(self.split_file) if self.split_file else None,
        }


def load_one(path, options):
    if path.is_dir():
        return bundles.load(path)
    if path.is_file() and path.suffix.lower() == ".jsonl":
        return jsonls.load(path, options)
    raise DatasetError(
        f"Training source must be a dataset bundle directory or a JSONL file: {path}"
    )


def _merge(target, extra, origin):
    for method_id, reference in extra.methods.items():
        current = target.methods.get(method_id)
        if current is None:
            target.methods[method_id] = reference
        elif current.content is None or reference.source == "bundle":
            target.methods[method_id] = reference
    seen = {example.task_id for example in target.examples}
    overlap = seen & {example.task_id for example in extra.examples}
    if overlap:
        raise DatasetError(
            f"Training sources contain duplicate task IDs: {sorted(overlap)[:5]}"
        )
    for example in extra.examples:
        target.add_example(example)
    for name, part in extra.partitions.items():
        existing = target.partitions.get(name)
        if existing is not None and existing.kind != part.kind:
            raise DatasetError(f"Partition {name} has two different meanings across sources")
        if existing is None:
            target.partitions[name] = part
    target.sources.extend(extra.sources)
    target.diagnostics.extend(extra.diagnostics)


def apply_catalog(dataset, canonical_methods, canonical_methods_hash):
    """Use the evaluator catalog to decide what can be scored, never to relabel.

    A label naming a method the catalog cannot score is *unscorable*, and
    unscorable is not negative:

    * ``required`` names the example's positive route. Removing it would leave the
      example's remaining candidates looking like negatives, silently turning a
      positive-routing example into negative-only training data. The labels are
      kept exactly as recorded and the example is excluded from the training and
      evaluation operation, with a diagnostic naming the method. It stays in the
      dataset as historical evidence.
    * ``optional`` and ``uncertain`` are diagnostics rather than scored labels: the
      label stays on the record and only the comparison is omitted.
    * ``irrelevant`` is a negative the catalog cannot score. It is dropped from
      scoring and never replaced, so the catalog cannot become a source of
      implicit negatives.

    Nothing is ever added to a label field.
    """

    if canonical_methods is None:
        return dataset

    dropped = {"optional": 0, "irrelevant": 0, "uncertain": 0}
    omitted_ids = set()
    unscorable = []
    for example in dataset.examples:
        missing_required = [
            method_id for method_id in example.required if method_id not in canonical_methods
        ]
        for field_name in ("optional", "irrelevant", "uncertain"):
            missing = [
                method_id
                for method_id in getattr(example, field_name)
                if method_id not in canonical_methods
            ]
            if not missing:
                continue
            dropped[field_name] += len(missing)
            omitted_ids.update(missing)
            if field_name == "irrelevant":
                # A negative the catalog cannot score is dropped from scoring. It is
                # never replaced, so no new label can appear.
                setattr(
                    example,
                    field_name,
                    [item for item in getattr(example, field_name) if item not in missing],
                )
        example.scoring_universe = [
            method_id for method_id in example.scoring_universe if method_id in canonical_methods
        ]
        if missing_required:
            reason = (
                "the required label names a method the evaluator catalog cannot score; the "
                "example is excluded from training and evaluation instead of being trained as a "
                "negative-only example"
            )
            dataset.exclude_from_scoring(example, reason, missing_required)
            unscorable.append(example)
            dataset.diagnostics.append(
                Diagnostic(
                    code="unscorable_example",
                    message=(
                        f"Example {example.task_id!r} in the {example.partition} partition is "
                        "unscorable with the current catalog: required method(s) "
                        f"{', '.join(missing_required)} are absent from the evaluator catalog. "
                        "It is excluded from training and evaluation; its labels are unchanged, "
                        "and it is not trained as a negative-only example."
                    ),
                    detail={
                        "task_id": example.task_id,
                        "partition": example.partition,
                        "missing_required": list(missing_required),
                        "required": list(example.required),
                        "irrelevant": list(example.irrelevant),
                    },
                )
            )

    for method_id in list(dataset.methods):
        if method_id not in canonical_methods:
            dataset.methods.pop(method_id)
    for method_id, value in canonical_methods.items():
        dataset.methods[method_id] = MethodReference(
            method_id=method_id,
            label=str(value)[:120],
            content=canonical_method(value),
            source="catalog",
        )

    if omitted_ids:
        dataset.diagnostics.append(
            Diagnostic(
                code="catalog_dropped_labels",
                message=(
                    "Labels naming methods absent from the evaluator catalog were dropped from "
                    "scoring, not turned into negatives. Optional and uncertain labels stay on "
                    "the record; only their comparison is omitted."
                ),
                detail={"dropped": dropped, "methods": sorted(omitted_ids)},
            )
        )
    if unscorable:
        dataset.diagnostics.append(
            Diagnostic(
                code="catalog_unscorable_examples",
                message=(
                    f"{len(unscorable)} example(s) carry a required method the evaluator catalog "
                    "cannot score and were excluded from training and evaluation. A missing "
                    "required label is never treated as a negative."
                ),
                detail={
                    "count": len(unscorable),
                    "examples": [example.task_id for example in unscorable],
                    "partitions": sorted({example.partition for example in unscorable}),
                },
            )
        )
    dataset.sources.append(
        Source(
            format="catalog",
            path="<evaluator catalog>",
            files={},
            revision=None,
            review_log=None,
            split=None,
        )
    )
    return dataset


def catalog_summary(canonical_methods, canonical_methods_hash):
    if canonical_methods is None:
        return None
    return {
        "methods": len(canonical_methods),
        "method_set_hash": canonical_methods_hash,
        "method_content_hashes": method_content_hashes(canonical_methods),
    }


def load_sources(paths, split_options=None, canonical_methods=None, canonical_methods_hash=None):
    options = split_options or SplitOptions()
    resolved = [Path(path).resolve() for path in paths]
    if not resolved:
        raise DatasetError("At least one training source is required")
    dataset = load_one(resolved[0], options)
    for path in resolved[1:]:
        _merge(dataset, load_one(path, options), path)
    apply_catalog(dataset, canonical_methods, canonical_methods_hash)
    if not dataset.evaluation_partitions():
        dataset.diagnostics.append(
            Diagnostic(
                code="no_evaluation_partition",
                message="The loaded sources declare no evaluation partition at all.",
                detail={"partitions": sorted(dataset.partitions)},
            )
        )
    return dataset


__all__ = [
    "SplitOptions",
    "apply_catalog",
    "catalog_summary",
    "load_one",
    "load_sources",
    "method_set_hash",
]
