"""NYX decision-model trainer derived from the validated inclusive trainer workflow.

The trainer never reads a source format directly. Every ``--data`` source is
normalized by its adapter into one representation (``nyx_dataset``), and training
and evaluation read only that. A bundle keeps its historical partitions; a JSONL
file gets an explicit, reproducible evaluation split or refuses to load.

A partition with zero tasks is reported as ``not_evaluated``. It is never a pass.
"""

import argparse
import datetime
import hashlib
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nyx_dataset import DatasetError, SplitOptions, load_sources  # noqa: E402
from nyx_dataset.model import partition_accounting  # noqa: E402
from nyx_dataset.diagnostics import method_content_hashes, method_set_hash  # noqa: E402
from nyx_dataset import split as dataset_split  # noqa: E402


def event(kind, **values):
    print("NYX_EVENT " + json.dumps({"type": kind, **values}, separators=(",", ":")), flush=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def report_dataset(dataset):
    described = dataset.describe()
    event("dataset", dataset=described)
    event("diagnostics", diagnostics=described["diagnostics"])
    evaluation = described["evaluation"]
    print("EVALUATION_STATUS: " + evaluation["status"], flush=True)
    for name, part in sorted(described["partitions"].items()):
        print(f"PARTITION: {name} {part['kind']} {part['tasks']}", flush=True)
    return described


def split_evidence(dataset):
    """What the checkpoint records about the split it used."""

    evidence = []
    for source in dataset.sources:
        record = source.split
        if not record:
            continue
        item = {
            "dataset": source.path,
            "schema": record.get("schema"),
            "seed": record.get("seed"),
            "strategy": record.get("strategy"),
            "group_field": record.get("group_field"),
            "parameters": record.get("parameters"),
            "generated": bool(record.get("generated")),
            "source": record.get("source"),
            "partition_counts": {},
        }
        assignments = record.get("assignments")
        if isinstance(assignments, dict):
            for partition in assignments.values():
                name = str(partition)
                item["partition_counts"][name] = item["partition_counts"].get(name, 0) + 1
        path = record.get("source") or (source.path + ".split.json")
        if path and Path(path).is_file():
            item["split_file"] = path
            item["split_file_sha256"] = digest(Path(path))
        evidence.append(item)
    return evidence


def persist_generated_splits(dataset, dry_run=False):
    """Write the generated assignment beside its dataset so later runs reuse it."""

    written = []
    for source in dataset.sources:
        record = source.split
        if not record or not record.get("generated") or record.get("source"):
            continue
        target = Path(source.path + ".split.json")
        if not dry_run:
            target.write_text(dataset_split.dump(record), encoding="utf-8")
        written.append(
            {
                "path": str(target),
                "written": not dry_run,
                "sha256": digest(target) if target.is_file() else None,
                "groups": record.get("groups"),
                "records": record.get("records"),
            }
        )
    return written


def scorable_example_count(examples, methods):
    """How many examples in this partition would actually be scored.

    An example with no required/irrelevant method present in the loaded
    catalog produces no identifiers and is silently skipped by ``evaluate()``.
    A partition can hold rows and still score nothing; this counts the rows
    that would actually contribute a measurement.
    """

    count = 0
    for example in examples:
        identifiers = [
            method
            for field in ("required", "irrelevant")
            for method in getattr(example, field)
            if method in methods
        ]
        if identifiers:
            count += 1
    return count


def validate_evaluation_partitions(dataset, allow_unevaluated):
    """WP-02: the run must stop if there is NO scorable evaluation signal
    anywhere, unless explicitly waived.

    This checks the aggregate, not each partition individually. A bundle
    legitimately creates every recognized partition up front, including ones
    that end up empty for a given dataset (``related_holdout`` is the common
    case) — that is dataset.evaluation_status()'s own PARTIALLY_EVALUATED,
    and it is a pass, not a failure. Only when every evaluation partition is
    empty or unscorable (NOT_EVALUATED) does this block.

    Returns (kind, details):
      kind is "none" (block, unless waived), "partial" (pass, with notes),
      or "full" (clean pass, no notes).
      details is a list of human-readable notes — always populated for
      "none", sometimes populated for "partial", always empty for "full".
    """

    partitions = dataset.evaluation_partitions()
    if not partitions:
        return "none", ["no evaluation partition is declared at all"]

    details = []
    total_scorable = 0
    for part in partitions:
        scorable = scorable_example_count(part.examples, dataset.methods)
        total_scorable += scorable
        if not part.examples:
            details.append(f"{part.name}: empty")
        elif scorable == 0:
            details.append(
                f"{part.name}: holds {len(part.examples)} example(s) but "
                "zero are scorable against the loaded method catalog"
            )

    if total_scorable == 0:
        return "none", details or ["every evaluation partition is empty or unscorable"]
    if details:
        return "partial", details
    return "full", []


def evaluation_fingerprint(dataset, evaluation_parts, catalog_hash):
    """Hash of the frozen evaluation example IDs, query/document text, pairs, and catalog."""

    items = []
    for part_name in sorted(evaluation_parts):
        part = dataset.partitions.get(part_name)
        if not part:
            continue
        for ex in part.examples:
            pairs = [
                [
                    method,
                    dataset.methods[method].content or dataset.methods[method].label,
                    1 if field == "required" else 0,
                ]
                for field in ("required", "irrelevant")
                for method in getattr(ex, field)
                if method in dataset.methods
            ]
            items.append({"partition": part_name, "task_id": ex.task_id, "task": ex.task, "pairs": pairs})
    payload = json.dumps({"catalog": catalog_hash, "examples": items}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parent_weight_hashes(base):
    """Return SHA-256 digests of parent *.safetensors files, or 'unknown' if none exist."""

    weights = sorted(base.glob("*.safetensors"))
    if not weights:
        return "unknown"
    return {p.name: digest(p) for p in weights}


def evaluate_partitions(dataset, evaluation_parts, evaluate_fn):
    """Evaluate all named partitions, passing each partition's unscorable examples."""

    unscorable_by_part = {}
    for ex in dataset.unscorable_examples():
        unscorable_by_part.setdefault(ex.partition, []).append(ex)
    return {
        key: evaluate_fn(dataset.partitions[key].examples, unscorable_by_part.get(key, ()))
        for key in evaluation_parts
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument("--methods-file", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--split-generate", action="store_true")
    parser.add_argument("--split-regenerate", action="store_true")
    parser.add_argument("--split-dry-run", action="store_true")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--split-ratio", type=float, default=0.20)
    parser.add_argument("--split-group", choices=("group", "record"), default="group")
    parser.add_argument("--split-file", type=Path)
    parser.add_argument(
        "--allow-unevaluated",
        action="store_true",
        help=(
            "Permit a run to complete when a required evaluation partition is "
            "missing, empty, or holds zero scorable examples. The run still "
            "finishes and a checkpoint is still saved, but it is explicitly "
            "recorded as unevaluated and is never treated as validated."
        ),
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.max_steps < 0:
        raise ValueError("Invalid epochs, batch size, or maximum steps")
    if not 0 < args.learning_rate <= 1 or not 0 <= args.warmup_ratio <= 1:
        raise ValueError("Invalid learning rate or warmup ratio")
    if not 0 <= args.weight_decay <= 1:
        raise ValueError("Invalid weight decay")
    if not 0 < args.split_ratio < 1:
        raise ValueError("Invalid split ratio")

    roots = [path.resolve() for path in args.data]
    canonical_methods = None
    canonical_methods_hash = None
    if args.methods_file:
        methods_raw = args.methods_file.resolve(strict=True).read_bytes()
        canonical_methods = json.loads(methods_raw.decode("utf-8-sig"))
        canonical_methods_hash = hashlib.sha256(methods_raw).hexdigest()

    options = SplitOptions(
        generate=args.split_generate,
        regenerate=args.split_regenerate,
        seed=args.split_seed,
        ratio=args.split_ratio,
        strategy=args.split_group,
        split_file=args.split_file.resolve() if args.split_file else None,
    )
    try:
        dataset = load_sources(
            roots, options, canonical_methods, canonical_methods_hash
        )
    except DatasetError as error:
        print("STRUCTURE: FAIL", flush=True)
        print("ERROR: " + str(error), flush=True)
        raise SystemExit(1) from error

    described = report_dataset(dataset)
    train = dataset.partitions.get("train")
    if train is None or not train.examples:
        print("STRUCTURE: FAIL", flush=True)
        raise ValueError("Training sources produced no train partition")
    pairs = [
        (example.task, dataset.methods[method].content, float(label))
        for example in train.examples
        for field, label in (("required", 1), ("irrelevant", 0))
        for method in getattr(example, field)
        if method in dataset.methods
    ]
    if not pairs:
        print("STRUCTURE: FAIL", flush=True)
        raise ValueError("Training sources produced no positive/negative scoring pairs")
    print("STRUCTURE: PASS", flush=True)
    print("TRAIN_PAIRS:", len(pairs), flush=True)
    # --check-only is a preview: it never writes. A generated split is reported, not
    # persisted, so a structural check cannot change the dataset directory.
    dry_run = args.check_only or args.split_dry_run
    written = persist_generated_splits(dataset, dry_run=dry_run)
    for item in written:
        if item["written"]:
            event("split", paths=[item["path"]], sha256=item["sha256"])
        print(
            "SPLIT: "
            + json.dumps(
                {
                    "path": item["path"],
                    "written": item["written"],
                    "groups": item["groups"],
                    "records": item["records"],
                },
                separators=(",", ":"),
            ),
            flush=True,
        )

    # WP-02: evaluation validity gate. Checked for both --check-only and a
    # real run, and checked before any model is loaded, so a run that cannot
    # be measured never gets to spend GPU time first.
    evaluation_kind, evaluation_problems = validate_evaluation_partitions(
        dataset, args.allow_unevaluated
    )
    if evaluation_kind == "none":
        label = "EVALUATION: WAIVED" if args.allow_unevaluated else "EVALUATION: FAIL"
        print(label, flush=True)
        for problem in evaluation_problems:
            print("EVALUATION_PROBLEM: " + problem, flush=True)
        if not args.allow_unevaluated:
            raise SystemExit(1)
    elif evaluation_kind == "partial":
        print("EVALUATION: PARTIAL", flush=True)
        for problem in evaluation_problems:
            print("EVALUATION_PROBLEM: " + problem, flush=True)
    else:
        print("EVALUATION: OK", flush=True)

    if args.check_only:
        return

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    base = args.model.resolve()
    destination = args.output.resolve()
    if base == destination or base in destination.parents:
        raise RuntimeError("Output directory cannot be the base checkpoint or inside it")
    if torch.cuda.mem_get_info()[0] < 3000 * 1024**2:
        raise RuntimeError("Less than 3000 MiB free GPU memory before loading")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.Random(args.seed).shuffle(pairs)
    tokenizer = AutoTokenizer.from_pretrained(
        str(base), local_files_only=True, fix_mistral_regex=True
    )
    evaluation_parts = [part.name for part in dataset.evaluation_partitions()]
    lengths = [
        len(tokenizer(example.task, dataset.methods[method].content, truncation=False)["input_ids"])
        for example in dataset.scorable_examples()
        for field in ("required", "irrelevant")
        for method in getattr(example, field)
        if method in dataset.methods
    ]
    if not lengths or max(lengths) > 320:
        raise RuntimeError("Pair length exceeds tested limit or no scored pairs exist")
    model = AutoModelForSequenceClassification.from_pretrained(
        str(base), local_files_only=True, use_safetensors=True
    ).to("cuda")

    def encode(items):
        return tokenizer(
            [item[0] for item in items],
            [item[1] for item in items],
            padding=True,
            truncation=False,
            return_tensors="pt",
        ).to("cuda")

    def evaluate(rows, unscorable=()):
        model.eval()
        wins = 0.0
        comparisons = 0
        top = []
        recall = []
        negatives = []
        accounting = partition_accounting(rows, dataset.methods, unscorable)
        with torch.inference_mode():
            for example in rows:
                positive = example.required
                negative = example.irrelevant
                identifiers = [method for method in positive + negative if method in dataset.methods]
                if not identifiers:
                    continue
                scores = []
                for offset in range(0, len(identifiers), 2):
                    batch = [
                        (example.task, dataset.methods[method].content)
                        for method in identifiers[offset : offset + 2]
                    ]
                    scores.extend(model(**encode(batch)).logits.flatten().cpu().tolist())
                mapped = dict(zip(identifiers, scores))
                if positive and negative:
                    for left in positive:
                        for right in negative:
                            comparisons += 1
                            wins += float(mapped[left] > mapped[right]) + 0.5 * float(
                                mapped[left] == mapped[right]
                            )
                    ranked = sorted(identifiers, key=mapped.get, reverse=True)
                    top.append(float(ranked[0] in positive))
                    recall.append(len(set(ranked[:3]) & set(positive)) / len(positive))
                elif not positive and negative:
                    negatives.append(max(scores))
        return {
            **accounting,
            "positive_tasks_scored": len(top),
            "pairwise_comparisons": comparisons,
            "pairwise_accuracy": wins / comparisons if comparisons else None,
            "top1_required": statistics.mean(top) if top else None,
            "mean_recall_at3": statistics.mean(recall) if recall else None,
            "negative_only_tasks": len(negatives),
            "mean_max_negative_logit": statistics.mean(negatives) if negatives else None,
        }

    started = time.perf_counter()
    baseline = evaluate_partitions(dataset, evaluation_parts, evaluate)
    event(
        "metrics",
        metrics={
            "baseline": baseline,
            "evaluation": dataset.evaluation_status(),
        },
    )

    model.train()
    torch.cuda.reset_peak_memory_stats()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, foreach=False
    )
    criterion = torch.nn.BCEWithLogitsLoss()
    steps_per_epoch = math.ceil(len(pairs) / args.batch_size)
    planned_steps = steps_per_epoch * args.epochs
    total_steps = min(planned_steps, args.max_steps) if args.max_steps else planned_steps
    warmup_steps = int(total_steps * args.warmup_ratio)

    def learning_rate(step):
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        remaining = max(1, total_steps - warmup_steps)
        return max(0.0, (total_steps - step) / remaining)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate)
    tracked = list(model.parameters())[-1]
    before = tracked.detach().clone()
    losses = []
    minimum_free = float("inf")
    step = 0
    stop = False
    for epoch in range(1, args.epochs + 1):
        random.Random(args.seed + epoch).shuffle(pairs)
        for offset in range(0, len(pairs), args.batch_size):
            if args.max_steps and step >= args.max_steps:
                stop = True
                break
            items = pairs[offset : offset + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for item in items:
                logits = model(**encode([item])).logits.flatten()
                loss = criterion(logits, torch.tensor([item[2]], device="cuda"))
                if not torch.isfinite(loss).item():
                    raise RuntimeError("Nonfinite training loss")
                batch_loss += loss.item() / len(items)
                (loss / len(items)).backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            step += 1
            losses.append(batch_loss)
            free = torch.cuda.mem_get_info()[0] / 1024**2
            minimum_free = min(minimum_free, free)
            if free < 512:
                torch.cuda.empty_cache()
                free = torch.cuda.mem_get_info()[0] / 1024**2
            if free < 512:
                raise RuntimeError(f"VRAM guard: {free:.1f} MiB free; stopped without saving")
            event(
                "progress",
                epoch=epoch,
                epochs=args.epochs,
                step=step,
                steps=total_steps,
                loss=batch_loss,
            )
            event(
                "telemetry",
                telemetry={
                    "vramAllocatedMiB": torch.cuda.memory_allocated() / 1024**2,
                    "vramReservedMiB": torch.cuda.memory_reserved() / 1024**2,
                    "vramFreeMiB": free,
                },
            )
        if stop:
            break

    if torch.equal(before, tracked.detach()):
        raise RuntimeError("No tracked parameter update")
    training = {
        "steps": len(losses),
        "mean_loss": statistics.mean(losses),
        "parameter_updated": True,
        "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 1024**2,
        "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 1024**2,
        "min_free_MiB": minimum_free,
    }
    model.eval()
    after = evaluate_partitions(dataset, evaluation_parts, evaluate)
    event(
        "metrics",
        metrics={
            "training": training,
            "after": after,
            "evaluation": dataset.evaluation_status(),
        },
    )

    destination.mkdir(parents=True, exist_ok=True)
    run_id = "inclusive-" + datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    final = destination / run_id
    temporary = destination / (run_id + ".incomplete")
    temporary.mkdir(exist_ok=False)
    model.cpu()
    model.save_pretrained(str(temporary), safe_serialization=True)
    tokenizer.save_pretrained(str(temporary))
    base_metrics = base / "metrics.json"
    metrics = {
        "status": "EXPERIMENTAL_NOT_PROMOTED",
        "baseline": baseline,
        "after": after,
        "evaluation": dataset.evaluation_status(),
        # WP-02 state tracking. These four must never collapse into one
        # another: a run can complete training while still being unevaluated,
        # and being evaluated is not the same as being validated.
        "training_completed": True,
        "evaluation_completed": evaluation_kind != "none",
        "evaluation_waived": evaluation_kind == "none" and args.allow_unevaluated,
        "evaluation_problems": evaluation_problems,
        # Acceptance criteria for "passed" are WP-05 scope and do not exist
        # yet. A checkpoint is therefore never marked validated here,
        # regardless of how the evaluation numbers look.
        "evaluation_passed": None,
        "checkpoint_validated": False,
        "training": training,
        "runtime_seconds": time.perf_counter() - started,
        "model_source": str(base),
        "model_source_metadata": (
            {"metrics.json": digest(base_metrics)} if base_metrics.is_file() else None
        ),
        "provenance": {
            "trainer_path": str(Path(__file__).resolve()),
            "trainer_sha256": digest(Path(__file__).resolve()),
            "parent_checkpoint": {
                "path": str(base),
                "metrics_sha256": digest(base_metrics) if base_metrics.is_file() else None,
                "weight_hashes": parent_weight_hashes(base),
            },
            "selection_policy": {
                "version": "unknown",
                "threshold": "unknown",
                "max_domains": "unknown",
                "max_methods": "unknown",
            },
            "evaluation_fingerprint": evaluation_fingerprint(
                dataset,
                evaluation_parts,
                method_set_hash(
                    {
                        method_id: reference.content or reference.label
                        for method_id, reference in dataset.methods.items()
                    }
                ),
            ),
            "historical_exposure": "unverified",
        },
        "config": {
            "model": str(base),
            "output": str(destination),
            "data": [str(path) for path in roots],
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "max_steps": args.max_steps,
            "seed": args.seed,
            "warmup_ratio": args.warmup_ratio,
            "weight_decay": args.weight_decay,
            "split": options.describe(),
        },
        "dataset": {
            "partitions": described["partitions"],
            "evaluation": described["evaluation"],
            "sources": described["sources"],
            "split": split_evidence(dataset),
            "diagnostics": described["diagnostics"],
            "method_set_hash": method_set_hash(
                {method_id: reference.content or reference.label
                 for method_id, reference in dataset.methods.items()}
            ),
            "catalog_methods": len(dataset.methods),
            "method_content_hashes": method_content_hashes(
                {
                    method_id: reference.content or reference.label
                    for method_id, reference in dataset.methods.items()
                }
            ),
        },
        "data_hashes": {
            "methods.json": canonical_methods_hash,
            "bundles": {
                source.path: source.files
                for source in dataset.sources
                if source.format in ("bundle", "jsonl")
            },
        },
    }
    (temporary / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if not (temporary / "config.json").is_file() or not list(temporary.glob("*.safetensors")):
        raise RuntimeError("Checkpoint file verification failed; incomplete directory retained")
    temporary.rename(final)
    event("checkpoint", path=str(final))
    print("CHECKPOINT:", final, flush=True)


if __name__ == "__main__":
    main()
