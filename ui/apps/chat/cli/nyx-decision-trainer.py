"""NYX decision-model trainer derived from the validated inclusive trainer workflow."""

import argparse
import collections
import datetime
import hashlib
import json
import math
import random
import re
import statistics
import time
from pathlib import Path


FIELDS = ["required_methods", "optional_methods", "irrelevant_methods", "uncertain_methods"]
REVISION = "94a38b7d5f879172ae0d47c8dc95347420270c19"


def event(kind, **values):
    print("NYX_EVENT " + json.dumps({"type": kind, **values}, separators=(",", ":")), flush=True)


def load_bundle(root):
    required = ["reviewed.jsonl", "methods.json", "split.json", "review-log.json"]
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise ValueError(f"Dataset bundle {root} is missing: {', '.join(missing)}")

    manifest = json.loads((root / "split.json").read_text(encoding="utf-8"))
    methods = json.loads((root / "methods.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (root / "reviewed.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    held = set(manifest["permanent_holdout"])
    assignment = manifest["assignments"]
    if manifest["revision"] != REVISION or len(held) != 32 or held & set(methods):
        raise ValueError(f"Holdout manifest mismatch in {root}")
    if len({row["task_id"] for row in rows}) != len(rows) or set(assignment) != {
        row["task_id"] for row in rows
    }:
        raise ValueError(f"Task ID mismatch in {root}")
    if len({row["task"] for row in rows}) != len(rows):
        raise ValueError(f"Exact task duplicates in {root}")
    if any(re.search(r"\b(?:SUB-\d{3}-\d{2}|DOM-\d{3})\b", text) for text in methods.values()):
        raise ValueError(f"Method identifier in model text in {root}")

    parts = collections.defaultdict(list)
    for row in rows:
        flat = [method for field in FIELDS for method in row[field]]
        part = assignment[row["task_id"]]
        if (
            row["source_revision"] != REVISION
            or len(flat) != len(set(flat))
            or set(flat) & held
            or not set(row["hard_negative_methods"]) <= set(row["irrelevant_methods"])
        ):
            raise ValueError("Invalid labels: " + row["task_id"])
        if bool(row["required_methods"]) != (row["routing_status"] == "IN_SCOPE"):
            raise ValueError("Routing mismatch: " + row["task_id"])
        if part not in (
            "train",
            "regression",
            "new_holdout",
            "expanded_holdout",
            "related_holdout",
            "quarantine",
        ):
            raise ValueError("Unknown partition")
        if part != "quarantine" and not set(flat) <= set(methods):
            raise ValueError("Missing method representation")
        if part == "train" and row["routing_status"] not in ("IN_SCOPE", "GENERAL"):
            raise ValueError("Quarantined route in training")
        if row.get("anchor_method") and row["anchor_method"] not in row["required_methods"]:
            raise ValueError("Invalid anchor: " + row["task_id"])
        if re.search(r"\b(?:SUB-\d{3}-\d{2}|DOM-\d{3})\b", row["task"]):
            raise ValueError("Method identifier in task: " + row["task_id"])
        parts[part].append(row)

    counts = {
        key: {
            "tasks": len(values),
            "positive": sum(len(row["required_methods"]) for row in values),
            "negative": sum(len(row["irrelevant_methods"]) for row in values),
        }
        for key, values in parts.items()
    }
    if counts != manifest["counts"]:
        raise ValueError(f"Partition count mismatch in {root}")
    groups = collections.defaultdict(set)
    if set(manifest["groups"]) != set(assignment):
        raise ValueError(f"Group assignment mismatch in {root}")
    for task_id, group in manifest["groups"].items():
        groups[group].add(assignment[task_id])
    if any("train" in partitions and len(partitions) > 1 for partitions in groups.values()):
        raise ValueError(f"Group leakage in {root}")
    return methods, parts, required


def load_template_file(path):
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"Training dataset {path} is empty")

    methods = {}
    parts = collections.defaultdict(list)
    seen = set()
    for raw in rows:
        if raw.get("schema") != "nyx.training.example.v1":
            raise ValueError(f"Unsupported JSONL schema in {path}")
        task_id = str(raw.get("id", "")).strip()
        request = str(raw.get("request", "")).strip()
        context = str(raw.get("context", "")).strip()
        if not task_id or not request or task_id in seen:
            raise ValueError(f"Invalid or duplicate training example id in {path}")
        seen.add(task_id)

        candidates = raw.get("candidate_methods")
        required = raw.get("required_method_ids")
        optional = raw.get("optional_method_ids")
        if not isinstance(candidates, list) or not isinstance(required, list) or not isinstance(optional, list):
            raise ValueError(f"Invalid training example structure: {task_id}")

        candidate_ids = []
        for candidate in candidates:
            if not isinstance(candidate, dict):
                raise ValueError(f"Invalid candidate method in {task_id}")
            method_id = str(candidate.get("id", "")).strip()
            title = str(candidate.get("title", "")).strip()
            if not method_id or not title:
                raise ValueError(f"Candidate method missing id/title in {task_id}")
            candidate_ids.append(method_id)
            previous = methods.get(method_id)
            if previous and previous != title:
                raise ValueError(f"Conflicting title for {method_id} in {path}")
            methods[method_id] = title

        required = [str(item).strip() for item in required]
        optional = [str(item).strip() for item in optional]
        if any(not item for item in required + optional):
            raise ValueError(f"Empty method id in {task_id}")
        if not set(required + optional) <= set(candidate_ids):
            raise ValueError(f"Required/optional method missing from candidates in {task_id}")
        if raw.get("abstain") is True and required:
            raise ValueError(f"Abstain example has required methods: {task_id}")

        irrelevant = [
            method_id for method_id in candidate_ids
            if method_id not in set(required) | set(optional)
        ]
        task = request if not context else f"{context}\n\n{request}"
        parts["train"].append(
            {
                "task_id": task_id,
                "task": task,
                "required_methods": required,
                "optional_methods": optional,
                "irrelevant_methods": irrelevant,
                "uncertain_methods": [],
            }
        )

    return methods, parts, {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
    }


def load_sources(paths, canonical_methods=None, canonical_methods_hash=None):
    combined = collections.defaultdict(list)
    methods = {}
    seen = set()
    hashes = {}

    for path in paths:
        if path.is_dir():
            source_methods, parts, files = load_bundle(path)
            source_hashes = {
                name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in files
            }
        elif path.is_file() and path.suffix.lower() == ".jsonl":
            source_methods, parts, source_hashes = load_template_file(path)
        else:
            raise ValueError(f"Training source must be a dataset bundle directory or JSONL file: {path}")

        if canonical_methods is not None:
            missing = set(source_methods) - set(canonical_methods)
            if missing and path.is_dir():
                raise ValueError(f"Methods missing from canonical representations: {sorted(missing)}")
            if missing:
                labelled = {
                    row["task_id"]: sorted(
                        (
                            set(row["required_methods"])
                            | set(row["optional_methods"])
                        )
                        & missing
                    )
                    for rows in parts.values()
                    for row in rows
                    if (
                        set(row["required_methods"])
                        | set(row["optional_methods"])
                    )
                    & missing
                }
                if labelled:
                    raise ValueError(
                        "Required/optional labels are absent from the cognitive evaluator catalog: "
                        + json.dumps(labelled, sort_keys=True)
                    )
                for rows in parts.values():
                    for row in rows:
                        row["irrelevant_methods"] = [
                            method_id
                            for method_id in row["irrelevant_methods"]
                            if method_id in canonical_methods
                        ]
                        row["uncertain_methods"] = [
                            method_id
                            for method_id in row["uncertain_methods"]
                            if method_id in canonical_methods
                        ]
                event(
                    "warning",
                    message=(
                        "Ignored candidate-only method IDs absent from the cognitive evaluator: "
                        + ", ".join(sorted(missing))
                    ),
                )
            source_methods = {
                method_id: canonical_methods[method_id]
                for method_id in source_methods
                if method_id in canonical_methods
            }
            source_hashes["methods.json"] = canonical_methods_hash
        elif path.is_file():
            raise ValueError("JSONL training requires --methods-file")

        for method_id, text in source_methods.items():
            current = methods.get(method_id)
            if current is None or len(text) > len(current):
                methods[method_id] = text

        for rows in parts.values():
            ids = {row["task_id"] for row in rows}
            if ids & seen:
                raise ValueError("Training sources contain duplicate task IDs")
            seen |= ids
        for key, rows in parts.items():
            combined[key].extend(rows)

        hashes[str(path)] = source_hashes

    return methods, combined, hashes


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
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.max_steps < 0:
        raise ValueError("Invalid epochs, batch size, or maximum steps")
    if not 0 < args.learning_rate <= 1 or not 0 <= args.warmup_ratio <= 1:
        raise ValueError("Invalid learning rate or warmup ratio")
    if not 0 <= args.weight_decay <= 1:
        raise ValueError("Invalid weight decay")

    roots = [path.resolve() for path in args.data]
    canonical_methods = None
    canonical_methods_hash = None
    if args.methods_file:
        methods_raw = args.methods_file.resolve(strict=True).read_bytes()
        canonical_methods = json.loads(methods_raw.decode("utf-8-sig"))
        canonical_methods_hash = hashlib.sha256(methods_raw).hexdigest()
    methods, parts, data_hashes = load_sources(
        roots, canonical_methods, canonical_methods_hash
    )
    pairs = [
        (row["task"], methods[method], float(label))
        for row in parts["train"]
        for field, label in (("required_methods", 1), ("irrelevant_methods", 0))
        for method in row[field]
    ]
    if not pairs:
        raise ValueError("Training sources produced no positive/negative scoring pairs")
    print("STRUCTURE: PASS", flush=True)
    print("TRAIN_PAIRS:", len(pairs), flush=True)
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
    lengths = [
        len(tokenizer(row["task"], methods[method], truncation=False)["input_ids"])
        for key in ("train", "regression", "new_holdout", "expanded_holdout", "related_holdout")
        for row in parts[key]
        for field in ("required_methods", "irrelevant_methods")
        for method in row[field]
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

    def evaluate(rows):
        model.eval()
        wins = 0.0
        comparisons = 0
        top = []
        recall = []
        negatives = []
        with torch.inference_mode():
            for row in rows:
                positive = row["required_methods"]
                negative = row["irrelevant_methods"]
                identifiers = positive + negative
                if not identifiers:
                    continue
                scores = []
                for offset in range(0, len(identifiers), 2):
                    batch = [(row["task"], methods[item]) for item in identifiers[offset : offset + 2]]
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
            "tasks": len(rows),
            "positive_tasks_scored": len(top),
            "pairwise_comparisons": comparisons,
            "pairwise_accuracy": wins / comparisons if comparisons else None,
            "top1_required": statistics.mean(top) if top else None,
            "mean_recall_at3": statistics.mean(recall) if recall else None,
            "negative_only_tasks": len(negatives),
            "mean_max_negative_logit": statistics.mean(negatives) if negatives else None,
        }

    evaluation_parts = ("regression", "new_holdout", "expanded_holdout", "related_holdout")
    started = time.perf_counter()
    baseline = {key: evaluate(parts[key]) for key in evaluation_parts}
    event("metrics", metrics={"baseline": baseline})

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
    after = {key: evaluate(parts[key]) for key in evaluation_parts}
    event("metrics", metrics={"training": training, "after": after})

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
    metrics = {
        "status": "EXPERIMENTAL_NOT_PROMOTED",
        "baseline": baseline,
        "after": after,
        "training": training,
        "runtime_seconds": time.perf_counter() - started,
        "model_source": str(base),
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
        },
        "data_hashes": {
            "methods.json": next(iter(data_hashes.values()))["methods.json"],
            "bundles": data_hashes,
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
