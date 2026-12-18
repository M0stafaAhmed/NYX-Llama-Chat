"""Inspect an existing NYX checkpoint without changing it.

Answers the questions Phase 5 asks before an evaluation: what files does the
checkpoint have, what does its metadata record, which method catalog did it use,
does that catalog still match, and did its training run actually measure
anything. Read-only: nothing in the checkpoint directory is written.

``--output`` writes the report somewhere else (never inside the checkpoint).
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nyx_dataset.diagnostics import (  # noqa: E402
    DRIFT,
    MATCH,
    UNKNOWN,
    compare,
    method_content_hashes,
    method_drift,
    method_set_hash,
)
from nyx_dataset.model import EVALUATED, NOT_EVALUATED, PARTIALLY_EVALUATED  # noqa: E402

CHECKPOINT_FILES = (
    "config.json",
    "metrics.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "model.safetensors",
)


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def inventory(checkpoint):
    files = {}
    for path in sorted(checkpoint.iterdir()):
        if path.is_file():
            files[path.name] = {"bytes": path.stat().st_size, "sha256": digest(path)}
    weights = [name for name in files if name.endswith(".safetensors") or name.endswith(".bin")]
    tokenizer = [
        name for name in files if name.startswith("tokenizer") or name.endswith("tokenizer.json")
    ]
    return {
        "files": files,
        "weights": weights,
        "tokenizer": tokenizer,
        "known": {name: name in files for name in CHECKPOINT_FILES},
    }


def classify(metrics):
    if metrics is None:
        return {"kind": "minimal", "reason": "no metrics.json in the checkpoint"}
    hashes = metrics.get("data_hashes")
    if isinstance(hashes, dict) and isinstance(hashes.get("methods.json"), str):
        return {"kind": "native", "reason": "metrics.json records a method catalog hash"}
    if isinstance(hashes, dict):
        for value in hashes.values():
            if isinstance(value, dict) and isinstance(value.get("methods.json"), str):
                return {
                    "kind": "legacy",
                    "reason": "the method hash is recorded per dataset bundle",
                }
    return {"kind": "legacy", "reason": "metrics.json predates the method catalog hash"}


def recorded_catalog_hash(metrics):
    if not isinstance(metrics, dict):
        return None
    hashes = metrics.get("data_hashes")
    if not isinstance(hashes, dict):
        return None
    if isinstance(hashes.get("methods.json"), str):
        return hashes["methods.json"]
    bundles = hashes.get("bundles")
    if isinstance(bundles, dict):
        for files in bundles.values():
            if isinstance(files, dict) and isinstance(files.get("methods.json"), str):
                return files["methods.json"]
    return None


def evaluation_block(metrics):
    if not isinstance(metrics, dict):
        return {"status": UNKNOWN, "reason": "the checkpoint records no training metrics", "partitions": {}}
    if isinstance(metrics.get("evaluation"), dict):
        return metrics["evaluation"]
    partitions = {}
    for block_name in ("baseline", "after"):
        block = metrics.get(block_name)
        if not isinstance(block, dict):
            continue
        for name, value in block.items():
            if not isinstance(value, dict):
                continue
            tasks = value.get("tasks")
            partitions.setdefault(
                name,
                {
                    "tasks": tasks if isinstance(tasks, int) else None,
                    "status": EVALUATED if isinstance(tasks, int) and tasks > 0 else NOT_EVALUATED,
                },
            )
    if not partitions:
        return {"status": UNKNOWN, "reason": "no evaluation block in metrics.json", "partitions": {}}
    measured = [item for item in partitions.values() if item["tasks"]]
    if not measured:
        status, reason = NOT_EVALUATED, "every evaluation partition recorded zero tasks"
    elif len(measured) == len(partitions):
        status, reason = EVALUATED, None
    else:
        status = PARTIALLY_EVALUATED
        reason = "partitions with zero tasks: " + ", ".join(
            name for name, item in partitions.items() if not item["tasks"]
        )
    return {"status": status, "reason": reason, "partitions": partitions}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--methods-file", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve(strict=True)
    if not checkpoint.is_dir():
        raise SystemExit("Checkpoint must be a directory")
    metrics_path = checkpoint / "metrics.json"
    metrics = (
        json.loads(metrics_path.read_text(encoding="utf-8-sig"))
        if metrics_path.is_file()
        else None
    )
    methods = None
    catalog_path = None
    if args.methods_file:
        catalog_path = args.methods_file.resolve(strict=True)
        methods = json.loads(catalog_path.read_text(encoding="utf-8-sig"))

    recorded = recorded_catalog_hash(metrics)
    computed = method_set_hash(methods) if methods is not None else None
    status = compare(recorded, computed)
    report = {
        "schema": "nyx.checkpoint.inspect.v1",
        "checkpoint": str(checkpoint),
        "mutated": False,
        "inventory": inventory(checkpoint),
        "metadata": {
            "classification": classify(metrics),
            "status": (metrics or {}).get("status"),
            "model_source": (metrics or {}).get("model_source"),
            "recorded_method_set_hash": recorded,
            "keys": sorted(metrics) if isinstance(metrics, dict) else [],
        },
        "catalog": {
            "status": status,
            "catalog": str(catalog_path) if catalog_path else None,
            "current": computed,
        },
        "training_evaluation": evaluation_block(metrics),
        "notes": [
            "A missing field is reported as unknown, never filled in.",
            "This command writes nothing inside the checkpoint.",
        ],
    }
    if status == DRIFT and methods is not None:
        recorded_content = (metrics or {}).get("dataset", {}).get("method_content_hashes")
        if isinstance(recorded_content, dict):
            report["catalog"]["drift"] = method_drift(
                recorded_content, method_content_hashes(methods)
            )
    text = json.dumps(report, indent=2)
    if args.output:
        target = args.output.resolve()
        if checkpoint == target or checkpoint in target.parents:
            raise SystemExit("Refusing to write the report inside the checkpoint")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text + "\n", encoding="utf-8")
        print("REPORT:", target)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
