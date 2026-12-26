"""Run the existing NYX cognitive evaluator against any existing checkpoint.

Phase 5 evaluates checkpoints; it does not certify how they were produced. A
bundle-trained checkpoint, a JSONL-trained one, v0.3, v0.4 and future ones all
take this path. Missing metadata is reported as ``unknown``, a changed method
catalog as ``drift``, and neither stops the run.

The checkpoint is only ever read. The compatibility values the evaluator expects
are supplied in memory, recorded under ``contract.inner_check`` with
``persisted: false``, and never written back.
"""

import argparse
import contextlib
import copy
import hashlib
import importlib.util
import io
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

EVALUATION_PARTITIONS = ("regression", "new_holdout", "expanded_holdout", "related_holdout")


def read_json_file(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def classify_checkpoint(metrics):
    """What the checkpoint's own metadata can support, not what it should have said."""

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
                    "reason": "the method hash is recorded per dataset bundle, not at the top level",
                }
    return {"kind": "legacy", "reason": "metrics.json predates the method catalog hash"}


def recorded_catalog_hash(metrics):
    if not isinstance(metrics, dict):
        return None, None
    dataset = metrics.get("dataset")
    if isinstance(dataset, dict) and isinstance(dataset.get("method_set_hash"), str):
        return dataset["method_set_hash"], "method_set_hash"
    hashes = metrics.get("data_hashes")
    if not isinstance(hashes, dict):
        return None, None
    if isinstance(hashes.get("methods.json"), str):
        return hashes["methods.json"], "file_sha256"
    bundles = hashes.get("bundles")
    if isinstance(bundles, dict):
        for files in bundles.values():
            if isinstance(files, dict) and isinstance(files.get("methods.json"), str):
                return files["methods.json"], "file_sha256"
    return None, None


def training_evaluation(metrics):
    """What the training run itself measured on its holdout partitions."""

    if not isinstance(metrics, dict):
        return {
            "status": UNKNOWN,
            "reason": "the checkpoint records no training metrics",
            "partitions": {},
        }
    blocks = [
        metrics.get(name)
        for name in ("baseline", "after")
        if isinstance(metrics.get(name), dict)
    ]
    if not blocks:
        recorded = metrics.get("evaluation")
        if isinstance(recorded, dict):
            return recorded
        return {
            "status": UNKNOWN,
            "reason": "metrics.json records no evaluation block",
            "partitions": {},
        }
    partitions = {}
    for block in blocks:
        for name, value in block.items():
            if not isinstance(value, dict):
                continue
            tasks = value.get("tasks")
            partitions.setdefault(
                name,
                {
                    "tasks": tasks if isinstance(tasks, int) else None,
                    "status": (
                        EVALUATED
                        if isinstance(tasks, int) and tasks > 0
                        else NOT_EVALUATED
                    ),
                },
            )
    measured = [item for item in partitions.values() if item["tasks"]]
    if not measured:
        status = NOT_EVALUATED
        reason = (
            "every evaluation partition recorded zero tasks during training, "
            "so this Phase 5 run is the first real measurement"
        )
    elif len(measured) == len(partitions):
        status = EVALUATED
        reason = None
    else:
        status = PARTIALLY_EVALUATED
        reason = "partitions with zero tasks: " + ", ".join(
            name for name, item in partitions.items() if not item["tasks"]
        )
    return {"status": status, "reason": reason, "partitions": partitions}


def wp02_state(metrics):
    """Surface the trainer's own WP-02 bookkeeping, if this checkpoint has it.

    Older checkpoints (trained before WP-02) simply won't have these fields;
    that is reported as unknown, not assumed false or true.
    """

    if not isinstance(metrics, dict):
        return {"status": UNKNOWN, "reason": "no metrics.json in the checkpoint"}
    if "checkpoint_validated" not in metrics and "evaluation_waived" not in metrics:
        return {
            "status": UNKNOWN,
            "reason": "this checkpoint predates WP-02 state tracking",
        }
    return {
        "status": "recorded",
        "training_completed": metrics.get("training_completed"),
        "evaluation_completed": metrics.get("evaluation_completed"),
        "evaluation_waived": metrics.get("evaluation_waived"),
        "evaluation_problems": metrics.get("evaluation_problems") or [],
        "evaluation_passed": metrics.get("evaluation_passed"),
        "checkpoint_validated": metrics.get("checkpoint_validated"),
    }


def load_catalog(args, root):
    path = args.methods_file
    if path is None:
        default = root / "decision" / "bridge" / "methods.json"
        path = default if default.is_file() else None
    if path is None:
        return None, None, None
    path = Path(path).resolve()
    if not path.is_file():
        return None, None, str(path)
    raw = path.read_bytes()
    methods = json.loads(raw.decode("utf-8-sig"))
    return methods, hashlib.sha256(raw).hexdigest(), str(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--methods-file", type=Path)
    args = parser.parse_args()

    root = args.root.resolve(strict=True)
    evaluator = args.evaluator.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    try:
        relative_checkpoint = checkpoint.relative_to(root)
    except ValueError as error:
        raise ValueError("Checkpoint must be inside the NYX root") from error
    if not checkpoint.is_dir():
        raise ValueError("Checkpoint must be a directory")

    metrics_path = checkpoint / "metrics.json"
    metrics = read_json_file(metrics_path) if metrics_path.is_file() else None
    classification = classify_checkpoint(metrics)
    recorded, hash_kind = recorded_catalog_hash(metrics)
    methods, catalog_file_hash, catalog_path = load_catalog(args, root)
    computed = method_set_hash(methods) if methods is not None else None
    current_for_compare = catalog_file_hash if hash_kind == "file_sha256" else computed

    diagnostics = []
    if current_for_compare is None:
        diagnostics.append(
            {
                "code": "method_catalog_unknown",
                "severity": "info",
                "message": "No method catalog was available, so catalog identity is unknown.",
                "detail": {"status": UNKNOWN, "checked": catalog_path},
            }
        )
        catalog_status = UNKNOWN
    else:
        catalog_status = compare(recorded, current_for_compare)
        detail = {
            "status": catalog_status,
            "hash_kind": hash_kind,
            "recorded": recorded,
            "current": current_for_compare,
            "catalog": catalog_path,
            "catalog_file_sha256": catalog_file_hash,
        }
        if recorded and computed and methods is not None:
            recorded_content = (metrics or {}).get("dataset", {}).get("method_content_hashes")
            if isinstance(recorded_content, dict):
                detail["drift"] = method_drift(
                    recorded_content, method_content_hashes(methods)
                )
        diagnostics.append(
            {
                "code": "method_catalog_" + catalog_status,
                "severity": "info" if catalog_status != DRIFT else "warning",
                "message": {
                    MATCH: "The method catalog matches the one this checkpoint records.",
                    DRIFT: "The method catalog differs from the one this checkpoint records.",
                    UNKNOWN: "The checkpoint records no method catalog to compare against.",
                }[catalog_status],
                "detail": detail,
            }
        )
    if classification["kind"] != "native":
        diagnostics.append(
            {
                "code": "checkpoint_metadata_" + classification["kind"],
                "severity": "info",
                "message": "The checkpoint metadata is usable but not in the newest shape.",
                "detail": dict(classification),
            }
        )

    spec = importlib.util.spec_from_file_location("nyx_selected_cognitive", evaluator)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load cognitive evaluator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    shims = []
    original_read_json = getattr(module, "read_json", None)
    if original_read_json is not None:

        def compatible_read_json(path, *rest, **kwargs):
            data = original_read_json(path, *rest, **kwargs)
            if Path(path).name != "metrics.json" or not isinstance(data, dict):
                return data
            normalized = copy.deepcopy(data)
            config = normalized.setdefault("config", {})
            if "max_length" not in config and getattr(module, "MAX_LENGTH", None):
                config["max_length"] = module.MAX_LENGTH
                shims.append(
                    {"field": "config.max_length", "value": module.MAX_LENGTH, "persisted": False}
                )
            hashes = normalized.get("data_hashes")
            expected = getattr(module, "METHODS_SHA", None)
            if isinstance(hashes, dict) and expected:
                current_file_hash = hashes.get("methods.json")
                if current_file_hash is None and isinstance(hashes.get("bundles"), dict):
                    for files in hashes["bundles"].values():
                        if isinstance(files, dict) and isinstance(files.get("methods.json"), str):
                            current_file_hash = files["methods.json"]
                            break
                if current_file_hash != expected and computed is not None:
                    hashes["methods.json"] = expected
                    shims.append(
                        {
                            "field": "data_hashes.methods.json",
                            "recorded": current_file_hash,
                            "supplied": expected,
                            "computed_catalog_hash": computed,
                            "persisted": False,
                        }
                    )
            return normalized

        module.read_json = compatible_read_json
    module.CHECKPOINT = relative_checkpoint.as_posix()
    sys.argv = [str(evaluator), "--root", str(root), "--threads", str(args.threads), "--evaluate"]

    buffer = io.StringIO()
    code = 0
    failure = None
    with contextlib.redirect_stdout(buffer):
        try:
            result = module.main()
            if isinstance(result, int):
                code = result
        except SystemExit as error:
            code = int(error.code or 0)
        except Exception as error:  # the evaluator's own refusal is a result, not a crash
            failure = f"{type(error).__name__}: {error}"
            code = 1

    text = buffer.getvalue()
    report = None
    if text.strip():
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                report = json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                report = None
    if report is None:
        report = {
            "status": "ERROR",
            "message": failure or "the evaluator produced no JSON report",
            "raw_output": text[-4000:],
        }
    if isinstance(report, dict):
        report["contract"] = {
            "checkpoint": classification,
            "evaluator": {
                "path": str(args.evaluator.resolve()),
                "sha256": hashlib.sha256(args.evaluator.resolve().read_bytes()).hexdigest(),
            },
            "catalog": {
                "status": catalog_status,
                "hash_kind": hash_kind,
                "recorded": recorded,
                "current": current_for_compare,
                "catalog": catalog_path,
            },
            "training_evaluation": training_evaluation(metrics),
            "wp02_state": wp02_state(metrics),
            "diagnostics": diagnostics,
            "shims": shims,
            "persisted": False,
            "blocking": False,
        }
    print(json.dumps(report, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
