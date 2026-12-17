"""Run the existing NYX cognitive evaluator against one explicit checkpoint."""

import argparse
import copy
import importlib.util
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    evaluator = args.evaluator.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    try:
        relative_checkpoint = checkpoint.relative_to(root)
    except ValueError as error:
        raise ValueError("Checkpoint must be inside the NYX root") from error
    spec = importlib.util.spec_from_file_location("nyx_selected_cognitive", evaluator)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load cognitive evaluator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    original_read_json = module.read_json

    def compatible_read_json(path):
        data = original_read_json(path)
        if Path(path).name != "metrics.json" or "methods.json" in data.get("data_hashes", {}):
            return data
        bundle_hashes = [
            value.get("methods.json")
            for value in data.get("data_hashes", {}).values()
            if isinstance(value, dict) and value.get("methods.json")
        ]
        if not bundle_hashes or any(value != module.METHODS_SHA for value in bundle_hashes):
            raise ValueError(
                "Candidate was trained without the canonical cognitive method representations; "
                "retrain this Phase 4 run with the corrected trainer"
            )
        normalized = copy.deepcopy(data)
        normalized["data_hashes"]["methods.json"] = module.METHODS_SHA
        normalized.setdefault("config", {})["max_length"] = module.MAX_LENGTH
        return normalized

    module.read_json = compatible_read_json
    module.CHECKPOINT = relative_checkpoint.as_posix()
    sys.argv = [str(evaluator), "--root", str(root), "--threads", str(args.threads), "--evaluate"]
    return module.main()


if __name__ == "__main__":
    raise SystemExit(main())
