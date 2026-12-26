"""Trainer and Phase 5 tests: evaluation status, splits, historical checkpoints.

Run from ``ui/apps/chat``::

    python3 cli/tests/test_nyx_trainer_eval.py
"""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nyx_fixtures as fixtures  # noqa: E402
from nyx_dataset import SplitOptions, load_sources  # noqa: E402

CLI = Path(__file__).resolve().parents[1]
TRAINER = CLI / "nyx-decision-trainer.py"
RUNNER = CLI / "nyx-cognitive-evaluate.py"
INSPECT = CLI / "nyx-checkpoint-inspect.py"


def trainer_module():
    """The trainer script as a module, so its writer can be called without CUDA."""

    spec = importlib.util.spec_from_file_location("nyx_decision_trainer", TRAINER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(args, timeout=120):
    return subprocess.run(
        [sys.executable, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


class TrainerContract(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.model = self.root / "base-checkpoint"
        self.model.mkdir()
        self.output = self.root / "outputs"

    def tearDown(self):
        self.directory.cleanup()

    def trainer(self, data, *extra):
        return run(
            [
                str(TRAINER),
                "--model",
                str(self.model),
                "--output",
                str(self.output),
                "--data",
                str(data),
                "--check-only",
                *extra,
            ]
        )

    def test_bundle_training_keeps_every_partition(self):
        bundle = fixtures.write_bundle(self.root / "bundle")
        result = self.trainer(bundle)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("STRUCTURE: PASS", result.stdout)
        self.assertIn("EVALUATION_STATUS: partially_evaluated", result.stdout)
        self.assertIn("PARTITION: new_holdout evaluation 1", result.stdout)

    def test_zero_task_partitions_block_the_run_by_default(self):
        # WP-02: a required evaluation partition that is empty must stop the
        # run, not complete it quietly. This replaces the old expectation
        # that such a run exits 0 — that was the defect, not the contract.
        rows = [fixtures.record("t-1", "Task one.", "train", ["M-01"], [], ["M-02"])]
        bundle = fixtures.write_bundle(
            self.root / "bundle", rows=rows, assignments={"t-1": "train"}
        )
        result = self.trainer(bundle)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("EVALUATION: FAIL", result.stdout)
        self.assertIn("new_holdout", result.stdout)
        # The dataset report itself is unchanged: it still describes the
        # partitions honestly before the gate decides whether to stop.
        self.assertIn("EVALUATION_STATUS: not_evaluated", result.stdout)
        self.assertIn("PARTITION: new_holdout evaluation 0", result.stdout)
        events = [
            json.loads(line[len("NYX_EVENT ") :])
            for line in result.stdout.splitlines()
            if line.startswith("NYX_EVENT ")
        ]
        dataset = next(item for item in events if item["type"] == "dataset")["dataset"]
        self.assertEqual(dataset["evaluation"]["status"], "not_evaluated")
        self.assertEqual(
            dataset["evaluation"]["partitions"]["new_holdout"]["status"],
            "not_evaluated",
        )
        self.assertEqual(
            dataset["evaluation"]["partitions"]["new_holdout"]["tasks"],
            0,
        )

    def test_baseline_and_after_receive_identical_unscorable_accounting(self):
        import importlib.util
        from nyx_dataset.model import partition_accounting

        spec = importlib.util.spec_from_file_location("nyx_trainer", TRAINER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        path = fixtures.write_jsonl(
            self.root / "data.jsonl",
            [
                fixtures.jsonl_row("t-1", required=["M-01"], partition="train"),
                fixtures.jsonl_row("e-1", required=["M-01"], partition="holdout"),
                fixtures.jsonl_row("e-2", required=["M-02"], partition="holdout"),
            ],
        )
        dataset = load_sources([path], canonical_methods={"M-01": "Method 1"})
        parts = [p.name for p in dataset.evaluation_partitions()]
        eval_fn = lambda rows, unscorable=(): partition_accounting(rows, dataset.methods, unscorable)
        baseline = mod.evaluate_partitions(dataset, parts, eval_fn)
        after = mod.evaluate_partitions(dataset, parts, eval_fn)
        self.assertEqual(baseline["holdout"], after["holdout"])
        self.assertEqual(baseline["holdout"]["loaded_examples"], 2)
        self.assertEqual(baseline["holdout"]["scored_examples"], 1)
        self.assertEqual(baseline["holdout"]["skipped_examples"], 1)
        self.assertEqual(baseline["holdout"]["skip_reasons"], {"unscorable_missing_required": 1})

    def test_zero_task_partitions_proceed_when_explicitly_waived(self):
        # The override lets a run complete, but it must say so plainly and
        # must never claim the checkpoint was evaluated.
        rows = [fixtures.record("t-1", "Task one.", "train", ["M-01"], [], ["M-02"])]
        bundle = fixtures.write_bundle(
            self.root / "bundle", rows=rows, assignments={"t-1": "train"}
        )
        result = self.trainer(bundle, "--allow-unevaluated")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("EVALUATION: WAIVED", result.stdout)
        self.assertIn("new_holdout", result.stdout)

    def test_a_populated_but_unscorable_partition_still_blocks(self):
        # apply_catalog() only excludes an example from its partition when
        # its REQUIRED method is missing from the catalog. An example with
        # no required and no irrelevant methods at all (an abstain-style
        # case, like the "greeting" example in cognitive.py) is never
        # excluded — it stays in the partition, but produces no identifiers
        # for evaluate() to score. That must block the same as an empty
        # partition: holding a row is not the same as being measurable.
        rows = [
            fixtures.record("t-1", "Task one.", "train", ["M-01"], [], ["M-02"]),
            fixtures.record("t-2", "No method applies here.", "new_holdout", [], [], []),
        ]
        bundle = fixtures.write_bundle(
            self.root / "bundle",
            rows=rows,
            assignments={"t-1": "train", "t-2": "new_holdout"},
        )
        result = self.trainer(bundle)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("EVALUATION: FAIL", result.stdout)
        self.assertIn("zero are scorable", result.stdout)
        # The partition itself does hold the row — this distinguishes the
        # case from the plain-empty-partition test above.
        self.assertIn("PARTITION: new_holdout evaluation 1", result.stdout)

    def test_jsonl_without_a_split_refuses_and_names_the_options(self):
        path = fixtures.write_jsonl(
            self.root / "data.jsonl",
            [fixtures.jsonl_row(f"e-{index}", task_group=f"g-{index}") for index in range(4)],
        )
        result = self.trainer(path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("STRUCTURE: FAIL", result.stdout)
        self.assertIn("partition", result.stdout)
        self.assertIn(".split.json", result.stdout)
        self.assertIn("--split-generate", result.stdout)

    def test_check_only_never_writes_a_generated_sidecar(self):
        # The documented structural check: --split-generate --check-only, no --split-dry-run.
        path = fixtures.write_jsonl(
            self.root / "data.jsonl",
            [fixtures.jsonl_row(f"e-{index}", task_group=f"g-{index // 2}") for index in range(16)],
        )
        sidecar = path.with_name(path.name + ".split.json")
        result = self.trainer(path, "--split-generate", "--split-seed", "11")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(sidecar.exists(), "check-only wrote " + str(sidecar))
        self.assertEqual(
            sorted(item.name for item in self.root.iterdir()),
            ["base-checkpoint", "data.jsonl"],
        )
        line = next(item for item in result.stdout.splitlines() if item.startswith("SPLIT: "))
        split = json.loads(line[len("SPLIT: ") :])
        self.assertFalse(split["written"])
        self.assertGreaterEqual(split["records"]["holdout"], 1)
        self.assertEqual(split["path"], str(sidecar))

    def test_preview_never_writes_a_generated_sidecar(self):
        # Exactly the argv the manager's preview() builds: argsFor + --check-only + --split-dry-run.
        path = fixtures.write_jsonl(
            self.root / "data.jsonl",
            [fixtures.jsonl_row(f"e-{index}", task_group=f"g-{index // 2}") for index in range(16)],
        )
        sidecar = path.with_name(path.name + ".split.json")
        result = self.trainer(path, "--split-generate", "--split-dry-run", "--split-seed", "5")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(sidecar.exists(), "preview wrote " + str(sidecar))
        self.assertIn('"written":false', result.stdout)

    def test_a_missing_required_catalog_method_never_becomes_negative_only_training(self):
        path = fixtures.write_jsonl(
            self.root / "data.jsonl",
            [
                fixtures.jsonl_row("e-1", required=["M-03"], partition="train"),
                fixtures.jsonl_row("e-2", required=["M-01"], partition="train"),
                fixtures.jsonl_row("e-3", required=["M-01"], partition="holdout"),
            ],
        )
        methods = self.root / "methods.json"
        methods.write_text(
            json.dumps({"M-01": "Method one", "M-02": "Method two"}), encoding="utf-8"
        )
        result = self.trainer(path, "--methods-file", str(methods))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("STRUCTURE: PASS", result.stdout)
        # e-1 is excluded, so only e-2's positive/negative pair remains. Trained as
        # negative-only it would have contributed two more negative pairs.
        self.assertIn("TRAIN_PAIRS: 2", result.stdout)
        self.assertIn("unscorable_example", result.stdout)
        self.assertIn("e-1", result.stdout)
        events = [
            json.loads(line[len("NYX_EVENT ") :])
            for line in result.stdout.splitlines()
            if line.startswith("NYX_EVENT ")
        ]
        dataset = next(item for item in events if item["type"] == "dataset")["dataset"]
        self.assertEqual(dataset["unscorable"]["total"], 1)
        self.assertEqual(dataset["unscorable"]["examples"][0]["task_id"], "e-1")
        self.assertEqual(dataset["unscorable"]["examples"][0]["missing_required"], ["M-03"])
        self.assertEqual(dataset["partitions"]["train"]["tasks"], 1)
        self.assertEqual(dataset["partitions"]["train"]["positive"], 1)
        self.assertEqual(dataset["partitions"]["train"]["negative"], 1)

    def test_generated_split_is_written_beside_the_dataset_and_reused(self):
        path = fixtures.write_jsonl(
            self.root / "data.jsonl",
            [fixtures.jsonl_row(f"e-{index}", task_group=f"g-{index // 2}") for index in range(16)],
        )
        dry = self.trainer(path, "--split-generate", "--split-seed", "11", "--split-dry-run")
        self.assertEqual(dry.returncode, 0, dry.stdout + dry.stderr)
        sidecar = path.with_name(path.name + ".split.json")
        self.assertFalse(sidecar.exists())

        # A run that is not --check-only persists the split it used. The writer is
        # called directly here because a real run needs CUDA; --check-only no longer
        # writes, which is what the test above pins down.
        dataset = load_sources([path], SplitOptions(generate=True, seed=11, ratio=0.20))
        written = trainer_module().persist_generated_splits(dataset, dry_run=False)
        self.assertEqual(len(written), 1)
        self.assertTrue(written[0]["written"])
        self.assertTrue(sidecar.exists())
        document = json.loads(sidecar.read_text(encoding="utf-8"))
        self.assertEqual(document["schema"], "nyx.dataset.split.v1")
        self.assertEqual(document["seed"], 11)
        self.assertEqual(document["strategy"], "group")
        self.assertEqual(document["group_field"], "task_group")
        self.assertIn("assignments", document)

        second = self.trainer(path, "--split-generate", "--split-seed", "999")
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        again = json.loads(sidecar.read_text(encoding="utf-8"))
        self.assertEqual(document["assignments"], again["assignments"])
        self.assertIn("existing_split_reused", second.stdout)

    def test_generated_split_reports_group_and_record_counts(self):
        path = fixtures.write_jsonl(
            self.root / "data.jsonl",
            [fixtures.jsonl_row(f"e-{index}", task_group=f"g-{index // 2}") for index in range(16)],
        )
        result = self.trainer(path, "--split-generate", "--split-seed", "3", "--split-dry-run")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        line = next(item for item in result.stdout.splitlines() if item.startswith("SPLIT: "))
        split = json.loads(line[len("SPLIT: ") :])
        self.assertEqual(split["groups"]["total"], 8)
        self.assertGreaterEqual(split["groups"]["holdout"], 1)
        self.assertGreaterEqual(split["records"]["holdout"], 1)
        self.assertIn("limited_confidence", split["groups"])


    def test_split_evidence_is_source_local_for_multiple_datasets(self):
        source_a = fixtures.write_jsonl(
            self.root / "a.jsonl",
            [
                fixtures.jsonl_row(
                    f"a-{index}",
                    partition="train" if index < 8 else "holdout",
                )
                for index in range(10)
            ],
        )
        source_b = fixtures.write_jsonl(
            self.root / "b.jsonl",
            [
                fixtures.jsonl_row(
                    f"b-{index}",
                    partition="train" if index < 4 else "holdout",
                )
                for index in range(5)
            ],
        )

        dataset = load_sources([source_a, source_b])
        evidence = trainer_module().split_evidence(dataset)
        by_dataset = {item["dataset"]: item["partition_counts"] for item in evidence}

        self.assertEqual(by_dataset[str(source_a.resolve())], {"train": 8, "holdout": 2})
        self.assertEqual(by_dataset[str(source_b.resolve())], {"train": 4, "holdout": 1})
        self.assertEqual(
            {name: counts["tasks"] for name, counts in dataset.partition_counts().items()},
            {"holdout": 3, "train": 12},
        )


FAKE_EVALUATOR = '''
import json
import os
import sys

METHODS_SHA = "e" * 64
MAX_LENGTH = 256
CHECKPOINT = None


def read_json(path):
    with open(path, encoding="utf-8-sig") as handle:
        return json.load(handle)


def main():
    arguments = sys.argv[1:]
    root = arguments[arguments.index("--root") + 1]
    metrics = os.path.join(root, CHECKPOINT, "metrics.json")
    data = read_json(metrics) if os.path.isfile(metrics) else {}
    hashes = data.get("data_hashes") or {}
    recorded = hashes.get("methods.json")
    if recorded is not None and recorded != METHODS_SHA:
        # A stand-in for the evaluator's own strict byte-hash refusal.
        raise SystemExit(2)
    print(json.dumps({
        "status": "PASS",
        "cases": [{"case": "c-1", "relevance_check": "PASS"}],
        "quality_status": "MEASURED",
    }))
    return 0
'''


class Phase5(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.evaluator = self.root / "cognitive.py"
        self.evaluator.write_text(FAKE_EVALUATOR, encoding="utf-8")
        (self.root / "decision" / "bridge").mkdir(parents=True)
        (self.root / "decision" / "bridge" / "methods.json").write_text(
            json.dumps(fixtures.METHODS), encoding="utf-8"
        )
        self.checkpoints = self.root / "checkpoints"
        self.checkpoints.mkdir()

    def tearDown(self):
        self.directory.cleanup()

    def checkpoint(self, name, metrics):
        directory = self.checkpoints / name
        directory.mkdir()
        (directory / "config.json").write_text("{}", encoding="utf-8")
        (directory / "model.safetensors").write_bytes(b"weights")
        if metrics is not None:
            (directory / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        return directory

    def test_evaluator_compares_method_set_hash_without_false_drift(self):
        import hashlib
        import importlib.util
        from nyx_dataset.diagnostics import method_set_hash

        spec = importlib.util.spec_from_file_location(
            "nyx_eval", Path(__file__).resolve().parents[1] / "nyx-cognitive-evaluate.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        expected = method_set_hash(fixtures.METHODS)
        recorded, kind = mod.recorded_catalog_hash({
            "dataset": {"method_set_hash": expected},
            "data_hashes": {"methods.json": "raw-file-hash-different"},
        })
        self.assertEqual((recorded, kind), (expected, "method_set_hash"))
        legacy, legacy_kind = mod.recorded_catalog_hash({
            "data_hashes": {"methods.json": "raw-file-hash-only"},
        })
        self.assertEqual((legacy, legacy_kind), ("raw-file-hash-only", "file_sha256"))
        none_hash, none_kind = mod.recorded_catalog_hash({})
        self.assertEqual((none_hash, none_kind), (None, None))

        ckpt = self.checkpoint(
            "with-set-hash",
            {
                "config": {"max_length": 256},
                "dataset": {"method_set_hash": expected},
                "data_hashes": {"methods.json": "e" * 64},
            },
        )
        res = self.evaluate(ckpt)
        self.assertEqual(res.returncode, 0, res.stderr)
        report = json.loads(res.stdout)
        self.assertEqual(report["contract"]["catalog"]["status"], "match")
        self.assertEqual(report["contract"]["shims"], [])

    def test_wp04_provenance_fingerprint_and_weight_hashes(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("nyx_trainer", TRAINER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        r1 = fixtures.jsonl_row("e-1", required=["M-01"], partition="holdout")
        r1["request"] = "query one"
        r2 = fixtures.jsonl_row("e-1", required=["M-01"], partition="holdout")
        r2["request"] = "query two"
        p1 = fixtures.write_jsonl(self.root / "d1.jsonl", [r1])
        p2 = fixtures.write_jsonl(self.root / "d2.jsonl", [r2])
        d1 = load_sources([p1], canonical_methods={"M-01": "Method 1"})
        d2 = load_sources([p2], canonical_methods={"M-01": "Method 1"})
        fp1 = mod.evaluation_fingerprint(d1, ["holdout"], "cat-1")
        fp2 = mod.evaluation_fingerprint(d2, ["holdout"], "cat-1")
        self.assertNotEqual(fp1, fp2)

        empty_dir = self.root / "empty_ckpt"
        empty_dir.mkdir()
        self.assertEqual(mod.parent_weight_hashes(empty_dir), "unknown")
        (empty_dir / "model.safetensors").write_bytes(b"abc")
        hashes = mod.parent_weight_hashes(empty_dir)
        self.assertIn("model.safetensors", hashes)

    def legacy_metrics(self):
        return {
            "status": "EXPERIMENTAL_NOT_PROMOTED",
            "model_source": "D:/NYX/decision/checkpoints/inclusive-20261206T235513749812Z",
            "training": {"steps": 132, "mean_loss": 0.6146917333261985},
            "baseline": {
                "regression": {"tasks": 0},
                "new_holdout": {"tasks": 0},
                "expanded_holdout": {"tasks": 0},
                "related_holdout": {"tasks": 0},
            },
            "after": {
                "regression": {"tasks": 0},
                "new_holdout": {"tasks": 0},
                "expanded_holdout": {"tasks": 0},
                "related_holdout": {"tasks": 0},
            },
            "data_hashes": {
                "methods.json": None,
                "bundles": {"D:/NYX/decision/datasets/raw": {"methods.json": "a" * 64}},
            },
        }

    def evaluate(self, checkpoint):
        return run(
            [
                str(RUNNER),
                "--evaluator",
                str(self.evaluator),
                "--root",
                str(self.root),
                "--checkpoint",
                str(checkpoint),
                "--threads",
                "1",
                "--methods-file",
                str(self.root / "decision" / "bridge" / "methods.json"),
            ]
        )

    def test_historical_checkpoint_is_evaluated_not_refused(self):
        checkpoint = self.checkpoint("inclusive-20261217T003554642379Z", self.legacy_metrics())
        before = (checkpoint / "metrics.json").read_bytes()
        result = self.evaluate(checkpoint)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"], "PASS")
        contract = report["contract"]
        self.assertEqual(contract["catalog"]["status"], "drift")
        self.assertEqual(contract["training_evaluation"]["status"], "not_evaluated")
        self.assertIn("first real measurement", contract["training_evaluation"]["reason"])
        self.assertEqual(contract["persisted"], False)
        self.assertTrue(contract["shims"])
        self.assertEqual((checkpoint / "metrics.json").read_bytes(), before)

    def test_checkpoint_without_metadata_is_evaluated(self):
        checkpoint = self.checkpoint("inclusive-20261206T235513749812Z", None)
        result = self.evaluate(checkpoint)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["contract"]["checkpoint"]["kind"], "minimal")
        self.assertEqual(report["contract"]["catalog"]["status"], "unknown")

    def test_inspect_is_read_only(self):
        checkpoint = self.checkpoint("inclusive-20261217T003554642379Z", self.legacy_metrics())
        before = {path.name: path.read_bytes() for path in checkpoint.iterdir()}
        result = run(
            [
                str(INSPECT),
                "--checkpoint",
                str(checkpoint),
                "--methods-file",
                str(self.root / "decision" / "bridge" / "methods.json"),
            ]
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads(result.stdout)
        self.assertFalse(report["mutated"])
        self.assertEqual(report["inventory"]["weights"], ["model.safetensors"])
        self.assertEqual(report["training_evaluation"]["status"], "not_evaluated")
        self.assertEqual(report["catalog"]["status"], "drift")
        self.assertEqual(
            {path.name: path.read_bytes() for path in checkpoint.iterdir()}, before
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
