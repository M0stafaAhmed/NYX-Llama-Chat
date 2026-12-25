"""Adapter tests: partitions, split precedence, reproducibility, negatives.

Run from ``ui/apps/chat``::

    python3 cli/tests/test_nyx_dataset.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nyx_fixtures as fixtures  # noqa: E402
from nyx_dataset import DatasetError, SplitOptions, load_sources  # noqa: E402
from nyx_dataset import split as splits  # noqa: E402


class BundleAdapter(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def test_every_historical_partition_is_preserved(self):
        bundle = fixtures.write_bundle(self.root / "bundle")
        dataset = load_sources([bundle])
        counts = {name: len(part.examples) for name, part in dataset.partitions.items()}
        self.assertEqual(
            counts,
            {
                "train": 2,
                "regression": 1,
                "new_holdout": 1,
                "expanded_holdout": 1,
                "related_holdout": 0,
                "quarantine": 1,
            },
        )
        self.assertEqual(dataset.partitions["train"].kind, "train")
        self.assertEqual(dataset.partitions["new_holdout"].kind, "evaluation")
        self.assertEqual(dataset.partitions["quarantine"].kind, "quarantine")
        self.assertEqual(dataset.sources[0].review_log[0]["status"], "approved")
        self.assertEqual(dataset.sources[0].revision, fixtures.REVISION)
        example = dataset.partitions["train"].examples[0]
        self.assertEqual(example.source_revision, fixtures.REVISION)
        self.assertEqual(example.record["review_status"], "approved")
        self.assertEqual(example.record["label_rationale"], "fixture")
        self.assertEqual(len(dataset.methods), 3)

    def test_identity_findings_do_not_block_the_load(self):
        rows = [
            fixtures.record(task_id, task, partition, required, optional, irrelevant)
            for task_id, task, partition, required, optional, irrelevant in fixtures.BUNDLE_ROWS
        ]
        for row in rows:
            row["source_revision"] = "0" * 40
        bundle = fixtures.write_bundle(self.root / "bundle", rows=rows)
        dataset = load_sources([bundle])
        codes = {item.code for item in dataset.diagnostics}
        self.assertIn("bundle_revision_drift", codes)
        self.assertEqual(len(dataset.examples), 6)

    def test_declared_count_drift_is_reported(self):
        bundle = fixtures.write_bundle(
            self.root / "bundle", counts={"train": {"tasks": 99, "positive": 0, "negative": 0}}
        )
        dataset = load_sources([bundle])
        self.assertIn("bundle_count_drift", {item.code for item in dataset.diagnostics})

    def test_structural_damage_still_fails(self):
        bundle = fixtures.write_bundle(self.root / "bundle")
        manifest = (bundle / "split.json").read_text(encoding="utf-8")
        (bundle / "split.json").write_text(manifest.replace('"t-1"', '"t-99"'), encoding="utf-8")
        with self.assertRaises(DatasetError):
            load_sources([bundle])


class JsonlAdapter(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def test_record_partition_field_wins(self):
        path = fixtures.write_jsonl(
            self.root / "data.jsonl",
            [fixtures.jsonl_row(f"e-{index}", partition="train" if index % 2 else "holdout")
             for index in range(6)],
        )
        dataset = load_sources([path])
        self.assertEqual(dataset.sources[0].split["source"], "record_field")
        self.assertEqual(len(dataset.partitions["train"].examples), 3)
        self.assertEqual(len(dataset.partitions["holdout"].examples), 3)
        self.assertEqual(dataset.evaluation_status()["status"], "evaluated")

    def test_record_and_companion_must_agree(self):
        rows = [fixtures.jsonl_row(f"e-{index}", partition="train") for index in range(4)]
        path = fixtures.write_jsonl(self.root / "data.jsonl", rows)
        fixtures.write_split(
            path.with_name(path.name + ".split.json"),
            {"e-0": "train", "e-1": "train", "e-2": "holdout", "e-3": "train"},
        )
        with self.assertRaises(DatasetError) as caught:
            load_sources([path])
        self.assertIn("Partition conflict", str(caught.exception))
        self.assertIn("e-2", str(caught.exception))

    def test_record_and_companion_agreement_is_recorded(self):
        rows = [fixtures.jsonl_row(f"e-{index}", partition="train" if index else "holdout")
                for index in range(4)]
        path = fixtures.write_jsonl(self.root / "data.jsonl", rows)
        fixtures.write_split(
            path.with_name(path.name + ".split.json"),
            {"e-0": "holdout", "e-1": "train", "e-2": "train", "e-3": "train"},
        )
        dataset = load_sources([path])
        self.assertEqual(len(dataset.partitions["holdout"].examples), 1)
        self.assertIn("split_sources_agree", {item.code for item in dataset.diagnostics})

    def test_companion_split_file_is_second(self):
        path = fixtures.write_jsonl(
            self.root / "data.jsonl", [fixtures.jsonl_row(f"e-{index}") for index in range(6)]
        )
        fixtures.write_split(
            path.with_name(path.name + ".split.json"),
            {"e-0": "train", "e-1": "train", "e-2": "train", "e-3": "validation",
             "e-4": "validation", "e-5": "quarantine"},
        )
        dataset = load_sources([path], SplitOptions(generate=True, seed=1, ratio=0.5))
        self.assertNotIn(
            "generated_evaluation_split", {item.code for item in dataset.diagnostics}
        )
        self.assertIn("existing_split_reused", {item.code for item in dataset.diagnostics})
        self.assertEqual(len(dataset.partitions["validation"].examples), 2)
        self.assertEqual(dataset.partitions["validation"].kind, "evaluation")
        self.assertEqual(len(dataset.partitions["quarantine"].examples), 1)

    def test_generated_split_is_reproducible(self):
        rows = [
            fixtures.jsonl_row(f"e-{index}", task_group=f"g-{index // 2}") for index in range(20)
        ]
        path = fixtures.write_jsonl(self.root / "data.jsonl", rows)
        first = load_sources([path], SplitOptions(generate=True, seed=7, ratio=0.25))
        second = load_sources([path], SplitOptions(generate=True, seed=7, ratio=0.25))
        other = load_sources([path], SplitOptions(generate=True, seed=8, ratio=0.25))
        left = first.sources[0].split["assignments"]
        right = second.sources[0].split["assignments"]
        different = other.sources[0].split["assignments"]
        self.assertEqual(left, right)
        self.assertNotEqual(left, different)
        self.assertEqual(first.sources[0].split["seed"], 7)
        self.assertEqual(first.sources[0].split["parameters"]["holdout_ratio"], 0.25)
        self.assertEqual(first.sources[0].split["schema"], splits.SCHEMA)

    def test_generated_split_keeps_groups_together(self):
        rows = [
            fixtures.jsonl_row(f"e-{index}", task_group=f"g-{index // 3}") for index in range(24)
        ]
        path = fixtures.write_jsonl(self.root / "data.jsonl", rows)
        dataset = load_sources([path], SplitOptions(generate=True, seed=5, ratio=0.25))
        by_group = {}
        for example in dataset.examples:
            by_group.setdefault(example.group, set()).add(example.partition)
        self.assertTrue(all(len(partitions) == 1 for partitions in by_group.values()))
        split = dataset.sources[0].split
        self.assertEqual(split["strategy"], "group")
        self.assertEqual(split["group_field"], "task_group")
        self.assertGreaterEqual(split["groups"]["holdout"], 1)
        self.assertEqual(split["groups"]["limited_confidence"], split["groups"]["holdout"] < 16)

    def test_generation_without_groups_refuses(self):
        path = fixtures.write_jsonl(
            self.root / "data.jsonl", [fixtures.jsonl_row(f"e-{index}") for index in range(6)]
        )
        with self.assertRaises(DatasetError) as caught:
            load_sources([path], SplitOptions(generate=True, seed=1, ratio=0.2))
        self.assertIn("grouping information is unavailable", str(caught.exception))

    def test_record_level_grouping_is_an_explicit_setting(self):
        path = fixtures.write_jsonl(
            self.root / "data.jsonl", [fixtures.jsonl_row(f"e-{index}") for index in range(10)]
        )
        dataset = load_sources(
            [path], SplitOptions(generate=True, seed=1, ratio=0.2, strategy="record")
        )
        self.assertEqual(dataset.sources[0].split["strategy"], "record")
        self.assertIsNone(dataset.sources[0].split["group_field"])

    def test_generation_needs_an_explicit_choice(self):
        path = fixtures.write_jsonl(
            self.root / "data.jsonl", [fixtures.jsonl_row(f"e-{index}") for index in range(4)]
        )
        with self.assertRaises(DatasetError) as caught:
            load_sources([path])
        message = str(caught.exception)
        self.assertIn("partition", message)
        self.assertIn(".split.json", message)
        self.assertIn("--split-generate", message)

    def test_invalid_split_schema_is_rejected_cleanly(self):
        path = fixtures.write_jsonl(
            self.root / "data.jsonl",
            [fixtures.jsonl_row(f"e-{index}", partition="train") for index in range(2)],
        )
        sidecar = path.with_name(path.name + ".split.json")
        fixtures.write_split(
            sidecar,
            {"e-0": "train", "e-1": "holdout"},
            schema="nyx.dataset.split.v2",
        )
        with self.assertRaises(DatasetError) as caught:
            load_sources([path])
        message = str(caught.exception)
        self.assertIn("Unsupported split schema", message)
        self.assertIn("nyx.dataset.split.v2", message)
        self.assertIn("nyx.dataset.split.v1", message)

    def test_the_old_unchecked_schema_is_rejected_too(self):
        # V3's own fixture wrote this schema and the parser never looked at it.
        path = fixtures.write_jsonl(
            self.root / "data.jsonl",
            [fixtures.jsonl_row(f"e-{index}", partition="train") for index in range(2)],
        )
        sidecar = path.with_name(path.name + ".split.json")
        fixtures.write_split(
            sidecar, {"e-0": "train", "e-1": "holdout"}, schema="nyx.split.v1"
        )
        with self.assertRaises(DatasetError) as caught:
            load_sources([path])
        self.assertIn("Unsupported split schema", str(caught.exception))

    def test_non_object_assignments_are_rejected(self):
        path = fixtures.write_jsonl(
            self.root / "data.jsonl",
            [fixtures.jsonl_row(f"e-{index}", partition="train") for index in range(2)],
        )
        sidecar = path.with_name(path.name + ".split.json")
        sidecar.write_text(
            json.dumps(
                {
                    "schema": splits.SCHEMA,
                    "assignments": [["e-0", "train"], ["e-1", "holdout"]],
                }
            ),
            encoding="utf-8",
        )
        with self.assertRaises(DatasetError) as caught:
            load_sources([path])
        message = str(caught.exception)
        self.assertIn("assignments object", message)
        self.assertIn("list", message)

    def test_unsupported_partition_name_is_rejected(self):
        path = fixtures.write_jsonl(
            self.root / "data.jsonl",
            [fixtures.jsonl_row(f"e-{index}", partition="train") for index in range(2)],
        )
        sidecar = path.with_name(path.name + ".split.json")
        fixtures.write_split(sidecar, {"e-0": "train", "e-1": "evaluation"})
        with self.assertRaises(DatasetError) as caught:
            load_sources([path])
        self.assertIn("unsupported partition", str(caught.exception))

    def test_generated_split_never_produces_an_empty_side(self):
        path = fixtures.write_jsonl(
            self.root / "data.jsonl",
            [fixtures.jsonl_row(f"e-{index}", task_group=f"g-{index}") for index in range(3)],
        )
        dataset = load_sources([path], SplitOptions(generate=True, seed=3, ratio=0.01))
        self.assertEqual(len(dataset.partitions["train"].examples), 2)
        self.assertEqual(len(dataset.partitions["holdout"].examples), 1)


class EvaluationStatus(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def test_empty_partitions_are_not_evaluated(self):
        rows = [
            fixtures.record("t-1", "Task one.", "train", ["M-01"], [], ["M-02"]),
            fixtures.record("t-2", "Task two.", "regression", ["M-01"], [], ["M-02"]),
        ]
        bundle = fixtures.write_bundle(
            self.root / "bundle",
            rows=rows,
            assignments={"t-1": "train", "t-2": "regression"},
        )
        dataset = load_sources([bundle])
        status = dataset.evaluation_status()
        self.assertEqual(status["status"], "partially_evaluated")
        self.assertEqual(status["partitions"]["regression"]["status"], "evaluated")
        self.assertEqual(status["partitions"]["new_holdout"]["status"], "not_evaluated")
        self.assertEqual(status["partitions"]["new_holdout"]["tasks"], 0)

    def test_a_bundle_with_no_holdout_rows_is_not_evaluated(self):
        rows = [fixtures.record("t-1", "Task one.", "train", ["M-01"], [], ["M-02"])]
        bundle = fixtures.write_bundle(
            self.root / "bundle", rows=rows, assignments={"t-1": "train"}
        )
        status = load_sources([bundle]).evaluation_status()
        self.assertEqual(status["status"], "not_evaluated")
        self.assertEqual(
            sorted(status["partitions"]),
            ["expanded_holdout", "new_holdout", "regression", "related_holdout"],
        )
        self.assertTrue(
            all(item["tasks"] == 0 for item in status["partitions"].values())
        )

    def test_populated_partition_with_zero_scored_pairs_is_not_evaluated(self):
        path = fixtures.write_jsonl(
            self.root / "data.jsonl",
            [
                fixtures.jsonl_row("e-1", required=["M-01"], partition="train"),
                fixtures.jsonl_row(
                    "e-2",
                    required=[],
                    candidates=[],
                    partition="holdout",
                ),
            ],
        )
        status = load_sources([path]).evaluation_status()
        holdout = status["partitions"]["holdout"]
        self.assertEqual(status["status"], "not_evaluated")
        self.assertEqual(holdout["status"], "not_evaluated")
        self.assertEqual(holdout["loaded_examples"], 1)
        self.assertEqual(holdout["eligible_examples"], 1)
        self.assertEqual(holdout["scored_examples"], 0)
        self.assertEqual(holdout["skipped_examples"], 1)
        self.assertEqual(holdout["skip_reasons"], {"no_scorable_methods": 1})
        self.assertEqual(holdout["generated_pairs"], 0)
        self.assertEqual(holdout["scored_pairs"], 0)
        self.assertEqual(holdout["abstention_examples"], 0)

    def test_abstention_examples_are_counted_in_partition_accounting(self):
        r1 = fixtures.jsonl_row("e-1", required=["M-01"], partition="train")
        r2 = fixtures.jsonl_row("e-2", required=[], candidates=[], partition="holdout")
        r2["abstain"] = True
        path = fixtures.write_jsonl(self.root / "abstain.jsonl", [r1, r2])
        status = load_sources([path]).evaluation_status()
        holdout = status["partitions"]["holdout"]
        self.assertEqual(holdout["abstention_examples"], 1)
        self.assertEqual(holdout["skip_reasons"], {"abstention_no_candidates": 1})


class CandidateSemantics(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def test_a_method_outside_candidates_is_never_a_negative(self):
        path = fixtures.write_jsonl(
            self.root / "data.jsonl",
            [
                fixtures.jsonl_row("e-1", required=["M-01"], partition="train"),
                fixtures.jsonl_row("e-2", required=["M-01"], partition="holdout"),
            ],
        )
        dataset = load_sources([path])
        example = dataset.partitions["train"].examples[0]
        self.assertEqual(example.irrelevant, ["M-02", "M-03"])
        self.assertEqual(example.scoring_universe, ["M-01", "M-02", "M-03"])

    def test_the_catalog_only_drops_labels(self):
        path = fixtures.write_jsonl(
            self.root / "data.jsonl",
            [
                fixtures.jsonl_row("e-1", required=["M-01"], partition="train"),
                fixtures.jsonl_row("e-2", required=["M-01"], partition="holdout"),
            ],
        )
        dataset = load_sources([path], canonical_methods={"M-01": "Method one"}, canonical_methods_hash="a" * 64)
        example = dataset.partitions["train"].examples[0]
        self.assertEqual(example.required, ["M-01"])
        self.assertEqual(example.irrelevant, [])
        codes = {item.code for item in dataset.diagnostics}
        self.assertIn("catalog_dropped_labels", codes)
        self.assertEqual(sorted(dataset.methods), ["M-01"])


    def test_missing_required_label_is_unscorable_not_negative(self):
        path = fixtures.write_jsonl(
            self.root / "data.jsonl",
            [
                fixtures.jsonl_row("e-1", required=["M-03"], partition="train"),
                fixtures.jsonl_row("e-2", required=["M-01"], partition="holdout"),
            ],
        )
        dataset = load_sources(
            [path],
            canonical_methods={"M-01": "Method one", "M-02": "Method two"},
            canonical_methods_hash="a" * 64,
        )
        example = next(item for item in dataset.examples if item.task_id == "e-1")
        # The label is unchanged, so the example's semantic target is still a positive route.
        self.assertEqual(example.required, ["M-03"])
        self.assertEqual(example.irrelevant, ["M-01", "M-02"])
        # ... and the example is not trainable or evaluable, rather than negative-only.
        self.assertTrue(example.unscorable)
        self.assertEqual(example.missing_required, ["M-03"])
        self.assertNotIn("e-1", [item.task_id for item in dataset.partitions["train"].examples])
        self.assertEqual(len(dataset.partitions["train"].examples), 0)
        codes = {item.code for item in dataset.diagnostics}
        self.assertIn("unscorable_example", codes)
        self.assertIn("catalog_unscorable_examples", codes)
        described = dataset.describe()
        self.assertEqual(described["unscorable"]["total"], 1)
        self.assertEqual(described["unscorable"]["examples"][0]["task_id"], "e-1")
        self.assertEqual(described["partitions"]["train"]["tasks"], 0)

    def test_missing_irrelevant_labels_are_dropped_without_new_labels(self):
        path = fixtures.write_jsonl(
            self.root / "data.jsonl",
            [
                fixtures.jsonl_row("e-1", required=["M-01"], partition="train"),
                fixtures.jsonl_row("e-2", required=["M-01"], partition="holdout"),
            ],
        )
        candidates = {"M-01", "M-02", "M-03"}
        dataset = load_sources(
            [path],
            canonical_methods={"M-01": "Method one"},
            canonical_methods_hash="a" * 64,
        )
        example = dataset.partitions["train"].examples[0]
        self.assertEqual(example.required, ["M-01"])
        self.assertEqual(example.irrelevant, [])
        self.assertEqual(example.scoring_universe, ["M-01"])
        self.assertEqual(sorted(dataset.methods), ["M-01"])
        # Nothing was invented: every surviving label was already on the record.
        labels = set(example.required + example.optional + example.irrelevant + example.uncertain)
        self.assertTrue(labels <= candidates)
        self.assertIn("catalog_dropped_labels", {item.code for item in dataset.diagnostics})
        self.assertFalse(example.unscorable)

    def test_missing_optional_label_is_preserved_as_a_diagnostic(self):
        rows = [
            fixtures.record("t-1", "Task one.", "train", ["M-01"], ["M-03"], []),
            fixtures.record("t-2", "Task two.", "new_holdout", ["M-01"], [], ["M-02"]),
        ]
        bundle = fixtures.write_bundle(
            self.root / "bundle",
            rows=rows,
            assignments={"t-1": "train", "t-2": "new_holdout"},
        )
        dataset = load_sources(
            [bundle],
            canonical_methods={"M-01": "Method one", "M-02": "Method two"},
            canonical_methods_hash="a" * 64,
        )
        example = dataset.partitions["train"].examples[0]
        self.assertEqual(example.optional, ["M-03"])
        self.assertNotIn("M-03", example.scoring_universe)
        self.assertFalse(example.unscorable)
        self.assertIn("catalog_dropped_labels", {item.code for item in dataset.diagnostics})


if __name__ == "__main__":
    unittest.main(verbosity=2)
