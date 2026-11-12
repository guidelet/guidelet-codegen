import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import test_pilot as harness
from jsonschema import ValidationError, validate

from codegen.concepts import SCHEMA_VERSION, load_catalog, validate_schema_catalog
from codegen.fidelity.metrics import compute_metrics, jaccard, render_report
from config.settings import REPO_ROOT

APPROACHES, approach, problem = harness.APPROACHES, harness.approach, harness.problem


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.catalog = load_catalog()
        self.schemas = {
            name: json.loads(
                (REPO_ROOT / f"schemas/{name}.schema.json").read_text(encoding="utf-8")
            )
            for name in ("approach", "fidelity")
        }

    def test_actual_export_and_schemas(self):
        self.assertEqual(len(self.catalog.concepts), 46)
        self.assertEqual(len(self.catalog.prerequisites), 56)
        self.assertEqual(self.catalog.levels["graph-bfs"], "L4")
        validate_schema_catalog(self.schemas, self.catalog)
        snapshot = self.catalog.snapshot()
        self.assertEqual(snapshot["export_date"], "2026-10-29")
        self.assertEqual(snapshot["source"], "guidelet-data-system concept table")

    def test_unknown_ids_and_names_are_invalid_in_both_schemas(self):
        for invalid in (
            "popcount",
            "BFS",
            "graph_bfs",
            "Graph-Bfs",
            "Duyệt đồ thị theo chiều rộng (BFS)",
        ):
            with self.subTest(invalid=invalid):
                item = {**APPROACHES[0], "requiredConcepts": [invalid]}
                with self.assertRaises(ValidationError):
                    validate([item], self.schemas["approach"])
                inferred = {
                    "requiredConcepts": [invalid],
                    "unmappedConcepts": [],
                    "timeTypical": "O(n)",
                    "timeWorst": "O(n)",
                }
                with self.assertRaises(ValidationError):
                    validate(inferred, self.schemas["fidelity"])

    def test_unmapped_names_allowed_without_inventing_ids(self):
        item = {
            **APPROACHES[0],
            "requiredConcepts": [],
            "unmappedConcepts": ["Popcount"],
        }
        validate([item], self.schemas["approach"])
        validate(
            {
                key: item[key]
                for key in (
                    "requiredConcepts",
                    "unmappedConcepts",
                    "timeTypical",
                    "timeWorst",
                )
            },
            self.schemas["fidelity"],
        )
        with self.assertRaises(ValidationError):
            validate([{**item, "unmappedConcepts": []}], self.schemas["approach"])
        with self.assertRaises(ValidationError):
            validate([{**item, "unmappedConcepts": ["   "]}], self.schemas["approach"])
        with self.assertRaises(ValidationError):
            validate(
                [
                    {
                        key: value
                        for key, value in item.items()
                        if key != "unmappedConcepts"
                    }
                ],
                self.schemas["approach"],
            )
        with self.assertRaises(ValidationError):
            validate(
                [{**item, "requiredConcepts": ["single-loop", "single-loop"]}],
                self.schemas["approach"],
            )

    def test_schema_catalog_drift_is_rejected(self):
        self.schemas["fidelity"]["properties"]["requiredConcepts"]["items"][
            "enum"
        ].append("invented-id")
        with self.assertRaisesRegex(ValueError, "differs"):
            validate_schema_catalog(self.schemas, self.catalog)

    def test_dangling_and_cyclic_prerequisites_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            (directory / "concepts.csv").write_text(
                "id,nameVi,level,category\na,A,L1,Test\nb,B,L2,Test\n", encoding="utf-8"
            )
            path = directory / "concept_prerequisites.csv"
            for edges in ("a,missing\n", "a,b\nb,a\n"):
                path.write_text("conceptId,prerequisiteId\n" + edges, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_catalog(directory)


class ConceptFlowTests(unittest.TestCase):
    setUp = harness.PilotTests.setUp
    execute = harness.PilotTests.execute

    def test_identical_catalog_in_p2_p5_and_manifest(self):
        self.execute()
        serialized = json.dumps(self.pilot.catalog.prompt_rows(), ensure_ascii=False)
        p2_prompts = [
            call.args[0]
            for call in self.llm.chat.call_args_list
            if "JSON ARRAY" in call.args[0]
        ]
        self.assertEqual(len(p2_prompts), 2)
        for prompt in p2_prompts + [
            call.args[0] for call in self.llm.chat_json.call_args_list
        ]:
            self.assertIn(serialized, prompt)
            self.assertIn("unmappedConcepts", prompt)
            self.assertNotIn("$CONCEPTS", prompt)
        manifest = json.loads(
            (self.pilot.run_dir / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["schema_version"], SCHEMA_VERSION)
        self.assertEqual(
            manifest["concept_catalog"]["file_sha256"], self.pilot.catalog.file_hashes
        )
        self.assertEqual(
            self.pilot.load("P5")[0]["normalized_concepts"], ["single-loop"]
        )

    def test_bad_p2_id_marks_json_invalid(self):
        bad = copy.deepcopy(APPROACHES)
        bad[0]["requiredConcepts"] = ["invented-popcount-id"]
        self.llm.chat.side_effect = lambda *args: json.dumps(bad)
        self.execute(["P1", "P2"])
        self.assertTrue(all(not row["json_valid"] for row in self.pilot.load("P2")))

    def test_bad_p5_id_marks_inference_invalid(self):
        self.llm.chat_json.return_value = {
            "requiredConcepts": ["BFS"],
            "unmappedConcepts": [],
            "timeTypical": "O(n)",
            "timeWorst": "O(n)",
        }
        self.execute(["P1", "P2", "P3", "P5"])
        self.assertTrue(
            all(not row["inference_valid"] for row in self.pilot.load("P5"))
        )

    def test_legacy_run_rejected_before_any_artifact_changes(self):
        path = self.pilot.run_dir / "manifest.json"
        text = '{"schema_version":"pilot-v1","model":"old"}'
        path.write_text(text, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "NEW run-dir"):
            self.pilot.run(["P6"])
        self.assertEqual(path.read_text(encoding="utf-8"), text)
        self.llm.chat.assert_not_called()

    def test_changed_export_rejected_without_overwriting_manifest(self):
        self.execute(["P1"])
        path = self.pilot.run_dir / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["concept_catalog"]["file_sha256"]["concepts.csv"] = "different-export"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "different concept export"):
            self.pilot.run(["P2"])
        self.assertEqual(path.read_bytes(), before)
        self.llm.chat.assert_not_called()

    def test_p1_complete_filter_includes_anchor_then_seeded_fill(self):
        rows = [
            problem("1225/C"),
            problem("complete/1"),
            problem("complete/2"),
            problem("641/A"),
        ]
        for row in rows[:3]:
            row["official_tests_complete"] = True
        self.pilot.options = replace(
            self.pilot.options,
            require_complete_tests=True,
            include_problem_ids=("1225/C",),
        )
        with patch(
            "codegen.pilot.accepted_counts", return_value={row["id"]: 2 for row in rows}
        ):
            for _ in range(2):
                with patch(
                    "codegen.pilot.iter_problems",
                    return_value=iter(copy.deepcopy(rows)),
                ):
                    self.pilot.run(["P1"])
                selected = self.pilot.load("P1")
                self.assertEqual(selected[0]["id"], "1225/C")
                self.assertEqual(len(selected), 2)
                self.assertTrue(all(row["official_tests_complete"] for row in selected))
                self.assertNotIn("641/A", [row["id"] for row in selected])
                if _ == 0:
                    first = selected
                else:
                    self.assertEqual(first, selected)

    def test_incomplete_anchor_is_not_silently_selected(self):
        self.pilot.options = replace(
            self.pilot.options,
            require_complete_tests=True,
            include_problem_ids=("641/A",),
        )
        with (
            patch("codegen.pilot.accepted_counts", return_value={"641/A": 2}),
            patch("codegen.pilot.iter_problems", return_value=iter([problem("641/A")])),
        ):
            with self.assertRaisesRegex(ValueError, "ineligible"):
                self.pilot.run(["P1"])


class ConceptMetricsTests(unittest.TestCase):
    def test_level_unmapped_and_ac_against_expectation(self):
        slow = {
            **approach("BFS", ["graph-bfs"], "O(n)", False),
            "prerequisiteLevel": "L3",
            "unmappedConcepts": ["Cycle detection"],
        }
        unknown = {**approach("External", [], "O(n)"), "unmappedConcepts": ["Popcount"]}
        rows = [
            {
                "problem_id": "p",
                "approach_id": "A1",
                "json_valid": True,
                "approach": slow,
            },
            {
                "problem_id": "p",
                "approach_id": "A2",
                "json_valid": True,
                "approach": unknown,
            },
            {
                "problem_id": "p",
                "approach_id": "A3",
                "json_valid": False,
                "approach": None,
            },
        ]
        judgments = [{"problem_id": "p", "approach_id": "A1", "verdict": "AC"}]
        observations = [
            {
                "problem_id": "p",
                "approach_id": "A1",
                "inference_valid": True,
                "concept_jaccard": 0,
                "concept_match": False,
                "complexity_match": True,
                "inferred": {
                    "requiredConcepts": ["single-loop"],
                    "unmappedConcepts": ["Bit count"],
                },
            }
        ]
        metrics = compute_metrics([{"id": "p"}], rows, [], judgments, observations)
        self.assertEqual(metrics["level_consistent"]["denominator"], 1)
        self.assertEqual(metrics["level_consistent"]["numerator"], 0)
        self.assertEqual(metrics["level_consistency"][0]["required_level"], "L4")
        self.assertIsNone(metrics["level_consistency"][1]["level_consistent"])
        self.assertEqual(metrics["unmapped_rate"]["numerator"], 2)
        self.assertEqual(metrics["unmapped_rate"]["denominator"], 2)
        self.assertEqual(
            [row["name"] for row in metrics["unmapped_concepts"]],
            ["Cycle detection", "Popcount"],
        )
        self.assertEqual(metrics["inferred_unmapped_concepts"][0]["name"], "Bit count")
        self.assertFalse(metrics["ac_against_expectation"][0]["concept_match"])
        report = render_report(metrics, rows, judgments, observations)
        self.assertIn("Popcount", report)
        self.assertIn("p / A1", report)

    def test_level_equal_or_higher_is_consistent(self):
        for level in ("L4", "L5"):
            row = {
                "problem_id": "p",
                "approach_id": "A1",
                "json_valid": True,
                "approach": {
                    **approach("BFS", ["graph-bfs"], "O(n)"),
                    "prerequisiteLevel": level,
                },
            }
            metrics = compute_metrics([], [row], [], [], [])
            self.assertEqual(metrics["level_consistent"]["value"], 1)

    def test_id_jaccard_excludes_names_and_prerequisite_closure(self):
        self.assertEqual(jaccard(["graph-bfs"], ["queue"]), 0)
        self.assertEqual(jaccard(["array-1d", "single-loop"], ["single-loop"]), 0.5)
        self.assertEqual(jaccard(["dp-basic"], ["dynamic programming"]), 0)
        self.assertEqual(jaccard([], []), 0)

    def test_ac_review_missing_fidelity_is_unknown_not_false(self):
        row = {
            "problem_id": "p",
            "approach_id": "A1",
            "json_valid": True,
            "approach": approach("Slow", ["single-loop"], "O(n)", False),
        }
        metrics = compute_metrics(
            [],
            [row],
            [],
            [{"problem_id": "p", "approach_id": "A1", "verdict": "AC"}],
            [],
        )
        self.assertIsNone(metrics["ac_against_expectation"][0]["concept_match"])
        metrics = compute_metrics(
            [],
            [row],
            [],
            [
                {
                    "problem_id": "p",
                    "approach_id": "A1",
                    "verdict": "AC",
                    "is_mock": True,
                }
            ],
            [],
        )
        self.assertEqual(metrics["ac_against_expectation"], [])


if __name__ == "__main__":
    unittest.main()
