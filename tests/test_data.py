import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from codegen.data import accepted_counts, iter_problems, official_tests


class DataTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_actual_column_mapping_units_and_crlf(self):
        directory = self.root / "codeforces/verifiable"
        directory.mkdir(parents=True)
        row = {
            "id": "fake/A",
            "title": "Synthetic",
            "rating": 800,
            "description": "Statement\r\n",
            "input_format": "1 <= n <= 10\r\n",
            "output_format": "Print answer\r\n",
            "time_limit": 1.5,
            "memory_limit": 256.0,
            "official_tests": [{"input": "1 2\r\n", "output": "3\r\n"}],
            "official_tests_complete": False,
            "testset_size": 2,
            "interaction_format": None,
            "input_mode": "stdio",
        }
        pq.write_table(pa.Table.from_pylist([row]), directory / "train-0.parquet")
        problems = list(iter_problems(self.root))
        self.assertEqual(problems[0]["time_limit_ms"], 1500)
        self.assertEqual(problems[0]["memory_limit_mb"], 256)
        self.assertEqual(problems[0]["constraints"], "1 <= n <= 10\n")
        self.assertTrue(problems[0]["has_constraint_evidence"])
        self.assertEqual(problems[0]["n_tests"], 1)
        self.assertFalse(problems[0]["official_tests_complete"])
        tests = official_tests(self.root, ["fake/A"])["fake/A"]
        self.assertEqual(tests[0].input_text, "1 2\n")
        self.assertEqual(tests[0].expected_output, "3\n")

    def test_join_uses_distinct_accepted_ids_and_language_field(self):
        directory = self.root / "codeforces-submissions/selected_accepted"
        directory.mkdir(parents=True)
        rows = [
            {
                "submission_id": "1",
                "problem_id": "fake/A",
                "programmingLanguage": "Python 3",
                "verdict": "OK",
            },
            {
                "submission_id": "1",
                "problem_id": "fake/A",
                "programmingLanguage": "Python 3",
                "verdict": "OK",
            },
            {
                "submission_id": "2",
                "problem_id": "fake/A",
                "programmingLanguage": "GNU C++20",
                "verdict": "OK",
            },
            {
                "submission_id": "3",
                "problem_id": "fake/A",
                "programmingLanguage": "PyPy 3",
                "verdict": "WRONG_ANSWER",
            },
        ]
        pq.write_table(pa.Table.from_pylist(rows), directory / "train-0.parquet")
        self.assertEqual(accepted_counts(self.root), {"fake/A": 2})
        self.assertEqual(accepted_counts(self.root, python_only=True), {"fake/A": 1})


if __name__ == "__main__":
    unittest.main()
