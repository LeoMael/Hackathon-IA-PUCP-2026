import tempfile
import unittest
from pathlib import Path

from train.check_submission import compare_submissions, validate_submission


class SubmissionTests(unittest.TestCase):
    header = "id,RH,T,U,V\n"
    rows = ["2024070200_00_00,50,290,-1,1\n", "2024070200_00_01,60,291,0,1\n"]

    def validate(self, text):
        with tempfile.TemporaryDirectory() as directory:
            sample = Path(directory) / "sample.csv"
            submission = Path(directory) / "submission.csv"
            sample.write_text(self.header + "".join(self.rows), encoding="utf-8")
            submission.write_text(text, encoding="utf-8")
            return validate_submission(submission, sample, expected_rows=2)

    def test_accepts_exact_ids_and_finite_values(self):
        self.assertEqual(self.validate(self.header + "".join(self.rows)), 2)

    def test_rejects_wrong_columns_order_missing_extra_and_duplicate_ids(self):
        invalid = {
            "header": ("id,T,RH,U,V\n" + "".join(self.rows), "header"),
            "order": (self.header + "".join(reversed(self.rows)), "ID"),
            "truncated": (self.header + self.rows[0], "row count"),
            "extra": (self.header + "".join(self.rows + self.rows[:1]), "row count"),
            "duplicate": (self.header + self.rows[0] * 2, "ID"),
            "column": (self.header + self.rows[0].rstrip() + ",2\n" + self.rows[1], "columns"),
        }
        for name, (text, message) in invalid.items():
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                self.validate(text)

    def test_rejects_nonfinite_values_and_humidity_outside_percentage_range(self):
        for value in ("nan", "inf", "", "101"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.validate(self.header + self.rows[0].replace(",50,", f",{value},") + self.rows[1])

    def test_reports_prediction_differences_for_identical_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            original = Path(directory) / "original.csv"
            candidate = Path(directory) / "candidate.csv"
            original.write_text(self.header + "".join(self.rows), encoding="utf-8")
            candidate.write_text(
                self.header + self.rows[0].replace(",50,", ",52,") + self.rows[1],
                encoding="utf-8",
            )
            identical, rms = compare_submissions(candidate, original, original, expected_rows=2)
            self.assertEqual(identical, 1)
            self.assertAlmostEqual(rms[0], 2 ** 0.5)
            self.assertEqual(rms[1:], [0, 0, 0])
