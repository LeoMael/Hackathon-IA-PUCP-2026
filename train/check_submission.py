"""Verify a prediction CSV against the official sample without uploading it."""

import argparse
import csv
from itertools import zip_longest
from math import isfinite, sqrt
from pathlib import Path


HEADER = ["id", "RH", "T", "U", "V"]
EXPECTED_ROWS = 646_800


def validate_submission(submission, sample, *, expected_rows=EXPECTED_ROWS):
    with (
        submission.open(encoding="utf-8-sig", newline="") as submission_file,
        sample.open(encoding="utf-8-sig", newline="") as sample_file,
    ):
        submitted = csv.reader(submission_file, strict=True)
        reference = csv.reader(sample_file, strict=True)
        if next(submitted, None) != HEADER or next(reference, None) != HEADER:
            raise ValueError(f"Expected CSV header: {','.join(HEADER)}.")
        count = 0
        for count, (row, template) in enumerate(zip_longest(submitted, reference), start=1):
            if row is None or template is None:
                raise ValueError(f"Submission and sample row counts differ at data row {count}.")
            if len(row) != len(HEADER) or len(template) != len(HEADER):
                raise ValueError(f"Expected {len(HEADER)} columns at data row {count}.")
            if row[0] != template[0]:
                raise ValueError(f"Unexpected ID at data row {count}: {row[0]!r}; expected {template[0]!r}.")
            try:
                values = [float(value) for value in row[1:]]
            except ValueError as error:
                raise ValueError(f"Non-numeric prediction at data row {count}.") from error
            if not all(map(isfinite, values)):
                raise ValueError(f"Non-finite prediction at data row {count}.")
            if not 0 <= values[0] <= 100:
                raise ValueError(f"RH must be between 0 and 100 at data row {count}.")
            if values[1] <= 0:
                raise ValueError(f"Temperature in Kelvin must be positive at data row {count}.")
        if count != expected_rows:
            raise ValueError(f"Wrong row count: got {count}, expected {expected_rows}.")
    return count


def compare_submissions(candidate, reference, sample, *, expected_rows=EXPECTED_ROWS):
    """Measure differences between two CSVs of predictions, not forecast accuracy."""
    rows = validate_submission(candidate, sample, expected_rows=expected_rows)
    validate_submission(reference, sample, expected_rows=expected_rows)
    squared_differences = [0.0] * 4
    identical = 0
    with (
        candidate.open(encoding="utf-8-sig", newline="") as candidate_file,
        reference.open(encoding="utf-8-sig", newline="") as reference_file,
    ):
        candidates, references = csv.reader(candidate_file), csv.reader(reference_file)
        next(candidates)
        next(references)
        for candidate_row, reference_row in zip(candidates, references, strict=True):
            candidate_values = list(map(float, candidate_row[1:]))
            reference_values = list(map(float, reference_row[1:]))
            identical += candidate_values == reference_values
            for index, (new, old) in enumerate(zip(candidate_values, reference_values)):
                gap = new - old
                squared_differences[index] += gap * gap
    return identical, [sqrt(total / rows) for total in squared_differences]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path)
    parser.add_argument("--sample", type=Path, default=Path("data/sample_submission.csv"))
    parser.add_argument("--reference", type=Path, help="An existing prediction CSV to compare.")
    args = parser.parse_args()
    try:
        if args.submission.samefile(args.sample):
            raise ValueError("Provide a candidate CSV distinct from the official sample.")
        if args.reference is None:
            rows = validate_submission(args.submission, args.sample)
        else:
            identical, rms = compare_submissions(args.submission, args.reference, args.sample)
            rows = EXPECTED_ROWS
            print(f"Identical prediction rows: {identical:,}/{rows:,}")
            print("RMS difference between predictions (not forecast error):")
            for variable, value in zip(HEADER[1:], rms):
                print(f"  {variable}: {value:.5f}")
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(f"CSV validation passed: {rows:,} rows. No file was uploaded.")


if __name__ == "__main__":
    main()
