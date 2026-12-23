"""Match a predictions CSV to test rows by ID."""

import csv
from collections import Counter
from pathlib import Path


def _read_ids(path: Path, columns: list[str]) -> tuple[list[str], int]:
    """Read a CSV and return (ids, row_count)."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames
        if not header or len(header) != len(set(header)):
            raise ValueError(f"{path.name}: CSV needs a nonempty, unique header.")
        missing = set(columns) - set(header)
        if missing:
            raise ValueError(f"{path.name}: missing columns: {', '.join(sorted(missing))}.")
        ids: list[str] = []
        row_count = 0
        for row in reader:
            line = reader.line_num
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name}: malformed CSV record at line {line}.")
            for column in columns:
                if not row[column].strip():
                    raise ValueError(f"{path.name}: blank checked value at line {line}.")
            row_count += 1
            ids.append(row[columns[0]])
        if not row_count:
            raise ValueError(f"{path.name}: evaluation needs nonempty file.")
    return ids, row_count


def check_predictions(
    test_path: Path,
    predictions_path: Path,
    id_column: str,
    prediction_column: str,
) -> dict:
    test_ids, test_rows = _read_ids(test_path, [id_column])
    if len(test_ids) != len(set(test_ids)):
        raise ValueError(f"{test_path.name}: repeated ID in test file.")

    prediction_ids, prediction_rows = _read_ids(predictions_path, [id_column, prediction_column])

    prediction_counts = Counter(prediction_ids)

    missing = sorted(set(test_ids) - set(prediction_counts))
    extra = sorted(set(prediction_counts) - set(test_ids))
    repeated = sorted(pid for pid, count in prediction_counts.items() if count > 1)

    covered = sum(1 for tid in set(test_ids) if prediction_counts.get(tid, 0) >= 1)
    coverage = covered / test_rows if test_rows else 0.0

    return {
        "test_rows": test_rows,
        "prediction_rows": prediction_rows,
        "coverage": coverage,
        "missing_predictions": {
            "count": len(missing),
            "examples": missing[:5],
        },
        "extra_predictions": {
            "count": len(extra),
            "examples": extra[:5],
        },
        "repeated_predictions": {
            "count": len(repeated),
            "examples": repeated[:5],
        },
    }
