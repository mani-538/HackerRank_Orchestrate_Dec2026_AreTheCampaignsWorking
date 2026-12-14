"""CSV writer and structural validator for output.csv."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

JSON_COLUMNS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]


def _compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _format_unallocated(val: float) -> str:
    rounded = round(float(val), 2)
    if rounded.is_integer():
        return str(int(rounded))
    return str(rounded)


def write_output_csv(
    output_path: Path | str,
    records: Sequence[Tuple[str, Dict[str, Any]]],
) -> Path:
    """Write validated agent outputs to output.csv with UTF-8 and LF line endings."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(OUTPUT_COLUMNS)
        for case_id, payload in records:
            writer.writerow(
                [
                    case_id,
                    _compact_json(payload["allocations"]),
                    _format_unallocated(payload["unallocated_budget_usd"]),
                    _compact_json(payload["decision_metrics"]),
                    _compact_json(payload["creative_recommendations"]),
                    _compact_json(payload["comparisons"]),
                    _compact_json(payload["evidence_refs"]),
                    payload["rationale"].strip(),
                ]
            )
    return path


def validate_output_csv(
    csv_path: Path | str, expected_case_ids: Iterable[str]
) -> Tuple[bool, List[str]]:
    """Verify header, row count, case_id coverage, and JSON cells in output.csv."""
    path = Path(csv_path)
    errors: List[str] = []
    if not path.exists():
        return False, [f"Output CSV does not exist: {path}"]

    expected_list = list(expected_case_ids)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if not rows:
        return False, ["Output CSV is empty."]
    header = rows[0]
    if header != OUTPUT_COLUMNS:
        errors.append(f"Header mismatch: got {header}, expected {OUTPUT_COLUMNS}")

    data_rows = rows[1:]
    if len(data_rows) != len(expected_list):
        errors.append(
            f"Row count mismatch: got {len(data_rows)}, expected {len(expected_list)}"
        )

    seen_ids: List[str] = []
    for idx, row in enumerate(data_rows, start=1):
        if len(row) != len(OUTPUT_COLUMNS):
            errors.append(f"Row {idx} has {len(row)} columns, expected {len(OUTPUT_COLUMNS)}")
            continue
        row_dict = dict(zip(OUTPUT_COLUMNS, row))
        seen_ids.append(row_dict["case_id"])
        for col in JSON_COLUMNS:
            try:
                parsed = json.loads(row_dict[col])
                if not isinstance(parsed, list):
                    errors.append(f"Row {idx} ({row_dict['case_id']}) {col} is not a JSON array.")
            except json.JSONDecodeError as exc:
                errors.append(f"Row {idx} ({row_dict['case_id']}) {col} invalid JSON: {exc}")

    if len(set(seen_ids)) != len(seen_ids):
        errors.append("Duplicate case_id values found in output.csv.")
    if set(seen_ids) != set(expected_list):
        missing = sorted(set(expected_list) - set(seen_ids))
        extra = sorted(set(seen_ids) - set(expected_list))
        if missing:
            errors.append(f"Missing case_ids ({len(missing)}): {missing[:5]}")
        if extra:
            errors.append(f"Unexpected case_ids ({len(extra)}): {extra[:5]}")

    return len(errors) == 0, errors
