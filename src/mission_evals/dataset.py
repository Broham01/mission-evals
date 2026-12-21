"""Loader and validator for JSONL golden evaluation datasets."""

import json
from pathlib import Path

from mission_evals.schemas import EvalCase


def load_dataset(path: Path) -> list[EvalCase]:
    """Load and strictly validate every line of a JSONL golden eval dataset."""
    cases: list[EvalCase] = []
    seen_ids: set[str] = set()

    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        data = json.loads(line)
        case = EvalCase.model_validate(data)
        if case.case_id in seen_ids:
            raise ValueError(f"Duplicate case_id {case.case_id!r} on line {line_no}")
        seen_ids.add(case.case_id)
        cases.append(case)

    if not cases:
        raise ValueError(f"Dataset {path} contains no evaluation cases.")
    return cases
