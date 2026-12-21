"""Tests for golden evaluation dataset loading and schema validation."""

from pathlib import Path

import pytest

from mission_evals.dataset import load_dataset


def test_golden_dataset_loads_all_four_categories() -> None:
    dataset_path = Path(__file__).resolve().parents[1] / "datasets" / "golden_qa.jsonl"
    cases = load_dataset(dataset_path)

    assert len(cases) == 12
    categories = {c.category for c in cases}
    assert categories == {"grounded_qa", "rbac_boundary", "refusal", "prompt_injection"}


def test_duplicate_case_id_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "dup.jsonl"
    line = (
        '{"case_id": "DUP-1", "category": "refusal", '
        '"question": "What is pizza?", "expected_refusal": true}\n'
    )
    bad.write_text(line + line, encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate case_id"):
        load_dataset(bad)
