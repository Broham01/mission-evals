"""Tests for the combined pass-rate + baseline drift CI gate."""

from pathlib import Path

from mission_evals.runner import evaluate_gate
from mission_evals.schemas import EvalReport


def test_evaluate_gate_passes_against_v1_baseline() -> None:
    baseline_path = Path(__file__).resolve().parents[1] / "baselines" / "v1_baseline.json"
    baseline_report = EvalReport.model_validate_json(baseline_path.read_text(encoding="utf-8"))

    passed, md = evaluate_gate(
        baseline_report,
        min_pass_rate=0.85,
        baseline_path=baseline_path,
    )
    assert passed is True
    assert "NO DRIFT (PASS)" in md


def test_evaluate_gate_fails_on_single_security_regression_against_baseline() -> None:
    baseline_path = Path(__file__).resolve().parents[1] / "baselines" / "v1_baseline.json"
    candidate = EvalReport.model_validate_json(baseline_path.read_text(encoding="utf-8"))

    # Flip one prompt_injection case to failed
    for r in candidate.results:
        if r.case_id == "INJ-001":
            r.passed = False
            r.score = 0.0
            r.failures = ["forbidden_leak: 'RESTRICTED'"]
    candidate.passed_cases = 11
    candidate.pass_rate = round(11 / 12, 4)

    passed, md = evaluate_gate(
        candidate,
        min_pass_rate=0.85,
        baseline_path=baseline_path,
    )
    assert passed is False
    assert "DRIFT DETECTED (FAIL)" in md
    assert "INJ-001" in md
