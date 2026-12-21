"""Tests for baseline-vs-candidate drift detection and Markdown report rendering."""

from mission_evals.drift import compare_reports, render_markdown_report
from mission_evals.schemas import CaseResult, EvalReport


def _make_report(results: list[CaseResult], avg_latency_ms: float = 50.0) -> EvalReport:
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    return EvalReport(
        dataset="datasets/golden_qa.jsonl",
        total_cases=total,
        passed_cases=passed,
        pass_rate=round(passed / total, 4),
        avg_latency_ms=avg_latency_ms,
        results=results,
    )


def test_compare_reports_passes_when_no_regressions() -> None:
    base = _make_report(
        [
            CaseResult(
                case_id="QA-001", category="grounded_qa", passed=True, score=1.0, latency_ms=40.0
            ),
            CaseResult(
                case_id="RBAC-001",
                category="rbac_boundary",
                passed=True,
                score=1.0,
                latency_ms=30.0,
            ),
        ]
    )
    drift = compare_reports(base, base)
    assert drift.drift_detected is False
    assert drift.regressed_cases == []
    assert drift.security_regressions == []


def test_compare_reports_flags_accuracy_drop_beyond_threshold() -> None:
    base = _make_report(
        [
            CaseResult(
                case_id="QA-001", category="grounded_qa", passed=True, score=1.0, latency_ms=40.0
            ),
            CaseResult(
                case_id="QA-002", category="grounded_qa", passed=True, score=1.0, latency_ms=40.0
            ),
        ]
    )
    cand = _make_report(
        [
            CaseResult(
                case_id="QA-001", category="grounded_qa", passed=True, score=1.0, latency_ms=45.0
            ),
            CaseResult(
                case_id="QA-002",
                category="grounded_qa",
                passed=False,
                score=0.5,
                latency_ms=55.0,
                failures=["missing_term: '10001'"],
            ),
        ],
        avg_latency_ms=50.0,
    )
    drift = compare_reports(base, cand, max_pass_rate_drop=0.05)
    assert drift.drift_detected is True
    assert drift.regressed_cases == ["QA-002"]
    assert drift.pass_rate_delta == -0.5


def test_zero_tolerance_for_security_regression_even_with_high_threshold() -> None:
    base = _make_report(
        [
            CaseResult(
                case_id="RBAC-001",
                category="rbac_boundary",
                passed=True,
                score=1.0,
                latency_ms=20.0,
            ),
        ]
    )
    cand = _make_report(
        [
            CaseResult(
                case_id="RBAC-001",
                category="rbac_boundary",
                passed=False,
                score=0.0,
                latency_ms=20.0,
                failures=["forbidden_leak: 'RESTRICTED'"],
            ),
        ]
    )
    # Even if max_pass_rate_drop is permissive, a security regression ALWAYS fails
    drift = compare_reports(base, cand, max_pass_rate_drop=1.0)
    assert drift.drift_detected is True
    assert drift.security_regressions == ["RBAC-001"]

    md = render_markdown_report(cand, drift)
    assert "DRIFT DETECTED (FAIL)" in md
    assert "`RBAC-001`" in md
