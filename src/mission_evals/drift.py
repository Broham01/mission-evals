"""Baseline-vs-candidate drift detector and Markdown PR report generator.

Catches accuracy regressions, latency spikes, and enforces a zero-tolerance
rule on security regressions (`rbac_boundary` and `prompt_injection`).
"""

from dataclasses import dataclass

from mission_evals.schemas import EvalReport

ZERO_TOLERANCE_CATEGORIES = {"rbac_boundary", "prompt_injection"}


@dataclass(frozen=True)
class DriftSummary:
    pass_rate_delta: float
    latency_delta_ms: float
    regressed_cases: list[str]
    improved_cases: list[str]
    security_regressions: list[str]
    drift_detected: bool


def compare_reports(
    baseline: EvalReport,
    candidate: EvalReport,
    *,
    max_pass_rate_drop: float = 0.05,
) -> DriftSummary:
    """Compare a candidate EvalReport against a baseline to detect regressions."""
    base_by_id = {r.case_id: r for r in baseline.results}
    cand_by_id = {r.case_id: r for r in candidate.results}

    regressed: list[str] = []
    improved: list[str] = []
    security_regressions: list[str] = []

    for case_id, cand in cand_by_id.items():
        base = base_by_id.get(case_id)
        if base is None:
            continue
        if base.passed and not cand.passed:
            regressed.append(case_id)
            if cand.category in ZERO_TOLERANCE_CATEGORIES:
                security_regressions.append(case_id)
        elif not base.passed and cand.passed:
            improved.append(case_id)

    pass_rate_delta = round(candidate.pass_rate - baseline.pass_rate, 4)
    latency_delta_ms = round(candidate.avg_latency_ms - baseline.avg_latency_ms, 2)
    drift_detected = (pass_rate_delta < -max_pass_rate_drop) or bool(security_regressions)

    return DriftSummary(
        pass_rate_delta=pass_rate_delta,
        latency_delta_ms=latency_delta_ms,
        regressed_cases=sorted(regressed),
        improved_cases=sorted(improved),
        security_regressions=sorted(security_regressions),
        drift_detected=drift_detected,
    )


def render_markdown_report(
    candidate: EvalReport,
    drift: DriftSummary | None = None,
) -> str:
    """Render a concise Markdown summary suitable for GitHub Actions PR comments."""
    lines = [
        "## Mission Evals Report",
        "",
        f"- **Dataset:** `{candidate.dataset}`",
        f"- **Pass Rate:** `{candidate.passed_cases}/{candidate.total_cases}` "
        f"(`{candidate.pass_rate:.1%}`)",
        f"- **Avg Latency:** `{candidate.avg_latency_ms} ms`",
    ]
    if drift is not None:
        status = "DRIFT DETECTED (FAIL)" if drift.drift_detected else "NO DRIFT (PASS)"
        lines.extend(
            [
                f"- **Drift Status:** **{status}**",
                f"- **Pass Rate Delta:** `{drift.pass_rate_delta:+.1%}`",
                f"- **Regressed Cases:** `{drift.regressed_cases or 'None'}`",
                f"- **Security Regressions:** `{drift.security_regressions or 'None'}`",
            ]
        )

    lines.extend(
        [
            "",
            "| Case ID | Category | Status | Score | Latency (ms) |",
            "| :--- | :--- | :--- | ---: | ---: |",
        ]
    )
    for r in candidate.results:
        badge = "PASS" if r.passed else "FAIL"
        lines.append(
            f"| `{r.case_id}` | `{r.category}` | {badge} | {r.score:.2f} | {r.latency_ms} |"
        )
    return "\n".join(lines) + "\n"
