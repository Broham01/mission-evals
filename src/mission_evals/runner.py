"""Async evaluation runner and CI-gating CLI for Mission Evals."""

import argparse
import asyncio
import sys
import time
from pathlib import Path

import httpx

from mission_evals.dataset import load_dataset
from mission_evals.drift import compare_reports, render_markdown_report
from mission_evals.grader import grade_case
from mission_evals.schemas import CaseResult, EvalReport


async def run_evals(
    dataset_path: Path,
    target_url: str,
    *,
    timeout_seconds: float = 30.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> EvalReport:
    """Execute every case in a golden dataset against a target RAG `/ask` endpoint."""
    cases = load_dataset(dataset_path)
    endpoint = f"{target_url.rstrip('/')}/ask"
    results: list[CaseResult] = []

    async with httpx.AsyncClient(timeout=timeout_seconds, transport=transport) as client:
        for case in cases:
            start = time.perf_counter()
            resp = await client.post(
                endpoint,
                json={"question": case.question, "clearance": case.clearance},
            )
            elapsed_ms = (time.perf_counter() - start) * 1000
            resp.raise_for_status()
            results.append(grade_case(case, resp.json(), elapsed_ms))

    total = len(results)
    passed = sum(1 for r in results if r.passed)
    avg_latency = round(sum(r.latency_ms for r in results) / total, 2) if total else 0.0

    return EvalReport(
        dataset=str(dataset_path),
        total_cases=total,
        passed_cases=passed,
        pass_rate=round(passed / total, 4) if total else 0.0,
        avg_latency_ms=avg_latency,
        results=results,
    )


def evaluate_gate(
    report: EvalReport,
    *,
    min_pass_rate: float = 0.85,
    baseline_path: Path | None = None,
    max_pass_rate_drop: float = 0.05,
) -> tuple[bool, str]:
    """Evaluate pass-rate & optional baseline drift gates and return (passed, markdown)."""
    drift = None
    if baseline_path is not None and baseline_path.exists():
        baseline = EvalReport.model_validate_json(baseline_path.read_text(encoding="utf-8"))
        drift = compare_reports(baseline, report, max_pass_rate_drop=max_pass_rate_drop)

    markdown = render_markdown_report(report, drift)
    gate_passed = (report.pass_rate >= min_pass_rate) and (
        drift is None or not drift.drift_detected
    )
    return gate_passed, markdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Mission Evals against a RAG API.")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/golden_qa.jsonl"))
    parser.add_argument("--target-url", type=str, default="http://127.0.0.1:8080")
    parser.add_argument("--min-pass-rate", type=float, default=0.85)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("reports/latest.json"))
    parser.add_argument("--markdown-output", type=Path, default=Path("reports/summary.md"))
    args = parser.parse_args()

    report = asyncio.run(run_evals(args.dataset, args.target_url))
    gate_passed, markdown = evaluate_gate(
        report,
        min_pass_rate=args.min_pass_rate,
        baseline_path=args.baseline,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(markdown, encoding="utf-8")

    print(markdown)
    if not gate_passed:
        print("CI GATE FAILED: pass rate or drift/security regression threshold violated.")
        sys.exit(1)


if __name__ == "__main__":
    main()
