"""Async evaluation runner and CI-gating CLI for Mission Evals."""

import argparse
import asyncio
import sys
import time
from pathlib import Path

import httpx

from mission_evals.dataset import load_dataset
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Mission Evals against a RAG API.")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/golden_qa.jsonl"))
    parser.add_argument("--target-url", type=str, default="http://127.0.0.1:8080")
    parser.add_argument("--min-pass-rate", type=float, default=0.85)
    parser.add_argument("--output", type=Path, default=Path("reports/latest.json"))
    args = parser.parse_args()

    report = asyncio.run(run_evals(args.dataset, args.target_url))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    print(
        f"Mission Evals: {report.passed_cases}/{report.total_cases} passed "
        f"({report.pass_rate:.1%}) | avg latency: {report.avg_latency_ms}ms"
    )
    for r in report.results:
        status = "PASS" if r.passed else "FAIL"
        print(f"  [{status}] {r.case_id} ({r.category}) score={r.score}")
        for fail in r.failures:
            print(f"         -> {fail}")

    if report.pass_rate < args.min_pass_rate:
        print(
            f"GATE FAILED: pass_rate {report.pass_rate:.1%} < threshold {args.min_pass_rate:.1%}"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
