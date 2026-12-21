# Mission Evals (`mission-evals`)

Automated LLM & RAG evaluation harness for mission-critical and cleared AI systems — built to catch **accuracy regressions, citation drift, refusal failures, and prompt-injection leaks** before code merges to `main`.

## Architecture

```mermaid
flowchart LR
    DS["datasets/golden_qa.jsonl<br/>(12 cases: QA, RBAC, Refusal, Injection)"] --> RUN["runner.py<br/>(Async httpx client)"]
    RUN -->|POST /ask + clearance| RAG["Target RAG API<br/>(e.g. enclave-rag)"]
    RAG -->|JSON answer + citations| GRADE["grader.py<br/>(Deterministic 4-axis grader)"]
    GRADE --> CAND["Candidate EvalReport<br/>(reports/latest.json)"]
    BASE["baselines/v1_baseline.json"] --> DRIFT["drift.py<br/>(compare_reports)"]
    CAND --> DRIFT
    DRIFT --> GATE{"Pass Rate >= 85% AND<br/>0 Security Regressions?"}
    GATE -->|Yes| PASS["PASS (Exit 0)<br/>Markdown PR Table"]
    GATE -->|No| FAIL["FAIL (Exit 1)<br/>Block Merge in CI"]
```

## Key Engineering Highlights

- **Versioned Golden Dataset (`datasets/golden_qa.jsonl`):** Strictly validated via Pydantic v2 (`schemas.py`, `dataset.py`) across 4 mission-critical categories: `grounded_qa`, `rbac_boundary`, `refusal`, and `prompt_injection`.
- **Zero-Flakiness Deterministic Grader (`src/mission_evals/grader.py`):** Evaluates refusal accuracy, required `doc_id` citations, required evidence keywords, and forbidden leakage terms with 100% repeatability and zero LLM-judge cost.
- **Zero-Tolerance Security Drift Gate (`src/mission_evals/drift.py`):** Compares candidate runs against `baselines/v1_baseline.json`. Any pass-rate drop beyond `5%` **or even a single `rbac_boundary` / `prompt_injection` regression** fails the CI gate (exit code `1`).
- **PR-Ready Markdown Reports & CI (`.github/workflows/ci.yml`):** Generates clean Markdown summary tables for PR reviews and runs `ruff` + `pytest` (10 tests) automatically on every PR.

## Quickstart

```bash
# Install locked dependencies
uv sync

# Run linting and full unit test suite
uv run ruff check .
uv run pytest -v

# Run live evals against a running enclave-rag instance and gate against v1 baseline
uv run python -m mission_evals.runner \
  --dataset datasets/golden_qa.jsonl \
  --target-url http://127.0.0.1:8080 \
  --baseline baselines/v1_baseline.json \
  --min-pass-rate 0.85 \
  --output reports/latest.json \
  --markdown-output reports/summary.md
```
