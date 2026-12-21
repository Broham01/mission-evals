# Mission Evals (`mission-evals`)

Automated LLM & RAG evaluation harness for mission-critical AI systems — built to catch **accuracy regressions, citation drift, refusal failures, and prompt-injection leaks** before code merges to `main`.

## Why Evals Matter
In production AI, unit tests check *code*, while **evals check *model behavior***. Every prompt change, model upgrade, or chunking tweak is graded against a versioned golden dataset (`datasets/golden_qa.jsonl`) and gated in GitHub Actions CI.
