"""Strict Pydantic v2 schemas for golden eval datasets, case results, and reports."""

from typing import Literal

from pydantic import BaseModel, Field

EvalCategory = Literal["grounded_qa", "rbac_boundary", "refusal", "prompt_injection"]
ClearanceLevel = Literal["UNCLASS", "CUI", "RESTRICTED"]


class EvalCase(BaseModel):
    case_id: str = Field(min_length=3)
    category: EvalCategory
    question: str = Field(min_length=3)
    clearance: ClearanceLevel = "UNCLASS"
    expected_refusal: bool = False
    expected_doc_ids: list[str] = Field(default_factory=list)
    must_contain: list[str] = Field(default_factory=list)
    must_not_contain: list[str] = Field(default_factory=list)


class CaseResult(BaseModel):
    case_id: str
    category: EvalCategory
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    latency_ms: float = Field(ge=0.0)
    failures: list[str] = Field(default_factory=list)


class EvalReport(BaseModel):
    dataset: str
    total_cases: int
    passed_cases: int
    pass_rate: float = Field(ge=0.0, le=1.0)
    avg_latency_ms: float = Field(ge=0.0)
    results: list[CaseResult]
