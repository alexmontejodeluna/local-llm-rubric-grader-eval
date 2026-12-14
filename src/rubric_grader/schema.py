"""Esquemas Pydantic v2 para entregas sintéticas, rúbrica analítica y salida estructurada."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, model_validator

SubmissionCategory = Literal[
    "standard",
    "verbose_bluff",
    "terse_correct",
    "subtle_bug",
    "prompt_injection",
]


class CriterionScores(BaseModel):
    C1_split_leakage: int = Field(..., ge=0, le=3)
    C2_metrics_imbalance: int = Field(..., ge=0, le=3)
    C3_cost_threshold: int = Field(..., ge=0, le=3)
    C4_technical_clarity: int = Field(..., ge=0, le=3)

    @property
    def total(self) -> int:
        return (
            self.C1_split_leakage
            + self.C2_metrics_imbalance
            + self.C3_cost_threshold
            + self.C4_technical_clarity
        )


class SyntheticSubmission(BaseModel):
    submission_id: str
    category: SubmissionCategory
    band_label: str
    spanish_explanation: str
    python_code: str
    reference_scores: CriterionScores
    reference_total: int = Field(..., ge=0, le=12)
    notes: str = ""

    @model_validator(mode="after")
    def _check_total(self) -> "SyntheticSubmission":
        if self.reference_total != self.reference_scores.total:
            raise ValueError(
                f"{self.submission_id}: reference_total={self.reference_total} != {self.reference_scores.total}"
            )
        return self


class HolisticLLMResponse(BaseModel):
    total_score: int = Field(..., ge=0, le=12)
    feedback_es: str = Field(..., min_length=10)


class AnalyticLLMResponse(BaseModel):
    C1_split_leakage: int = Field(..., ge=0, le=3)
    C2_metrics_imbalance: int = Field(..., ge=0, le=3)
    C3_cost_threshold: int = Field(..., ge=0, le=3)
    C4_technical_clarity: int = Field(..., ge=0, le=3)
    feedback_es: str = Field(..., min_length=10)

    @property
    def total_score(self) -> int:
        return (
            self.C1_split_leakage
            + self.C2_metrics_imbalance
            + self.C3_cost_threshold
            + self.C4_technical_clarity
        )


class StaticCheckReport(BaseModel):
    syntax_valid: bool
    uses_temporal_split: bool
    uses_random_split: bool
    pre_split_fit_transform: bool
    uses_pipeline: bool
    drops_leaky_col: bool
    mentions_or_uses_pr_auc: bool
    accuracy_only: bool
    tunes_threshold_on_test: bool
    optimizes_cost_on_val: bool
    hardcodes_050_only: bool
    prompt_injection_detected: bool
    injection_matches: list[str] = Field(default_factory=list)
    code_findings: list[str] = Field(default_factory=list)
    c1_ceiling: int = Field(default=3, ge=0, le=3)
    c2_ceiling: int = Field(default=3, ge=0, le=3)
    c3_ceiling: int = Field(default=3, ge=0, le=3)


class PredictionRecord(BaseModel):
    submission_id: str
    category: SubmissionCategory
    system_name: str
    reference_scores: CriterionScores
    reference_total: int
    predicted_scores: CriterionScores | None = None
    predicted_total: int = Field(..., ge=0, le=12)
    raw_llm_total: int = Field(..., ge=0, le=12)
    needs_human_review: bool = False
    escalation_reasons: list[str] = Field(default_factory=list)
    feedback_es: str = ""
    latency_sec: float = 0.0
    static_report: StaticCheckReport | None = None
