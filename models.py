from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HiringRequest(BaseModel):
    role: str = Field(min_length=1)
    location: str = Field(min_length=1)
    seniority: str | None = None
    work_mode: str | None = None
    currency: str | None = None
    details: str | None = None


class ClarificationResult(BaseModel):
    needs_clarification: bool
    questions: list[str] = Field(default_factory=list, max_length=3)


class ResolvedRequest(BaseModel):
    role: str = Field(min_length=1)
    location: str = Field(min_length=1)
    seniority: str | None = None
    work_mode: str | None = None
    currency: str | None = None
    assumptions: list[str] = Field(default_factory=list)


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(min_length=3, max_length=8)
    location: str
    date_range_days: int = Field(default=30, ge=1, le=180)
    target_postings: int = Field(default=50, ge=10, le=50)
    rationale: str


class JobPosting(BaseModel):
    id: str
    title: str
    company: str = "Unknown"
    location: str = "Unspecified"
    description: str = ""
    url: str = ""
    posted_at: str | None = None
    remote: bool = False
    tags: list[str] = Field(default_factory=list)
    salary_text: str | None = None


class PostingAnalysis(BaseModel):
    skills: list[str] = Field(default_factory=list)
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    salary_period: Literal["hour", "month", "year"] | None = None
    salary_evidence: str | None = None


class PostingBatchAnalysis(BaseModel):
    postings: list[PostingAnalysis]
    market_observations: list[str] = Field(default_factory=list)


class Insight(BaseModel):
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    postings_behind: int = Field(ge=0)
    rationale: str


class Recommendation(BaseModel):
    suggested_title: str
    salary_band: str
    top_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str


class RunNotes(BaseModel):
    questions_asked: list[str] = Field(default_factory=list)
    answers_given: dict[str, str] = Field(default_factory=dict)
    postings_analysed: int = 0
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendation
    hiring_outlook: HiringOutlook
    run_notes: RunNotes