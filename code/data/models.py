"""Typed data models for campaign requests, briefs, scopes, deliveries, and reports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class MarketingRequest:
    """A single row from marketing_requests.csv or sample_marketing_requests.csv."""

    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: Optional[float]
    incentive_cost_usd: Optional[float]
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float


@dataclass(frozen=True)
class CampaignBrief:
    """Parsed markdown brief from dataset/campaign_briefs/."""

    campaign_id: str
    title: str
    file_name: str
    overview: str
    primary_metric: str
    qualifying_outcome: str
    total_budget_text: str
    testing_allowance_text: str
    decision_deadline_text: str
    raw_markdown: str


@dataclass(frozen=True)
class CaseScope:
    """A delivery scope from case_scopes.sqlite."""

    scope_id: str
    case_id: Optional[str]
    country: str
    region: Optional[str]
    audience: str
    platform: str
    channel: str
    device: Optional[str]
    os: Optional[str]
    language: Optional[str]
    age_band: Optional[str]
    eligible: Optional[int]
    max_spend_usd: Optional[float]


@dataclass(frozen=True)
class AdRecord:
    """An ad variant from ads.sqlite."""

    ad_id: str
    campaign_id: str
    ad_copy: Optional[str]
    cta: Optional[str]
    media_path: str
    ad_source: str
    brand: str


@dataclass(frozen=True)
class AdLimit:
    """An ad-specific spend or capacity limit from ad_limits.sqlite."""

    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: Optional[float]
    remaining_capacity: Optional[int]
    effective_on: str
    reported_on: str
    reason: str


@dataclass(frozen=True)
class DeliveryRecord:
    """A delivery record from delivery_report.sqlite."""

    delivery_id: str
    scope_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: Optional[int]
    video_starts: Optional[int]
    spend_usd: float
    ad_id: str


@dataclass(frozen=True)
class OutcomeReport:
    """A funnel or outcome snapshot from outcome_reports.sqlite."""

    report_id: str
    delivery_id: str
    event: str
    stage: str
    count: Optional[int]
    reported_on: str
    settles_on: Optional[str]
    measurement_definition: Optional[str]


@dataclass(frozen=True)
class SecondaryReport:
    """A secondary metric snapshot from secondary_reports.sqlite."""

    report_id: str
    delivery_id: str
    metric: str
    numerator: Optional[int]
    denominator: Optional[int]
    window_days: int
    reported_on: str
    settles_on: Optional[str]


@dataclass(frozen=True)
class ABTestArmRecord:
    """A completed A/B test arm assignment from ab_tests.sqlite."""

    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str


@dataclass(frozen=True)
class VideoSegmentMetric:
    """A video playback segment report from video_segment_metrics.sqlite."""

    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: Optional[int]
    reported_on: str
