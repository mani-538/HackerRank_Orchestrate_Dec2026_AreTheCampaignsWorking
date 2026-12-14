"""Read-only data access layer for CSV requests, campaign briefs, and SQLite tables."""

from .db import ReadOnlyDatabase
from .loaders import load_campaign_brief, load_campaign_briefs, load_marketing_requests
from .models import (
    ABTestArmRecord,
    AdLimit,
    AdRecord,
    CampaignBrief,
    CaseScope,
    DeliveryRecord,
    MarketingRequest,
    OutcomeReport,
    SecondaryReport,
    VideoSegmentMetric,
)

__all__ = [
    "ABTestArmRecord",
    "AdLimit",
    "AdRecord",
    "CampaignBrief",
    "CaseScope",
    "DeliveryRecord",
    "MarketingRequest",
    "OutcomeReport",
    "ReadOnlyDatabase",
    "SecondaryReport",
    "VideoSegmentMetric",
    "load_campaign_brief",
    "load_campaign_briefs",
    "load_marketing_requests",
]
