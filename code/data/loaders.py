"""Loaders for marketing request CSVs and markdown campaign briefs."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Dict, List, Optional

from .models import CampaignBrief, MarketingRequest

_CAMPAIGN_ID_RE = re.compile(r"\*\*Campaign ID\*\*\s*`([^`]+)`")
_BULLET_FIELD_RE = re.compile(r"^\s*-\s*\*\*([^*]+)\*\*\s*(.+?)\s*$")


def _opt_float(value: str) -> Optional[float]:
    stripped = (value or "").strip()
    if not stripped:
        return None
    return float(stripped)


def load_marketing_requests(csv_path: Path | str) -> List[MarketingRequest]:
    """Load marketing requests from a CSV file into typed MarketingRequest objects."""
    path = Path(csv_path)
    requests: List[MarketingRequest] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            requests.append(
                MarketingRequest(
                    case_id=row["case_id"].strip(),
                    campaign_id=row["campaign_id"].strip(),
                    question=row["question"].strip(),
                    as_of=row["as_of"].strip(),
                    decision_deadline=row["decision_deadline"].strip(),
                    budget_usd=float(row["budget_usd"]),
                    objective=row["objective"].strip(),
                    success_event=row["success_event"].strip(),
                    outcome_value_usd=_opt_float(row.get("outcome_value_usd", "")),
                    incentive_cost_usd=_opt_float(row.get("incentive_cost_usd", "")),
                    secondary_metric=row["secondary_metric"].strip(),
                    secondary_operator=row["secondary_operator"].strip(),
                    secondary_limit_pct=float(row["secondary_limit_pct"]),
                )
            )
    return requests


def load_campaign_brief(md_path: Path | str) -> CampaignBrief:
    """Parse a single markdown campaign brief file."""
    path = Path(md_path)
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()

    title = ""
    campaign_id = ""
    overview_lines: List[str] = []
    fields: Dict[str, str] = {}
    current_section: Optional[str] = None

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# ") and not title:
            title = stripped[2:].strip()
            continue
        if stripped.startswith("## "):
            current_section = stripped[3:].strip().lower()
            continue

        cid_match = _CAMPAIGN_ID_RE.search(stripped)
        if cid_match and not campaign_id:
            campaign_id = cid_match.group(1).strip()
            continue

        bullet_match = _BULLET_FIELD_RE.match(line)
        if bullet_match:
            key = bullet_match.group(1).strip().lower()
            val = bullet_match.group(2).strip()
            fields[key] = val
            continue

        if current_section == "what the campaign is about" and stripped:
            overview_lines.append(stripped)

    if not campaign_id:
        raise ValueError(f"Missing Campaign ID in brief: {path}")

    return CampaignBrief(
        campaign_id=campaign_id,
        title=title,
        file_name=path.name,
        overview=" ".join(overview_lines),
        primary_metric=fields.get("primary metric", ""),
        qualifying_outcome=fields.get("qualifying outcome", ""),
        total_budget_text=fields.get("total budget", ""),
        testing_allowance_text=fields.get("testing allowance", ""),
        decision_deadline_text=fields.get("decision deadline", ""),
        raw_markdown=raw,
    )


def load_campaign_briefs(briefs_dir: Path | str) -> Dict[str, CampaignBrief]:
    """Load all markdown campaign briefs from a directory, keyed by campaign_id."""
    directory = Path(briefs_dir)
    briefs: Dict[str, CampaignBrief] = {}
    for md_path in sorted(directory.glob("*.md")):
        brief = load_campaign_brief(md_path)
        briefs[brief.campaign_id] = brief
    return briefs
