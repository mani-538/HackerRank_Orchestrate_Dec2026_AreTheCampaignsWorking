"""Evidence pack builder combining Phase 1 data/metrics and Phase 2 creative observations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from code.creative.cache import CreativeCache
from code.creative.discovery import split_media_paths
from code.creative.inspector import format_timestamp
from code.data.db import ReadOnlyDatabase
from code.data.models import (
    AdLimit,
    AdRecord,
    CampaignBrief,
    CaseScope,
    DeliveryRecord,
    MarketingRequest,
)
from code.metrics.calculator import (
    PrimaryMetricResult,
    SecondaryMetricResult,
    calculate_primary_metric,
    calculate_secondary_metric,
)
from code.metrics.constraints import CapBreakdown, compute_effective_cap


@dataclass
class CandidateOption:
    """Pre-computed metrics and constraints for one (ad_id, scope_id) pair."""

    ad: AdRecord
    scope: CaseScope
    deliveries: List[DeliveryRecord]
    primary: PrimaryMetricResult
    secondary: SecondaryMetricResult
    ad_limit: Optional[AdLimit]
    cap_breakdown: CapBreakdown
    creative_facts: List[str] = field(default_factory=list)
    vision_status: str = "unavailable"


@dataclass
class EvidencePack:
    """Complete as_of-filtered evidence pack for a single MarketingRequest."""

    request: MarketingRequest
    brief: Optional[CampaignBrief]
    scopes: List[CaseScope]
    candidates: List[CandidateOption]
    ab_tests: List[Dict[str, Any]]
    video_segments: List[Dict[str, Any]]
    scheduled_limits: List[AdLimit]
    valid_source_ids: Set[str]
    candidates_by_pair: Dict[Tuple[str, str], CandidateOption]
    scopes_by_id: Dict[str, CaseScope]
    limits_by_pair: Dict[Tuple[str, str], AdLimit]
    unit_costs_by_pair: Dict[Tuple[str, str], float]

    def to_prompt_dict(self) -> Dict[str, Any]:
        """Serialize a compact, LLM-ready dictionary of grounded evidence."""
        allocatable: List[Dict[str, Any]] = []
        excluded: List[Dict[str, Any]] = []

        for c in self.candidates:
            reasons: List[str] = []
            if c.scope.eligible != 1:
                reasons.append("ineligible_scope")
            if c.cap_breakdown.effective_cap_usd is not None and c.cap_breakdown.effective_cap_usd <= 0:
                reasons.append("zero_effective_cap")
            if c.secondary.meets_limit is False:
                reasons.append(
                    f"failed_secondary({c.secondary.value}% {c.secondary.operator} {c.secondary.limit}%)"
                )
            elif (
                c.secondary.status == "pending"
                and c.secondary.arrives_before_deadline is False
            ):
                reasons.append(f"secondary_settles_after_deadline({c.secondary.settles_on})")

            if reasons:
                excluded.append(
                    {
                        "ad_variant_id": c.ad.ad_id,
                        "scope_id": c.scope.scope_id,
                        "reasons": reasons,
                        "primary": {"name": c.primary.name, "value": c.primary.value, "status": c.primary.status},
                        "secondary": {"name": c.secondary.name, "value": c.secondary.value, "status": c.secondary.status, "meets_limit": c.secondary.meets_limit},
                    }
                )
            else:
                allocatable.append(
                    {
                        "ad_variant_id": c.ad.ad_id,
                        "scope_id": c.scope.scope_id,
                        "ad_copy": (c.ad.ad_copy[:120] + "...") if c.ad.ad_copy and len(c.ad.ad_copy) > 120 else c.ad.ad_copy,
                        "cta": c.ad.cta,
                        "media_path": c.ad.media_path,
                        "vision_status": c.vision_status,
                        "spend_usd": c.primary.spend_usd,
                        "qualifying_outcomes": c.primary.qualifying_outcomes,
                        "primary": {"name": c.primary.name, "value": c.primary.value, "unit": c.primary.unit, "status": c.primary.status},
                        "secondary": {"name": c.secondary.name, "value": c.secondary.value, "status": c.secondary.status, "operator": c.secondary.operator, "limit": c.secondary.limit, "meets_limit": c.secondary.meets_limit},
                        "effective_cap_usd": c.cap_breakdown.effective_cap_usd,
                        "scope_max_spend_usd": c.scope.max_spend_usd,
                    }
                )

        objective = self.request.objective
        objective_direction = "minimize" if objective == "cost_per_outcome" else "maximize"

        def _sort_key(item: Dict[str, Any]) -> Tuple[int, float]:
            prim = item["primary"]
            val = prim["value"]
            if prim["status"] == "confirmed" and val is not None:
                return (0, float(val) if objective_direction == "minimize" else -float(val))
            if prim["status"] == "partial_window" and val is not None:
                return (1, float(val) if objective_direction == "minimize" else -float(val))
            return (2, 0.0)

        allocatable.sort(key=_sort_key)
        for rank_idx, item in enumerate(allocatable, start=1):
            item["rank_by_objective"] = rank_idx

        compact_segments = sorted(
            self.video_segments,
            key=lambda s: (-(s.get("cta_clicks") or 0), s.get("delivery_id", ""), s.get("timestamp_range", "")),
        )[:8]

        return {
            "request": {
                "case_id": self.request.case_id,
                "campaign_id": self.request.campaign_id,
                "question": self.request.question,
                "as_of": self.request.as_of,
                "decision_deadline": self.request.decision_deadline,
                "budget_usd": self.request.budget_usd,
                "objective": self.request.objective,
                "objective_direction": objective_direction,
                "success_event": self.request.success_event,
                "outcome_value_usd": self.request.outcome_value_usd,
                "incentive_cost_usd": self.request.incentive_cost_usd,
                "secondary_metric": self.request.secondary_metric,
                "secondary_operator": self.request.secondary_operator,
                "secondary_limit_pct": self.request.secondary_limit_pct,
            },
            "brief": {
                "title": self.brief.title if self.brief else None,
                "testing_allowance": self.brief.testing_allowance_text if self.brief else None,
            },
            "allocatable_candidates": allocatable,
            "excluded_candidates": excluded,
            "ab_tests": self.ab_tests,
            "video_segments": compact_segments,
            "video_segments_total_count": len(self.video_segments),
        }


class EvidencePackBuilder:
    """Builds strictly as_of-filtered EvidencePacks using Phase 1 & Phase 2 modules."""

    def __init__(
        self,
        db: ReadOnlyDatabase,
        briefs: Dict[str, CampaignBrief],
        creative_cache: Optional[CreativeCache] = None,
    ) -> None:
        self.db = db
        self.briefs = briefs
        self.creative_cache = creative_cache
        self._cache_by_path: Dict[str, Any] = {}
        if creative_cache is not None:
            for key, raw in creative_cache._entries.items():
                mpath = key.split("::", 1)[0]
                self._cache_by_path[mpath] = raw

    def build(self, request: MarketingRequest) -> EvidencePack:
        brief = self.briefs.get(request.campaign_id)
        scopes = self.db.get_case_scopes(request.case_id)
        scope_ids = [s.scope_id for s in scopes]
        scopes_by_id = {s.scope_id: s for s in scopes}

        deliveries = self.db.get_deliveries(scope_ids, as_of=request.as_of)
        delivery_ids = [d.delivery_id for d in deliveries]

        outcome_reports = self.db.get_latest_outcome_reports(
            delivery_ids, as_of=request.as_of, event=request.success_event
        )
        secondary_reports = self.db.get_latest_secondary_reports(
            delivery_ids, as_of=request.as_of, metric=request.secondary_metric
        )
        active_limits = self.db.get_active_ad_limits(scope_ids, as_of=request.as_of)
        scheduled_limits = self.db.get_scheduled_ad_limits(scope_ids, as_of=request.as_of)
        ab_records = self.db.get_ab_tests_for_deliveries(delivery_ids, as_of=request.as_of)
        seg_records = self.db.get_video_segment_metrics(delivery_ids, as_of=request.as_of)

        limits_by_pair: Dict[Tuple[str, str], AdLimit] = {
            (l.scope_id, l.ad_id): l for l in active_limits
        }

        campaign_ads = self.db.get_ads_for_campaign(request.campaign_id, include_peers=False)
        ads_by_id: Dict[str, AdRecord] = {a.ad_id: a for a in campaign_ads}

        # Group deliveries by (scope_id, ad_id)
        deliv_by_pair: Dict[Tuple[str, str], List[DeliveryRecord]] = {}
        for d in deliveries:
            if d.ad_id not in ads_by_id:
                fetched = self.db.get_ad(d.ad_id)
                if fetched:
                    ads_by_id[d.ad_id] = fetched
            deliv_by_pair.setdefault((d.scope_id, d.ad_id), []).append(d)

        # Build candidate list for every observed (scope_id, ad_id) plus eligible scopes with active limits
        candidate_pairs: Set[Tuple[str, str]] = set(deliv_by_pair.keys()) | set(
            limits_by_pair.keys()
        )

        candidates: List[CandidateOption] = []
        candidates_by_pair: Dict[Tuple[str, str], CandidateOption] = {}
        unit_costs_by_pair: Dict[Tuple[str, str], float] = {}

        for scope_id, ad_id in sorted(candidate_pairs):
            scope = scopes_by_id.get(scope_id)
            ad = ads_by_id.get(ad_id)
            if scope is None or ad is None:
                continue
            pair_delivs = deliv_by_pair.get((scope_id, ad_id), [])
            primary = calculate_primary_metric(
                objective=request.objective,
                deliveries=pair_delivs,
                outcome_reports=outcome_reports,
                success_event=request.success_event,
                outcome_value_usd=request.outcome_value_usd,
                incentive_cost_usd=request.incentive_cost_usd,
                decision_deadline=request.decision_deadline,
            )
            secondary = calculate_secondary_metric(
                metric_name=request.secondary_metric,
                operator=request.secondary_operator,
                limit_pct=request.secondary_limit_pct,
                deliveries=pair_delivs,
                secondary_reports=secondary_reports,
                decision_deadline=request.decision_deadline,
            )

            unit_cost: Optional[float] = None
            if (
                primary.qualifying_outcomes
                and primary.qualifying_outcomes > 0
                and primary.spend_usd > 0
            ):
                unit_cost = round(primary.spend_usd / primary.qualifying_outcomes, 4)
                unit_costs_by_pair[(scope_id, ad_id)] = unit_cost

            limit = limits_by_pair.get((scope_id, ad_id))
            cap_breakdown = compute_effective_cap(scope, limit, unit_cost_usd=unit_cost)

            creative_facts: List[str] = []
            vision_status = "unavailable"
            for mpath in split_media_paths(ad.media_path):
                cached = self._cache_by_path.get(mpath)
                if cached:
                    vision_status = cached.get("vision_status", "unavailable")
                    for obs in cached.get("observable_facts", []):
                        if obs.get("category") in ("metadata", "visual", "visible_text", "visual_cta"):
                            creative_facts.append(obs.get("fact", ""))

            cand = CandidateOption(
                ad=ad,
                scope=scope,
                deliveries=pair_delivs,
                primary=primary,
                secondary=secondary,
                ad_limit=limit,
                cap_breakdown=cap_breakdown,
                creative_facts=creative_facts,
                vision_status=vision_status,
            )
            candidates.append(cand)
            candidates_by_pair[(scope_id, ad_id)] = cand

        # Summarize A/B tests
        ab_by_comp: Dict[str, Dict[str, Any]] = {}
        for rec in ab_records:
            comp = ab_by_comp.setdefault(
                rec.comparison_id,
                {
                    "comparison_id": rec.comparison_id,
                    "reported_on": rec.reported_on,
                    "changed_element": rec.changed_element,
                    "held_fixed": rec.held_fixed,
                    "arms": {},
                },
            )
            comp["arms"].setdefault(rec.arm_id, []).append(rec.delivery_id)

        # Video segment metrics formatted with timestamps
        video_segments = [
            {
                "segment_report_id": s.segment_report_id,
                "delivery_id": s.delivery_id,
                "timestamp_range": f"{format_timestamp(s.segment_start_ms / 1000.0)}–{format_timestamp(s.segment_end_ms / 1000.0)}",
                "playbacks_at_start": s.playbacks_at_start,
                "playbacks_at_end": s.playbacks_at_end,
                "cta_clicks": s.cta_clicks,
                "reported_on": s.reported_on,
            }
            for s in seg_records
        ]

        # Build valid source IDs
        valid_source_ids: Set[str] = {request.case_id, request.campaign_id}
        valid_source_ids.update(scope_ids)
        valid_source_ids.update(ads_by_id.keys())
        valid_source_ids.update(delivery_ids)
        valid_source_ids.update(r.report_id for r in outcome_reports)
        valid_source_ids.update(r.report_id for r in secondary_reports)
        valid_source_ids.update(l.limit_id for l in active_limits)
        valid_source_ids.update(l.limit_id for l in scheduled_limits)
        valid_source_ids.update(ab_by_comp.keys())
        valid_source_ids.update(s.segment_report_id for s in seg_records)
        for ad in ads_by_id.values():
            for mpath in split_media_paths(ad.media_path):
                valid_source_ids.add(mpath)

        return EvidencePack(
            request=request,
            brief=brief,
            scopes=scopes,
            candidates=candidates,
            ab_tests=list(ab_by_comp.values()),
            video_segments=video_segments,
            scheduled_limits=scheduled_limits,
            valid_source_ids=valid_source_ids,
            candidates_by_pair=candidates_by_pair,
            scopes_by_id=scopes_by_id,
            limits_by_pair=limits_by_pair,
            unit_costs_by_pair=unit_costs_by_pair,
        )


def build_decision_metrics_list(evidence_pack: EvidencePack) -> List[Dict[str, Any]]:
    """Build deterministic decision_metrics_json entries from EvidencePack candidates."""
    entries: List[Dict[str, Any]] = []
    for c in evidence_pack.candidates:
        if not c.deliveries and c.primary.status == "unavailable":
            continue
        entries.append(
            {
                "ad_variant_id": c.ad.ad_id,
                "scope": {"scope_id": c.scope.scope_id},
                "spend_usd": c.primary.spend_usd,
                "qualifying_outcomes": c.primary.qualifying_outcomes,
                "primary": {
                    "name": c.primary.name,
                    "value": c.primary.value,
                    "unit": c.primary.unit,
                    "status": c.primary.status,
                },
                "secondary": {
                    "name": c.secondary.name,
                    "value": c.secondary.value,
                    "unit": c.secondary.unit,
                    "status": c.secondary.status,
                    "operator": c.secondary.operator,
                    "limit": c.secondary.limit,
                    "meets_limit": c.secondary.meets_limit,
                },
            }
        )
    return entries
