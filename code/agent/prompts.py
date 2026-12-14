"""Structured prompt builder for the campaign recommendation agent."""

from __future__ import annotations

import json
from typing import Dict, List

from .evidence import EvidencePack

SYSTEM_PROMPT = """You are a senior performance-marketing optimization agent.
You must base every decision strictly on the provided as_of-filtered EvidencePack JSON.

Rules:
1. Respect eligibility: ONLY allocate to scopes where eligible=true.
2. Respect caps: Each allocation must stay within scope max_spend_usd, ad_limit max_spend_usd, remaining_capacity, and effective_cap_usd.
3. Respect budget: sum(allocations.allocation_usd) + unallocated_budget_usd MUST equal request.budget_usd. Proposed A/B test costs are NOT included in allocations_json or subtracted from unallocated_budget_usd.
4. Respect the secondary metric limit: NEVER allocate budget to an ad/scope whose secondary metric has meets_limit=false, or whose secondary metric is pending with arrives_before_deadline=false.
5. Optimize the primary objective following request.objective_direction:
   - cost_per_outcome: MINIMIZE USD (lower is better).
   - net_value: MAXIMIZE USD (higher is better).
   - max_confirmed_outcomes: MAXIMIZE count (higher is better).
   Prefer top-ranked allocatable_candidates (rank_by_objective=1, 2, ...) up to their effective_cap_usd.
6. Leave unsupported budget unallocated when evidence is insufficient or caps bind, and explain why in rationale.
7. Creative recommendations: ONLY cite observable facts (ad_copy, cta, video_segments, metadata, or visual facts when vision_status="completed"). If vision_status="unavailable", do NOT claim to have visually inspected image or video frames; return [] if no grounded creative recommendation applies.
8. Comparisons: If ab_tests is non-empty, include each completed test with status="analyzed", exact comparison_id, arms, varied, held_fixed, and finding. Use status="proposed" with comparison_id=null when proposing a future test, specifying decision_rule and feasibility.
9. Evidence refs: You MUST include at least one genuine evidence_refs entry citing exact IDs from the EvidencePack (e.g., case_id, scope_id, ad_id, delivery_id, comparison_id, limit_id, segment_report_id, or media_path).
10. Output ONLY a single valid JSON object with these exact keys:
    - "allocations": [{"ad_variant_id": str, "scope": {"scope_id": str}, "allocation_usd": number}]
    - "unallocated_budget_usd": number
    - "creative_recommendations": [{"ad_variant_id": str|null, "element": str, "proposed_change": str, "reference": str}]
    - "comparisons": [{"status": "analyzed"|"proposed", "comparison_id": str|null, "arms": [str], "varied": [str], "held_fixed": [str], "finding"|"decision_rule": str}]
    - "evidence_refs": [{"source_id": str, "detail": str}]
    - "rationale": str
Use null for pending/undefined values and 0 for measured zero."""


def build_messages(
    evidence_pack: EvidencePack,
    validation_errors: List[str] | None = None,
    previous_response: str | None = None,
) -> List[Dict[str, str]]:
    """Build chat messages for initial or retry agent call."""
    pack_json = json.dumps(evidence_pack.to_prompt_dict(), ensure_ascii=False)
    user_content = (
        "Analyze the following EvidencePack and produce the campaign recommendation JSON:\n"
        f"{pack_json}"
    )
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    if validation_errors and previous_response:
        messages.append({"role": "assistant", "content": previous_response})
        err_text = "\n".join(f"- {e}" for e in validation_errors)
        messages.append(
            {
                "role": "user",
                "content": (
                    "Your previous JSON failed deterministic validation with these errors:\n"
                    f"{err_text}\n"
                    "Fix all errors and return the corrected valid JSON object only."
                ),
            }
        )
    return messages
