"""Strict JSON response parser and deterministic constraint/evidence validator."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from code.metrics.constraints import AllocationProposal, validate_allocations
from .evidence import EvidencePack, build_decision_metrics_list

REQUIRED_KEYS = (
    "allocations",
    "unallocated_budget_usd",
    "creative_recommendations",
    "comparisons",
    "evidence_refs",
    "rationale",
)

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(frozen=True)
class ValidationResult:
    """Result of parsing and validating an LLM response against EvidencePack."""

    is_valid: bool
    parsed: Optional[Dict[str, Any]]
    errors: Tuple[str, ...]


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse a JSON object from raw LLM output, stripping markdown fences if present."""
    text = (raw_text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2:
            text = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        match = _JSON_BLOCK_RE.search(text)
        if not match:
            raise
        obj = json.loads(match.group(0))
    if not isinstance(obj, dict):
        raise ValueError("LLM response JSON must be an object.")
    return obj


def parse_and_validate_response(
    raw_text: str, evidence_pack: EvidencePack
) -> ValidationResult:
    """Parse LLM JSON and validate schema, constraints, secondary limits, and evidence refs."""
    try:
        data = extract_json_object(raw_text)
    except Exception as exc:
        return ValidationResult(False, None, (f"Malformed JSON: {exc}",))

    errors: List[str] = []
    for key in REQUIRED_KEYS:
        if key not in data:
            errors.append(f"Missing required key: '{key}'.")
    if errors:
        return ValidationResult(False, data, tuple(errors))

    if "decision_metrics" not in data:
        data["decision_metrics"] = build_decision_metrics_list(evidence_pack)

    # Type checks
    for list_key in (
        "allocations",
        "decision_metrics",
        "creative_recommendations",
        "comparisons",
        "evidence_refs",
    ):
        if not isinstance(data[list_key], list):
            errors.append(f"'{list_key}' must be a JSON array.")
    if not isinstance(data["unallocated_budget_usd"], (int, float)):
        errors.append("'unallocated_budget_usd' must be a number.")
    if not isinstance(data["rationale"], str) or not data["rationale"].strip():
        errors.append("'rationale' must be a non-empty string.")
    if errors:
        return ValidationResult(False, data, tuple(errors))

    # Validate allocations
    proposals: List[AllocationProposal] = []
    for idx, item in enumerate(data["allocations"]):
        if not isinstance(item, dict):
            errors.append(f"allocations[{idx}] must be an object.")
            continue
        ad_id = item.get("ad_variant_id")
        scope_obj = item.get("scope")
        amt = item.get("allocation_usd")
        if not isinstance(ad_id, str) or not ad_id:
            errors.append(f"allocations[{idx}].ad_variant_id must be a non-empty string.")
            continue
        if not isinstance(scope_obj, dict) or not isinstance(scope_obj.get("scope_id"), str):
            errors.append(f"allocations[{idx}].scope.scope_id must be a string.")
            continue
        if not isinstance(amt, (int, float)) or isinstance(amt, bool):
            errors.append(f"allocations[{idx}].allocation_usd must be a number.")
            continue
        scope_id = scope_obj["scope_id"]
        proposals.append(AllocationProposal(ad_id, scope_id, float(amt)))

        # Check secondary limit & pending deadline on allocated candidate
        cand = evidence_pack.candidates_by_pair.get((scope_id, ad_id))
        if cand is not None:
            if cand.secondary.meets_limit is False:
                errors.append(
                    f"Allocation to ({ad_id}, {scope_id}) violates secondary metric "
                    f"'{cand.secondary.name}' ({cand.secondary.value}% vs {cand.secondary.operator} {cand.secondary.limit}%)."
                )
            elif (
                cand.secondary.status == "pending"
                and cand.secondary.arrives_before_deadline is False
            ):
                errors.append(
                    f"Allocation to ({ad_id}, {scope_id}) has pending secondary metric settling "
                    f"on {cand.secondary.settles_on} after decision_deadline {evidence_pack.request.decision_deadline}."
                )

    if proposals or data["allocations"] == []:
        constraint_res = validate_allocations(
            request=evidence_pack.request,
            allocations=proposals,
            scopes_by_id=evidence_pack.scopes_by_id,
            limits_by_pair=evidence_pack.limits_by_pair,
            unit_costs_by_pair=evidence_pack.unit_costs_by_pair,
        )
        errors.extend(constraint_res.violations)
        reported_unalloc = round(float(data["unallocated_budget_usd"]), 2)
        if abs(reported_unalloc - constraint_res.unallocated_budget_usd) > 0.01:
            errors.append(
                f"unallocated_budget_usd ({reported_unalloc}) does not reconcile: "
                f"budget_usd ({evidence_pack.request.budget_usd}) - sum(allocations) ({constraint_res.total_allocated_usd}) "
                f"= {constraint_res.unallocated_budget_usd}. Set unallocated_budget_usd to {constraint_res.unallocated_budget_usd}."
            )

    # Validate creative_recommendations
    known_ad_ids = {c.ad.ad_id for c in evidence_pack.candidates}
    for idx, rec in enumerate(data["creative_recommendations"]):
        if not isinstance(rec, dict):
            errors.append(f"creative_recommendations[{idx}] must be an object.")
            continue
        ad_id = rec.get("ad_variant_id")
        if ad_id is not None and ad_id not in known_ad_ids:
            errors.append(f"creative_recommendations[{idx}] references unknown ad_variant_id '{ad_id}'.")

    # Validate comparisons
    for idx, comp in enumerate(data["comparisons"]):
        if not isinstance(comp, dict):
            errors.append(f"comparisons[{idx}] must be an object.")
            continue
        status = comp.get("status")
        if status not in ("analyzed", "proposed"):
            errors.append(f"comparisons[{idx}].status must be 'analyzed' or 'proposed'.")

    # Validate evidence_refs
    if (evidence_pack.candidates or evidence_pack.ab_tests) and len(data["evidence_refs"]) == 0:
        errors.append(
            f"evidence_refs cannot be empty when supporting evidence exists (cite e.g. '{evidence_pack.request.case_id}' and relevant scope/ad/delivery/comparison IDs)."
        )
    for idx, ref in enumerate(data["evidence_refs"]):
        if not isinstance(ref, dict):
            errors.append(f"evidence_refs[{idx}] must be an object.")
            continue
        sid = ref.get("source_id")
        if not isinstance(sid, str) or sid not in evidence_pack.valid_source_ids:
            errors.append(
                f"evidence_refs[{idx}].source_id '{sid}' is not a valid source ID in EvidencePack."
            )

    return ValidationResult(len(errors) == 0, data, tuple(errors))
