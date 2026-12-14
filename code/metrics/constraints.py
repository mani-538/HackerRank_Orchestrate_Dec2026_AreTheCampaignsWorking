"""Budget, scope eligibility, ad limit, and remaining capacity checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from code.data.models import AdLimit, CaseScope, MarketingRequest


@dataclass(frozen=True)
class AllocationProposal:
    """A proposed budget allocation for an ad variant in a scope."""

    ad_variant_id: str
    scope_id: str
    allocation_usd: float


@dataclass(frozen=True)
class CapBreakdown:
    """Effective spend cap breakdown for an (ad_id, scope_id) pair."""

    scope_max_spend_usd: Optional[float]
    ad_max_spend_usd: Optional[float]
    capacity_spend_cap_usd: Optional[float]
    effective_cap_usd: Optional[float]


@dataclass(frozen=True)
class ConstraintValidationResult:
    """Result of validating a set of allocations against all constraints."""

    is_valid: bool
    total_allocated_usd: float
    unallocated_budget_usd: float
    violations: Tuple[str, ...]


def check_scope_eligibility(scope: CaseScope) -> Tuple[bool, str]:
    """Check whether a CaseScope is eligible for client ad spend."""
    if scope.case_id is None:
        return False, f"Scope {scope.scope_id} is a peer scope (case_id is NULL)."
    if scope.eligible != 1:
        return False, f"Scope {scope.scope_id} is marked ineligible (eligible={scope.eligible})."
    return True, "Eligible"


def compute_effective_cap(
    scope: CaseScope,
    ad_limit: Optional[AdLimit] = None,
    unit_cost_usd: Optional[float] = None,
) -> CapBreakdown:
    """Compute the tightest spend cap from scope limits, ad limits, and capacity."""
    caps: List[float] = []

    scope_cap = scope.max_spend_usd
    if scope_cap is not None:
        caps.append(scope_cap)

    ad_cap = ad_limit.max_spend_usd if ad_limit is not None else None
    if ad_cap is not None:
        caps.append(ad_cap)

    capacity_cap: Optional[float] = None
    if ad_limit is not None and ad_limit.remaining_capacity is not None:
        if ad_limit.remaining_capacity == 0:
            capacity_cap = 0.0
            caps.append(0.0)
        elif unit_cost_usd is not None and unit_cost_usd > 0:
            capacity_cap = round(ad_limit.remaining_capacity * unit_cost_usd, 2)
            caps.append(capacity_cap)

    effective_cap = min(caps) if caps else None
    return CapBreakdown(
        scope_max_spend_usd=scope_cap,
        ad_max_spend_usd=ad_cap,
        capacity_spend_cap_usd=capacity_cap,
        effective_cap_usd=effective_cap,
    )


def validate_allocations(
    request: MarketingRequest,
    allocations: Sequence[AllocationProposal],
    scopes_by_id: Dict[str, CaseScope],
    limits_by_pair: Dict[Tuple[str, str], AdLimit],
    unit_costs_by_pair: Optional[Dict[Tuple[str, str], float]] = None,
) -> ConstraintValidationResult:
    """Validate proposed allocations against eligibility, budget, scope caps, and ad limits."""
    violations: List[str] = []
    spend_by_scope: Dict[str, float] = {}
    spend_by_pair: Dict[Tuple[str, str], float] = {}
    unit_costs = unit_costs_by_pair or {}

    total_allocated = 0.0
    for alloc in allocations:
        if alloc.allocation_usd < 0:
            violations.append(
                f"Negative allocation {alloc.allocation_usd} for ({alloc.ad_variant_id}, {alloc.scope_id})."
            )
            continue

        total_allocated += alloc.allocation_usd
        scope = scopes_by_id.get(alloc.scope_id)
        if scope is None:
            violations.append(f"Unknown scope_id '{alloc.scope_id}' for {request.case_id}.")
            continue
        if scope.case_id != request.case_id:
            violations.append(
                f"Scope '{alloc.scope_id}' belongs to '{scope.case_id}', not '{request.case_id}'."
            )
        eligible, reason = check_scope_eligibility(scope)
        if not eligible:
            violations.append(reason)

        spend_by_scope[alloc.scope_id] = (
            spend_by_scope.get(alloc.scope_id, 0.0) + alloc.allocation_usd
        )
        pair = (alloc.scope_id, alloc.ad_variant_id)
        spend_by_pair[pair] = spend_by_pair.get(pair, 0.0) + alloc.allocation_usd

    for scope_id, scope_spend in spend_by_scope.items():
        scope = scopes_by_id.get(scope_id)
        if scope and scope.max_spend_usd is not None and scope_spend > scope.max_spend_usd + 1e-9:
            violations.append(
                f"Scope {scope_id} spend ${scope_spend:.2f} exceeds max_spend_usd ${scope.max_spend_usd:.2f}."
            )

    for (scope_id, ad_id), pair_spend in spend_by_pair.items():
        limit = limits_by_pair.get((scope_id, ad_id))
        if limit is None:
            continue
        if limit.max_spend_usd is not None and pair_spend > limit.max_spend_usd + 1e-9:
            violations.append(
                f"Ad {ad_id} in {scope_id} spend ${pair_spend:.2f} exceeds ad_limit max_spend_usd ${limit.max_spend_usd:.2f}."
            )
        if limit.remaining_capacity is not None:
            if limit.remaining_capacity == 0 and pair_spend > 0:
                violations.append(
                    f"Ad {ad_id} in {scope_id} has remaining_capacity=0 but allocated ${pair_spend:.2f}."
                )
            elif (scope_id, ad_id) in unit_costs and unit_costs[(scope_id, ad_id)] > 0:
                cap_usd = round(limit.remaining_capacity * unit_costs[(scope_id, ad_id)], 2)
                if pair_spend > cap_usd + 1e-9:
                    violations.append(
                        f"Ad {ad_id} in {scope_id} spend ${pair_spend:.2f} exceeds remaining_capacity cap ${cap_usd:.2f}."
                    )

    total_allocated = round(total_allocated, 2)
    if total_allocated > request.budget_usd + 1e-9:
        violations.append(
            f"Total allocated ${total_allocated:.2f} exceeds request budget ${request.budget_usd:.2f}."
        )

    unallocated = round(request.budget_usd - total_allocated, 2)
    return ConstraintValidationResult(
        is_valid=len(violations) == 0,
        total_allocated_usd=total_allocated,
        unallocated_budget_usd=unallocated,
        violations=tuple(violations),
    )
