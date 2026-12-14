"""Deterministic metric calculations and budget/eligibility/limit constraint checks."""

from .calculator import (
    PrimaryMetricResult,
    SecondaryMetricResult,
    calculate_primary_metric,
    calculate_secondary_metric,
)
from .constraints import (
    AllocationProposal,
    CapBreakdown,
    ConstraintValidationResult,
    check_scope_eligibility,
    compute_effective_cap,
    validate_allocations,
)

__all__ = [
    "AllocationProposal",
    "CapBreakdown",
    "ConstraintValidationResult",
    "PrimaryMetricResult",
    "SecondaryMetricResult",
    "calculate_primary_metric",
    "calculate_secondary_metric",
    "check_scope_eligibility",
    "compute_effective_cap",
    "validate_allocations",
]
