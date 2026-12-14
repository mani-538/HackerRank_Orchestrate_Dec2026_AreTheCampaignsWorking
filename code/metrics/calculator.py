"""Primary and secondary metric calculations with status preservation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from code.data.models import DeliveryRecord, OutcomeReport, SecondaryReport


@dataclass(frozen=True)
class PrimaryMetricResult:
    """Calculated primary metric for an ad/scope or pooled A/B arm."""

    name: str
    value: Optional[float]
    unit: str
    status: str  # confirmed | pending | unavailable | partial_window
    spend_usd: float
    qualifying_outcomes: Optional[int]
    settles_on: Optional[str] = None
    arrives_before_deadline: Optional[bool] = None
    note: Optional[str] = None


@dataclass(frozen=True)
class SecondaryMetricResult:
    """Calculated secondary metric with limit check."""

    name: str
    value: Optional[float]
    unit: str
    status: str  # confirmed | pending | unavailable | partial_window
    operator: str
    limit: float
    meets_limit: Optional[bool]
    numerator: Optional[int]
    denominator: Optional[int]
    settles_on: Optional[str] = None
    arrives_before_deadline: Optional[bool] = None
    note: Optional[str] = None


def _max_date(dates: Sequence[Optional[str]]) -> Optional[str]:
    valid = [d for d in dates if d]
    return max(valid) if valid else None


def calculate_primary_metric(
    objective: str,
    deliveries: Sequence[DeliveryRecord],
    outcome_reports: Sequence[OutcomeReport],
    success_event: str,
    outcome_value_usd: Optional[float] = None,
    incentive_cost_usd: Optional[float] = None,
    decision_deadline: Optional[str] = None,
) -> PrimaryMetricResult:
    """Compute primary metric from deliveries and latest outcome reports."""
    unit = "count" if objective == "max_confirmed_outcomes" else "USD"
    total_spend = round(sum(d.spend_usd for d in deliveries), 2)

    if not deliveries:
        return PrimaryMetricResult(
            name=objective,
            value=None,
            unit=unit,
            status="unavailable",
            spend_usd=0.0,
            qualifying_outcomes=None,
            note="No deliveries available by as_of.",
        )

    reports_by_delivery = {
        r.delivery_id: r for r in outcome_reports if r.event == success_event
    }
    matched_reports = [reports_by_delivery.get(d.delivery_id) for d in deliveries]

    if any(r is None for r in matched_reports):
        return PrimaryMetricResult(
            name=objective,
            value=None,
            unit=unit,
            status="unavailable",
            spend_usd=total_spend,
            qualifying_outcomes=None,
            note=f"Missing outcome report for event '{success_event}'.",
        )

    concrete_reports = [r for r in matched_reports if r is not None]
    pending_reports = [r for r in concrete_reports if r.count is None]
    if pending_reports:
        settles_on = _max_date([r.settles_on for r in pending_reports])
        arrives = (
            (settles_on <= decision_deadline)
            if (settles_on and decision_deadline)
            else None
        )
        return PrimaryMetricResult(
            name=objective,
            value=None,
            unit=unit,
            status="pending",
            spend_usd=total_spend,
            qualifying_outcomes=None,
            settles_on=settles_on,
            arrives_before_deadline=arrives,
            note="Outcome count is pending settlement.",
        )

    total_outcomes = sum(r.count for r in concrete_reports if r.count is not None)
    is_partial = any(
        r.measurement_definition
        and "partial" in r.measurement_definition.lower()
        for r in concrete_reports
    )
    status = "partial_window" if is_partial else "confirmed"

    if objective == "cost_per_outcome":
        if total_outcomes == 0:
            return PrimaryMetricResult(
                name=objective,
                value=None,
                unit="USD",
                status="unavailable",
                spend_usd=total_spend,
                qualifying_outcomes=0,
                note="Zero qualifying outcomes; cost_per_outcome is undefined.",
            )
        value = round(total_spend / total_outcomes, 2)
        return PrimaryMetricResult(
            name=objective,
            value=value,
            unit="USD",
            status=status,
            spend_usd=total_spend,
            qualifying_outcomes=total_outcomes,
        )

    if objective == "max_confirmed_outcomes":
        return PrimaryMetricResult(
            name=objective,
            value=total_outcomes,
            unit="count",
            status=status,
            spend_usd=total_spend,
            qualifying_outcomes=total_outcomes,
        )

    if objective == "net_value":
        if outcome_value_usd is None:
            return PrimaryMetricResult(
                name=objective,
                value=None,
                unit="USD",
                status="unavailable",
                spend_usd=total_spend,
                qualifying_outcomes=total_outcomes,
                note="Missing outcome_value_usd for net_value calculation.",
            )
        per_outcome_net = outcome_value_usd - (incentive_cost_usd or 0.0)
        value = round(total_outcomes * per_outcome_net - total_spend, 2)
        return PrimaryMetricResult(
            name=objective,
            value=value,
            unit="USD",
            status=status,
            spend_usd=total_spend,
            qualifying_outcomes=total_outcomes,
        )

    raise ValueError(f"Unsupported primary objective: {objective}")


def calculate_secondary_metric(
    metric_name: str,
    operator: str,
    limit_pct: float,
    deliveries: Sequence[DeliveryRecord],
    secondary_reports: Sequence[SecondaryReport],
    decision_deadline: Optional[str] = None,
) -> SecondaryMetricResult:
    """Compute secondary metric percentage and evaluate <= or >= limit."""
    if operator not in ("<=", ">="):
        raise ValueError(f"Unsupported secondary operator: {operator}")

    if not deliveries:
        return SecondaryMetricResult(
            name=metric_name,
            value=None,
            unit="percent",
            status="unavailable",
            operator=operator,
            limit=limit_pct,
            meets_limit=None,
            numerator=None,
            denominator=None,
            note="No deliveries available by as_of.",
        )

    reports_by_delivery = {
        r.delivery_id: r for r in secondary_reports if r.metric == metric_name
    }
    matched_reports = [reports_by_delivery.get(d.delivery_id) for d in deliveries]

    if any(r is None for r in matched_reports):
        return SecondaryMetricResult(
            name=metric_name,
            value=None,
            unit="percent",
            status="unavailable",
            operator=operator,
            limit=limit_pct,
            meets_limit=None,
            numerator=None,
            denominator=None,
            note=f"Missing secondary report for metric '{metric_name}'.",
        )

    concrete_reports = [r for r in matched_reports if r is not None]
    pending_reports = [r for r in concrete_reports if r.numerator is None]
    if pending_reports:
        settles_on = _max_date([r.settles_on for r in pending_reports])
        arrives = (
            (settles_on <= decision_deadline)
            if (settles_on and decision_deadline)
            else None
        )
        return SecondaryMetricResult(
            name=metric_name,
            value=None,
            unit="percent",
            status="pending",
            operator=operator,
            limit=limit_pct,
            meets_limit=None,
            numerator=None,
            denominator=sum(r.denominator or 0 for r in concrete_reports),
            settles_on=settles_on,
            arrives_before_deadline=arrives,
            note="Secondary metric numerator is pending settlement.",
        )

    total_num = sum(r.numerator for r in concrete_reports if r.numerator is not None)
    total_den = sum(
        r.denominator for r in concrete_reports if r.denominator is not None
    )

    if total_den == 0:
        return SecondaryMetricResult(
            name=metric_name,
            value=None,
            unit="percent",
            status="unavailable",
            operator=operator,
            limit=limit_pct,
            meets_limit=None,
            numerator=total_num,
            denominator=0,
            note="Zero denominator; secondary rate is undefined.",
        )

    pct = round((total_num / total_den) * 100.0, 2)
    meets_limit = (pct <= limit_pct) if operator == "<=" else (pct >= limit_pct)

    return SecondaryMetricResult(
        name=metric_name,
        value=pct,
        unit="percent",
        status="confirmed",
        operator=operator,
        limit=limit_pct,
        meets_limit=meets_limit,
        numerator=total_num,
        denominator=total_den,
    )
