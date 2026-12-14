"""Unit tests for Phase 1 data loaders, temporal SQLite queries, metrics, and constraints."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from code.data import (
    AdLimit,
    CaseScope,
    DeliveryRecord,
    MarketingRequest,
    OutcomeReport,
    ReadOnlyDatabase,
    SecondaryReport,
    load_campaign_briefs,
    load_marketing_requests,
)
from code.metrics import (
    AllocationProposal,
    calculate_primary_metric,
    calculate_secondary_metric,
    check_scope_eligibility,
    compute_effective_cap,
    validate_allocations,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"


class TestTemporalCutoffAndLoaders(unittest.TestCase):
    """Test read-only SQLite temporal cutoff filtering using isolated temp DBs."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_dir = Path(self.tmpdir.name)
        self._build_temp_dbs()
        self.db = ReadOnlyDatabase(self.db_dir)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _build_temp_dbs(self) -> None:
        # delivery_report.sqlite
        conn = sqlite3.connect(self.db_dir / "delivery_report.sqlite")
        conn.execute(
            """CREATE TABLE delivery_report (
                delivery_id TEXT PRIMARY KEY, scope_id TEXT, delivery_date TEXT,
                impressions INTEGER, clicks INTEGER, interactions INTEGER,
                video_starts INTEGER, spend_usd REAL, ad_id TEXT
            )"""
        )
        conn.executemany(
            "INSERT INTO delivery_report VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("d1", "s1", "2026-06-01", 1000, 50, 60, None, 50.0, "a1"),
                ("d2", "s1", "2026-06-10", 1000, 50, 60, None, 50.0, "a1"),
            ],
        )
        conn.commit()
        conn.close()

        # outcome_reports.sqlite
        conn = sqlite3.connect(self.db_dir / "outcome_reports.sqlite")
        conn.execute(
            """CREATE TABLE outcome_reports (
                report_id TEXT PRIMARY KEY, delivery_id TEXT, event TEXT,
                stage TEXT, count INTEGER, reported_on TEXT,
                settles_on TEXT, measurement_definition TEXT
            )"""
        )
        conn.executemany(
            "INSERT INTO outcome_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("or1", "d1", "order", "outcome", 20, "2026-06-03", None, None),
                ("or2", "d1", "order", "outcome", 10, "2026-06-06", None, "Revised review"),
                ("or3", "d2", "order", "outcome", 15, "2026-06-12", None, None),
            ],
        )
        conn.commit()
        conn.close()

        # secondary_reports.sqlite
        conn = sqlite3.connect(self.db_dir / "secondary_reports.sqlite")
        conn.execute(
            """CREATE TABLE secondary_reports (
                report_id TEXT PRIMARY KEY, delivery_id TEXT, metric TEXT,
                numerator INTEGER, denominator INTEGER, window_days INTEGER,
                reported_on TEXT, settles_on TEXT
            )"""
        )
        conn.executemany(
            "INSERT INTO secondary_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("sr1", "d1", "return_rate", None, 20, 7, "2026-06-04", "2026-06-08"),
                ("sr2", "d1", "return_rate", 0, 20, 7, "2026-06-08", None),
            ],
        )
        conn.commit()
        conn.close()

        # ad_limits.sqlite
        conn = sqlite3.connect(self.db_dir / "ad_limits.sqlite")
        conn.execute(
            """CREATE TABLE ad_limits (
                limit_id TEXT PRIMARY KEY, scope_id TEXT, ad_id TEXT,
                max_spend_usd REAL, remaining_capacity INTEGER,
                effective_on TEXT, reported_on TEXT, reason TEXT
            )"""
        )
        conn.executemany(
            "INSERT INTO ad_limits VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("l1", "s1", "a1", 100.0, None, "2026-06-01", "2026-06-01", "initial"),
                ("l2", "s1", "a1", 60.0, 5, "2026-06-05", "2026-06-05", "tightened"),
                ("l3", "s1", "a1", 200.0, None, "2026-06-15", "2026-06-05", "future"),
            ],
        )
        conn.commit()
        conn.close()

    def test_delivery_cutoff(self) -> None:
        deliveries = self.db.get_deliveries(["s1"], as_of="2026-06-05")
        self.assertEqual([d.delivery_id for d in deliveries], ["d1"])

    def test_latest_outcome_snapshot_respects_cutoff(self) -> None:
        early = self.db.get_latest_outcome_reports(["d1"], as_of="2026-06-05")
        self.assertEqual(len(early), 1)
        self.assertEqual(early[0].count, 20)

        later = self.db.get_latest_outcome_reports(["d1"], as_of="2026-06-06")
        self.assertEqual(len(later), 1)
        self.assertEqual(later[0].count, 10)

    def test_secondary_pending_then_zero_respects_cutoff(self) -> None:
        pending = self.db.get_latest_secondary_reports(["d1"], as_of="2026-06-05")
        self.assertIsNone(pending[0].numerator)
        self.assertEqual(pending[0].settles_on, "2026-06-08")

        settled = self.db.get_latest_secondary_reports(["d1"], as_of="2026-06-08")
        self.assertEqual(settled[0].numerator, 0)

    def test_ad_limits_effective_and_scheduled(self) -> None:
        active = self.db.get_active_ad_limits(["s1"], as_of="2026-06-05")
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0].limit_id, "l2")
        self.assertEqual(active[0].max_spend_usd, 60.0)

        scheduled = self.db.get_scheduled_ad_limits(["s1"], as_of="2026-06-05")
        self.assertEqual([s.limit_id for s in scheduled], ["l3"])


class TestMetricCalculations(unittest.TestCase):
    """Test primary and secondary metric calculations and status semantics."""

    def setUp(self) -> None:
        self.deliveries = [
            DeliveryRecord("d1", "s1", "2026-06-01", 1000, 50, None, None, 60.0, "a1")
        ]

    def test_cost_per_outcome_confirmed_and_zero_outcomes(self) -> None:
        reports = [OutcomeReport("or1", "d1", "order", "outcome", 12, "2026-06-03", None, None)]
        res = calculate_primary_metric("cost_per_outcome", self.deliveries, reports, "order")
        self.assertEqual(res.status, "confirmed")
        self.assertEqual(res.value, 5.0)
        self.assertEqual(res.unit, "USD")

        zero_reports = [OutcomeReport("or1", "d1", "order", "outcome", 0, "2026-06-03", None, None)]
        res_zero = calculate_primary_metric("cost_per_outcome", self.deliveries, zero_reports, "order")
        self.assertEqual(res_zero.status, "unavailable")
        self.assertIsNone(res_zero.value)
        self.assertEqual(res_zero.qualifying_outcomes, 0)

    def test_net_value_with_and_without_incentive(self) -> None:
        reports = [OutcomeReport("or1", "d1", "order", "outcome", 10, "2026-06-03", None, None)]
        res = calculate_primary_metric(
            "net_value", self.deliveries, reports, "order", outcome_value_usd=25.0
        )
        self.assertEqual(res.value, 190.0)  # 10 * 25 - 60

        res_inc = calculate_primary_metric(
            "net_value",
            self.deliveries,
            reports,
            "order",
            outcome_value_usd=25.0,
            incentive_cost_usd=5.0,
        )
        self.assertEqual(res_inc.value, 140.0)  # 10 * (25 - 5) - 60

    def test_max_confirmed_outcomes_and_partial_window(self) -> None:
        reports = [
            OutcomeReport("or1", "d1", "order", "outcome", 0, "2026-06-03", None, "Partial window snapshot")
        ]
        res = calculate_primary_metric("max_confirmed_outcomes", self.deliveries, reports, "order")
        self.assertEqual(res.status, "partial_window")
        self.assertEqual(res.value, 0)
        self.assertEqual(res.unit, "count")

    def test_primary_pending_deadline_check(self) -> None:
        reports = [OutcomeReport("or1", "d1", "order", "outcome", None, "2026-06-03", "2026-06-08", None)]
        res = calculate_primary_metric(
            "cost_per_outcome",
            self.deliveries,
            reports,
            "order",
            decision_deadline="2026-06-07",
        )
        self.assertEqual(res.status, "pending")
        self.assertIsNone(res.value)
        self.assertFalse(res.arrives_before_deadline)

    def test_secondary_operators_and_statuses(self) -> None:
        # <= pass with 0%
        sr_zero = [SecondaryReport("sr1", "d1", "uninstall", 0, 25, 7, "2026-06-03", None)]
        res_le = calculate_secondary_metric("uninstall", "<=", 10.0, self.deliveries, sr_zero)
        self.assertEqual(res_le.status, "confirmed")
        self.assertEqual(res_le.value, 0.0)
        self.assertTrue(res_le.meets_limit)

        # >= pass & fail
        sr_ge = [SecondaryReport("sr2", "d1", "delivery_success", 94, 100, 7, "2026-06-03", None)]
        res_ge_pass = calculate_secondary_metric("delivery_success", ">=", 92.0, self.deliveries, sr_ge)
        self.assertTrue(res_ge_pass.meets_limit)
        res_ge_fail = calculate_secondary_metric("delivery_success", ">=", 95.0, self.deliveries, sr_ge)
        self.assertFalse(res_ge_fail.meets_limit)

        # pending
        sr_pend = [SecondaryReport("sr3", "d1", "uninstall", None, 25, 7, "2026-06-03", "2026-06-06")]
        res_pend = calculate_secondary_metric(
            "uninstall", "<=", 10.0, self.deliveries, sr_pend, decision_deadline="2026-06-07"
        )
        self.assertEqual(res_pend.status, "pending")
        self.assertIsNone(res_pend.meets_limit)
        self.assertTrue(res_pend.arrives_before_deadline)

        # zero denominator -> unavailable
        sr_den0 = [SecondaryReport("sr4", "d1", "uninstall", 0, 0, 7, "2026-06-03", None)]
        res_den0 = calculate_secondary_metric("uninstall", "<=", 10.0, self.deliveries, sr_den0)
        self.assertEqual(res_den0.status, "unavailable")
        self.assertIsNone(res_den0.value)
        self.assertIsNone(res_den0.meets_limit)


class TestConstraints(unittest.TestCase):
    """Test scope eligibility, effective caps, and allocation validation."""

    def test_eligibility_and_caps(self) -> None:
        eligible_scope = CaseScope("s1", "c1", "US", "Boston", "adults", "FB", "feed", None, None, None, None, 1, 80.0)
        ineligible_scope = CaseScope("s2", "c1", "US", "NYC", "adults", "FB", "feed", None, None, None, None, 0, None)
        peer_scope = CaseScope("s3", None, "US", "LA", "adults", "FB", "feed", None, None, None, None, None, None)

        self.assertTrue(check_scope_eligibility(eligible_scope)[0])
        self.assertFalse(check_scope_eligibility(ineligible_scope)[0])
        self.assertFalse(check_scope_eligibility(peer_scope)[0])

        limit = AdLimit("l1", "s1", "a1", 70.0, 10, "2026-06-01", "2026-06-01", "cap")
        cap = compute_effective_cap(eligible_scope, limit, unit_cost_usd=5.0)
        self.assertEqual(cap.effective_cap_usd, 50.0)  # min(80, 70, 10*5)

    def test_validate_allocations(self) -> None:
        req = MarketingRequest(
            "c1", "camp1", "q", "2026-06-05", "2026-06-07", 100.0,
            "cost_per_outcome", "order", None, None, "uninstall", "<=", 10.0
        )
        s1 = CaseScope("s1", "c1", "US", "Boston", "adults", "FB", "feed", None, None, None, None, 1, 80.0)
        limit = AdLimit("l1", "s1", "a1", 60.0, 10, "2026-06-01", "2026-06-01", "cap")

        ok = validate_allocations(
            req,
            [AllocationProposal("a1", "s1", 50.0)],
            {"s1": s1},
            {("s1", "a1"): limit},
            {("s1", "a1"): 5.0},
        )
        self.assertTrue(ok.is_valid)
        self.assertEqual(ok.unallocated_budget_usd, 50.0)

        bad = validate_allocations(
            req,
            [AllocationProposal("a1", "s1", 55.0)],
            {"s1": s1},
            {("s1", "a1"): limit},
            {("s1", "a1"): 5.0},
        )
        self.assertFalse(bad.is_valid)
        self.assertTrue(any("remaining_capacity" in v for v in bad.violations))


class TestDatasetIntegrationReadOnly(unittest.TestCase):
    """Read-only structural verification against the actual dataset directory."""

    def test_dataset_loaders_and_counts(self) -> None:
        scored = load_marketing_requests(DATASET_DIR / "marketing_requests.csv")
        samples = load_marketing_requests(DATASET_DIR / "sample_marketing_requests.csv")
        briefs = load_campaign_briefs(DATASET_DIR / "campaign_briefs")

        self.assertEqual(len(scored), 500)
        self.assertEqual(len(samples), 37)
        self.assertEqual(len(briefs), 30)

        db = ReadOnlyDatabase(DATASET_DIR)
        first = samples[0]
        scopes = db.get_case_scopes(first.case_id)
        self.assertGreater(len(scopes), 0)
        deliveries = db.get_deliveries([s.scope_id for s in scopes], as_of=first.as_of)
        for d in deliveries:
            self.assertLessEqual(d.delivery_date, first.as_of)


if __name__ == "__main__":
    unittest.main()
