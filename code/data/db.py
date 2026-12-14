"""Read-only SQLite data access with mandatory temporal cutoff filtering."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from .models import (
    ABTestArmRecord,
    AdLimit,
    AdRecord,
    CaseScope,
    DeliveryRecord,
    OutcomeReport,
    SecondaryReport,
    VideoSegmentMetric,
)


def _placeholders(items: Sequence[str]) -> str:
    return ",".join("?" for _ in items)


class ReadOnlyDatabase:
    """Read-only query interface over the dataset/*.sqlite files."""

    def __init__(self, dataset_dir: Path | str) -> None:
        self.dataset_dir = Path(dataset_dir)

    @contextmanager
    def _connect(self, db_filename: str) -> Iterator[sqlite3.Connection]:
        db_path = (self.dataset_dir / db_filename).resolve()
        if not db_path.exists():
            raise FileNotFoundError(f"SQLite database not found: {db_path}")
        uri = f"file:{db_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def get_case_scopes(self, case_id: str) -> List[CaseScope]:
        """Return all scopes belonging to a given case_id."""
        with self._connect("case_scopes.sqlite") as conn:
            rows = conn.execute(
                "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
                (case_id,),
            ).fetchall()
        return [CaseScope(**dict(r)) for r in rows]

    def get_peer_scopes(self) -> List[CaseScope]:
        """Return all peer scopes (where case_id IS NULL)."""
        with self._connect("case_scopes.sqlite") as conn:
            rows = conn.execute(
                "SELECT * FROM case_scopes WHERE case_id IS NULL ORDER BY scope_id"
            ).fetchall()
        return [CaseScope(**dict(r)) for r in rows]

    def get_ads_for_campaign(
        self, campaign_id: str, include_peers: bool = True
    ) -> List[AdRecord]:
        """Return ads associated with campaign_id, optionally including peer ads."""
        with self._connect("ads.sqlite") as conn:
            if include_peers:
                rows = conn.execute(
                    "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
                    (campaign_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM ads WHERE campaign_id = ? AND ad_source = 'campaign' ORDER BY ad_id",
                    (campaign_id,),
                ).fetchall()
        return [AdRecord(**dict(r)) for r in rows]

    def get_ad(self, ad_id: str) -> Optional[AdRecord]:
        """Return a single AdRecord by ad_id, or None if not found."""
        with self._connect("ads.sqlite") as conn:
            row = conn.execute("SELECT * FROM ads WHERE ad_id = ?", (ad_id,)).fetchone()
        return AdRecord(**dict(row)) if row else None

    def get_deliveries(
        self, scope_ids: Iterable[str], as_of: str
    ) -> List[DeliveryRecord]:
        """Return delivery records for scope_ids with delivery_date <= as_of."""
        ids = list(dict.fromkeys(scope_ids))
        if not ids:
            return []
        sql = (
            f"SELECT * FROM delivery_report "
            f"WHERE scope_id IN ({_placeholders(ids)}) AND delivery_date <= ? "
            f"ORDER BY delivery_date, delivery_id"
        )
        with self._connect("delivery_report.sqlite") as conn:
            rows = conn.execute(sql, (*ids, as_of)).fetchall()
        return [DeliveryRecord(**dict(r)) for r in rows]

    def get_latest_outcome_reports(
        self,
        delivery_ids: Iterable[str],
        as_of: str,
        event: Optional[str] = None,
    ) -> List[OutcomeReport]:
        """Return the latest outcome snapshot per (delivery_id, event) reported by as_of."""
        ids = list(dict.fromkeys(delivery_ids))
        if not ids:
            return []
        params: List[str] = [*ids, as_of]
        event_clause = ""
        if event is not None:
            event_clause = " AND event = ?"
            params.append(event)
        sql = (
            f"SELECT * FROM outcome_reports "
            f"WHERE delivery_id IN ({_placeholders(ids)}) "
            f"AND reported_on <= ?{event_clause} "
            f"ORDER BY delivery_id, event, reported_on DESC, report_id DESC"
        )
        with self._connect("outcome_reports.sqlite") as conn:
            rows = conn.execute(sql, params).fetchall()

        latest: Dict[Tuple[str, str], OutcomeReport] = {}
        for r in rows:
            key = (r["delivery_id"], r["event"])
            if key not in latest:
                latest[key] = OutcomeReport(**dict(r))
        return list(latest.values())

    def get_latest_secondary_reports(
        self,
        delivery_ids: Iterable[str],
        as_of: str,
        metric: Optional[str] = None,
    ) -> List[SecondaryReport]:
        """Return the latest secondary report snapshot per (delivery_id, metric) by as_of."""
        ids = list(dict.fromkeys(delivery_ids))
        if not ids:
            return []
        params: List[str] = [*ids, as_of]
        metric_clause = ""
        if metric is not None:
            metric_clause = " AND metric = ?"
            params.append(metric)
        sql = (
            f"SELECT * FROM secondary_reports "
            f"WHERE delivery_id IN ({_placeholders(ids)}) "
            f"AND reported_on <= ?{metric_clause} "
            f"ORDER BY delivery_id, metric, reported_on DESC, report_id DESC"
        )
        with self._connect("secondary_reports.sqlite") as conn:
            rows = conn.execute(sql, params).fetchall()

        latest: Dict[Tuple[str, str], SecondaryReport] = {}
        for r in rows:
            key = (r["delivery_id"], r["metric"])
            if key not in latest:
                latest[key] = SecondaryReport(**dict(r))
        return list(latest.values())

    def get_active_ad_limits(
        self, scope_ids: Iterable[str], as_of: str
    ) -> List[AdLimit]:
        """Return the latest active ad limit per (scope_id, ad_id) where reported_on <= as_of and effective_on <= as_of."""
        ids = list(dict.fromkeys(scope_ids))
        if not ids:
            return []
        sql = (
            f"SELECT * FROM ad_limits "
            f"WHERE scope_id IN ({_placeholders(ids)}) "
            f"AND reported_on <= ? AND effective_on <= ? "
            f"ORDER BY scope_id, ad_id, effective_on DESC, reported_on DESC, limit_id DESC"
        )
        with self._connect("ad_limits.sqlite") as conn:
            rows = conn.execute(sql, (*ids, as_of, as_of)).fetchall()

        latest: Dict[Tuple[str, str], AdLimit] = {}
        for r in rows:
            key = (r["scope_id"], r["ad_id"])
            if key not in latest:
                latest[key] = AdLimit(**dict(r))
        return list(latest.values())

    def get_scheduled_ad_limits(
        self, scope_ids: Iterable[str], as_of: str
    ) -> List[AdLimit]:
        """Return ad limits reported by as_of that take effect after as_of."""
        ids = list(dict.fromkeys(scope_ids))
        if not ids:
            return []
        sql = (
            f"SELECT * FROM ad_limits "
            f"WHERE scope_id IN ({_placeholders(ids)}) "
            f"AND reported_on <= ? AND effective_on > ? "
            f"ORDER BY effective_on, limit_id"
        )
        with self._connect("ad_limits.sqlite") as conn:
            rows = conn.execute(sql, (*ids, as_of, as_of)).fetchall()
        return [AdLimit(**dict(r)) for r in rows]

    def get_ab_tests_for_deliveries(
        self, delivery_ids: Iterable[str], as_of: str
    ) -> List[ABTestArmRecord]:
        """Return A/B test arm records involving delivery_ids reported by as_of."""
        ids = list(dict.fromkeys(delivery_ids))
        if not ids:
            return []
        sql = (
            f"SELECT DISTINCT comparison_id FROM ab_tests "
            f"WHERE delivery_id IN ({_placeholders(ids)}) AND reported_on <= ?"
        )
        with self._connect("ab_tests.sqlite") as conn:
            comp_rows = conn.execute(sql, (*ids, as_of)).fetchall()
            comp_ids = [r["comparison_id"] for r in comp_rows]
            if not comp_ids:
                return []
            full_sql = (
                f"SELECT * FROM ab_tests "
                f"WHERE comparison_id IN ({_placeholders(comp_ids)}) AND reported_on <= ? "
                f"ORDER BY comparison_id, arm_id, delivery_id"
            )
            rows = conn.execute(full_sql, (*comp_ids, as_of)).fetchall()
        return [ABTestArmRecord(**dict(r)) for r in rows]

    def get_video_segment_metrics(
        self, delivery_ids: Iterable[str], as_of: str
    ) -> List[VideoSegmentMetric]:
        """Return video segment metrics for delivery_ids reported by as_of."""
        ids = list(dict.fromkeys(delivery_ids))
        if not ids:
            return []
        sql = (
            f"SELECT * FROM video_segment_metrics "
            f"WHERE delivery_id IN ({_placeholders(ids)}) AND reported_on <= ? "
            f"ORDER BY delivery_id, segment_start_ms, segment_report_id"
        )
        with self._connect("video_segment_metrics.sqlite") as conn:
            rows = conn.execute(sql, (*ids, as_of)).fetchall()
        return [VideoSegmentMetric(**dict(r)) for r in rows]
