"""Unit tests for Phase 3 agentic recommendation, validation, orchestration, and CSV output."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

from code.agent import (
    OUTPUT_COLUMNS,
    CampaignAgent,
    EvidencePackBuilder,
    LLMProvider,
    LLMResponse,
    extract_json_object,
    parse_and_validate_response,
    validate_output_csv,
    write_output_csv,
)
from code.creative import CreativeCache
from code.data import ReadOnlyDatabase, load_campaign_briefs, load_marketing_requests
from code.data.models import MarketingRequest

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"


class _MockLLMProvider(LLMProvider):
    """Deterministic mock LLM returning queued JSON responses for unit tests."""

    provider_name = "mock"
    model_name = "mock-model"

    def __init__(self, responses: List[str], available: bool = True) -> None:
        self._responses = list(responses)
        self._available = available
        self.calls = 0

    def is_available(self) -> bool:
        return self._available

    def generate_json(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 768,
    ) -> LLMResponse:
        self.calls += 1
        content = self._responses.pop(0) if self._responses else "{}"
        return LLMResponse(
            content=content,
            model=self.model_name,
            provider=self.provider_name,
            prompt_tokens=100,
            completion_tokens=50,
            latency_sec=0.01,
        )


class TestAgentParsingAndValidation(unittest.TestCase):
    """Test JSON parsing, malformed handling, constraint checks, and evidence refs."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.db = ReadOnlyDatabase(DATASET_DIR)
        cls.briefs = load_campaign_briefs(DATASET_DIR / "campaign_briefs")
        cls.cache = CreativeCache(REPO_ROOT / "code" / "creative" / "cache" / "media_cache.json")
        cls.builder = EvidencePackBuilder(cls.db, cls.briefs, cls.cache)
        cls.samples = {
            r.case_id: r
            for r in load_marketing_requests(DATASET_DIR / "sample_marketing_requests.csv")
        }

    def test_extract_json_with_fences_and_malformed(self) -> None:
        fenced = "```json\n{\"allocations\": []}\n```"
        self.assertEqual(extract_json_object(fenced), {"allocations": []})
        with self.assertRaises(json.JSONDecodeError):
            extract_json_object("not valid json at all")

    def test_valid_response_and_deterministic_decision_metrics(self) -> None:
        req = self.samples["case_01"]
        pack = self.builder.build(req)
        valid_payload = json.dumps(
            {
                "allocations": [
                    {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55},
                    {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110},
                ],
                "unallocated_budget_usd": 15,
                "creative_recommendations": [],
                "comparisons": [],
                "evidence_refs": [{"source_id": "case_01", "detail": "Budget $180"}],
                "rationale": "Allocate within limits.",
            }
        )
        res = parse_and_validate_response(valid_payload, pack)
        self.assertTrue(res.is_valid, res.errors)
        assert res.parsed is not None
        self.assertIn("decision_metrics", res.parsed)
        self.assertGreater(len(res.parsed["decision_metrics"]), 0)

    def test_rejects_secondary_violation_budget_mismatch_and_bad_source(self) -> None:
        req = self.samples["case_01"]
        pack = self.builder.build(req)
        # ad_13 in scope_110 has 12% > 10% uninstall rate
        bad_payload = json.dumps(
            {
                "allocations": [
                    {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55}
                ],
                "unallocated_budget_usd": 0,  # wrong, should be 125
                "creative_recommendations": [],
                "comparisons": [],
                "evidence_refs": [{"source_id": "nonexistent_id", "detail": "bad"}],
                "rationale": "Invalid test.",
            }
        )
        res = parse_and_validate_response(bad_payload, pack)
        self.assertFalse(res.is_valid)
        joined = " ".join(res.errors)
        self.assertIn("violates secondary metric", joined)
        self.assertIn("reconcile", joined)
        self.assertIn("not a valid source ID", joined)

    def test_all_three_objectives_and_both_operators_in_evidence_pack(self) -> None:
        # cost_per_outcome + <= (case_01), >= (case_11), net_value (case_12), max_confirmed_outcomes (case_03)
        for cid in ("case_01", "case_03", "case_11", "case_12"):
            pack = self.builder.build(self.samples[cid])
            prompt_dict = pack.to_prompt_dict()
            self.assertIn("allocatable_candidates", prompt_dict)
            self.assertIn("excluded_candidates", prompt_dict)

    def test_orchestrator_retry_and_unavailable_llm(self) -> None:
        req = self.samples["case_01"]
        bad = "not json"
        good = json.dumps(
            {
                "allocations": [],
                "unallocated_budget_usd": req.budget_usd,
                "creative_recommendations": [],
                "comparisons": [],
                "evidence_refs": [{"source_id": "case_01", "detail": "hold"}],
                "rationale": "Hold budget pending review.",
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            mock_llm = _MockLLMProvider([bad, good])
            agent = CampaignAgent(mock_llm, self.builder, Path(tmp), max_retries=2)
            res = agent.run_case(req, skip_existing=False)
            self.assertEqual(res.status, "ok")
            self.assertEqual(res.attempts, 2)
            self.assertTrue((Path(tmp) / "case_01.json").exists())

            down_llm = _MockLLMProvider([], available=False)
            down_agent = CampaignAgent(down_llm, self.builder, Path(tmp))
            with self.assertRaises(RuntimeError):
                down_agent.run_case(req, skip_existing=False)

    def test_csv_writer_and_validator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "output.csv"
            payload = {
                "allocations": [],
                "unallocated_budget_usd": 100,
                "decision_metrics": [],
                "creative_recommendations": [],
                "comparisons": [],
                "evidence_refs": [{"source_id": "case_01", "detail": "test"}],
                "rationale": "Test rationale.",
            }
            write_output_csv(out_csv, [("case_01", payload)])
            ok, errs = validate_output_csv(out_csv, ["case_01"])
            self.assertTrue(ok, errs)
            ok_missing, _ = validate_output_csv(out_csv, ["case_01", "case_02"])
            self.assertFalse(ok_missing)
            header = out_csv.read_text(encoding="utf-8").splitlines()[0].split(",")
            self.assertEqual(header, OUTPUT_COLUMNS)


if __name__ == "__main__":
    unittest.main()
