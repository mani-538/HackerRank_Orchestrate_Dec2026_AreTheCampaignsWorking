"""CLI entry point for the campaign recommendation agent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from code.agent import (
    CampaignAgent,
    EvidencePackBuilder,
    OllamaLLMProvider,
    validate_output_csv,
    write_output_csv,
)
from code.creative import CreativeCache
from code.data import ReadOnlyDatabase, load_campaign_briefs, load_marketing_requests
from code.data.models import MarketingRequest

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "dataset"
CACHE_FILE = REPO_ROOT / "code" / "creative" / "cache" / "media_cache.json"
TRACES_DIR = REPO_ROOT / "code" / "agent" / "traces"


def select_pilot_cases(samples: List[MarketingRequest]) -> List[MarketingRequest]:
    """Select 5 representative sample cases covering all 3 objectives and both operators."""
    selected: List[MarketingRequest] = []
    seen_ids = set()

    def _pick(predicate) -> None:
        for req in samples:
            if req.case_id not in seen_ids and predicate(req):
                selected.append(req)
                seen_ids.add(req.case_id)
                return

    _pick(lambda r: r.objective == "cost_per_outcome" and r.secondary_operator == "<=")
    _pick(lambda r: r.objective == "cost_per_outcome" and r.secondary_operator == ">=")
    _pick(lambda r: r.objective == "net_value")
    _pick(lambda r: r.objective == "max_confirmed_outcomes")
    _pick(lambda r: r.objective == "cost_per_outcome" and r.secondary_operator == ">=")

    for req in samples:
        if len(selected) >= 5:
            break
        if req.case_id not in seen_ids:
            selected.append(req)
            seen_ids.add(req.case_id)
    return selected


def run_pipeline(
    requests: List[MarketingRequest],
    output_csv: Path,
    model: str = "qwen2.5-coder:3b",
    skip_existing: bool = True,
    max_retries: int = 2,
) -> int:
    """Run the agent on requests and write output_csv if all cases succeed."""
    db = ReadOnlyDatabase(DATASET_DIR)
    briefs = load_campaign_briefs(DATASET_DIR / "campaign_briefs")
    creative_cache = CreativeCache(CACHE_FILE)
    evidence_builder = EvidencePackBuilder(db, briefs, creative_cache)
    llm = OllamaLLMProvider(model=model)

    if not llm.is_available():
        print(
            f"ERROR: LLM provider '{llm.provider_name}' model '{llm.model_name}' is not available.",
            file=sys.stderr,
        )
        return 1

    agent = CampaignAgent(llm, evidence_builder, TRACES_DIR, max_retries=max_retries)

    records: List[Tuple[str, Dict]] = []
    failures: List[str] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_retries = 0

    for idx, req in enumerate(requests, start=1):
        res = agent.run_case(req, skip_existing=skip_existing)
        total_prompt_tokens += res.prompt_tokens
        total_completion_tokens += res.completion_tokens
        if res.attempts > 1:
            total_retries += res.attempts - 1
        if res.status == "ok" and res.output is not None:
            records.append((req.case_id, res.output))
        else:
            failures.append(f"{req.case_id}: {res.error}")

        if idx % 25 == 0 or idx == len(requests):
            if records:
                write_output_csv(output_csv, records)
            print(
                f"[{idx}/{len(requests)}] ok={len(records)} failed={len(failures)} "
                f"tokens={total_prompt_tokens + total_completion_tokens}"
            )

    if records:
        write_output_csv(output_csv, records)

    if failures:
        print(f"WARNING: {len(failures)} case(s) failed:", file=sys.stderr)
        for f in failures[:10]:
            print(f"  - {f}", file=sys.stderr)
        return 2

    ok, csv_errors = validate_output_csv(output_csv, [r.case_id for r in requests])
    if not ok:
        print("CSV validation failed:", csv_errors, file=sys.stderr)
        return 3

    print(
        f"SUCCESS: Wrote {len(records)} rows to {output_csv}. "
        f"Retries={total_retries}, PromptTokens={total_prompt_tokens}, "
        f"CompletionTokens={total_completion_tokens}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run campaign recommendation agent.")
    parser.add_argument("--pilot", action="store_true", help="Run 5 representative sample cases.")
    parser.add_argument("--no-skip", action="store_true", help="Re-run cases even if trace exists.")
    parser.add_argument("--model", default="qwen2.5-coder:3b", help="Ollama model name.")
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "output.csv"),
        help="Path to write output CSV (defaults to repository root output.csv).",
    )
    args = parser.parse_args()

    if args.pilot:
        samples = load_marketing_requests(DATASET_DIR / "sample_marketing_requests.csv")
        reqs = select_pilot_cases(samples)
        pilot_out = REPO_ROOT / "code" / "agent" / "pilot_output.csv"
        return run_pipeline(
            reqs,
            pilot_out,
            model=args.model,
            skip_existing=not args.no_skip,
        )

    scored = load_marketing_requests(DATASET_DIR / "marketing_requests.csv")
    return run_pipeline(
        scored,
        Path(args.output),
        model=args.model,
        skip_existing=not args.no_skip,
    )


if __name__ == "__main__":
    raise SystemExit(main())
