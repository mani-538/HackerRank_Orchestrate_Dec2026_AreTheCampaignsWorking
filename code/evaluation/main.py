"""Deterministic full-run evaluator and token/cost usage report generator."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from code.agent.csv_writer import JSON_COLUMNS, OUTPUT_COLUMNS
from code.agent.evidence import EvidencePackBuilder
from code.creative import CreativeCache
from code.data import ReadOnlyDatabase, load_campaign_briefs, load_marketing_requests
from code.metrics.constraints import AllocationProposal, validate_allocations

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"
CACHE_FILE = REPO_ROOT / "code" / "creative" / "cache" / "media_cache.json"
TRACES_DIR = REPO_ROOT / "code" / "agent" / "traces"
EVAL_MD = REPO_ROOT / "code" / "evaluation" / "evaluation.md"
USAGE_MD = REPO_ROOT / "code" / "evaluation" / "usage_report.md"


def evaluate_run(
    requests_csv: Path,
    output_csv: Path,
    traces_dir: Path,
    eval_md_path: Path,
    usage_md_path: Path,
) -> Tuple[int, int, int]:
    """Evaluate output.csv and traces across Evidence, Reasoning, and Decision axes.

    Returns (passed_count, failed_count, missing_count).
    """
    requests = load_marketing_requests(requests_csv)
    db = ReadOnlyDatabase(DATASET_DIR)
    briefs = load_campaign_briefs(DATASET_DIR / "campaign_briefs")
    creative_cache = CreativeCache(CACHE_FILE)
    builder = EvidencePackBuilder(db, briefs, creative_cache)

    rows_by_id: Dict[str, Dict[str, str]] = {}
    if output_csv.exists():
        with output_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows_by_id[row["case_id"]] = row

    verdicts: List[Dict[str, Any]] = []
    passed = 0
    failed = 0
    missing = 0

    # Usage tracking per (provider, model)
    usage: Dict[Tuple[str, str], Dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cases": 0}
    )

    for req in requests:
        trace_file = traces_dir / f"{req.case_id}.json"
        trace_data: Dict[str, Any] = {}
        if trace_file.exists():
            try:
                trace_data = json.loads(trace_file.read_text(encoding="utf-8"))
                key = (
                    trace_data.get("provider", "unknown"),
                    trace_data.get("model", "unknown"),
                )
                usage[key]["cases"] += 1
                for att in trace_data.get("attempts", []):
                    usage[key]["calls"] += 1
                    usage[key]["prompt_tokens"] += int(att.get("prompt_tokens") or 0)
                    usage[key]["completion_tokens"] += int(att.get("completion_tokens") or 0)
            except (json.JSONDecodeError, OSError):
                trace_data = {}

        row = rows_by_id.get(req.case_id)
        if row is None:
            missing += 1
            verdicts.append(
                {
                    "case_id": req.case_id,
                    "verdict": "MISSING",
                    "evidence": "FAIL",
                    "reasoning": "FAIL",
                    "decision": "FAIL",
                    "reason": trace_data.get("error") or "No row in output.csv.",
                }
            )
            continue

        pack = builder.build(req)
        ev_errs: List[str] = []
        re_errs: List[str] = []
        de_errs: List[str] = []

        # Parse JSON columns
        parsed_cols: Dict[str, Any] = {}
        for col in JSON_COLUMNS:
            try:
                val = json.loads(row[col])
                if not isinstance(val, list):
                    re_errs.append(f"{col} is not a JSON array")
                parsed_cols[col] = val
            except Exception as exc:
                re_errs.append(f"{col} invalid JSON: {exc}")
                parsed_cols[col] = []

        # Evidence checks
        if not trace_data:
            ev_errs.append("Missing agent trace file")
        refs = parsed_cols.get("evidence_refs_json", [])
        if (pack.candidates or pack.ab_tests) and len(refs) == 0:
            ev_errs.append("Empty evidence_refs_json")
        for ref in refs:
            sid = ref.get("source_id") if isinstance(ref, dict) else None
            if sid not in pack.valid_source_ids:
                ev_errs.append(f"Invalid source_id '{sid}'")

        # Reasoning checks
        for comp in parsed_cols.get("comparisons_json", []):
            if not isinstance(comp, dict) or comp.get("status") not in ("analyzed", "proposed"):
                re_errs.append("Invalid comparison status")

        # Decision checks
        proposals: List[AllocationProposal] = []
        for alloc in parsed_cols.get("allocations_json", []):
            try:
                ad_id = alloc["ad_variant_id"]
                scope_id = alloc["scope"]["scope_id"]
                amt = float(alloc["allocation_usd"])
                proposals.append(AllocationProposal(ad_id, scope_id, amt))
                cand = pack.candidates_by_pair.get((scope_id, ad_id))
                if cand is not None:
                    if cand.secondary.meets_limit is False:
                        de_errs.append(
                            f"Secondary violation on ({ad_id}, {scope_id}): {cand.secondary.value}% vs {cand.secondary.operator} {cand.secondary.limit}%"
                        )
                    elif (
                        cand.secondary.status == "pending"
                        and cand.secondary.arrives_before_deadline is False
                    ):
                        de_errs.append(
                            f"Pending secondary settles after deadline on ({ad_id}, {scope_id})"
                        )
            except Exception as exc:
                de_errs.append(f"Malformed allocation entry: {exc}")

        cv = validate_allocations(
            req,
            proposals,
            pack.scopes_by_id,
            pack.limits_by_pair,
            pack.unit_costs_by_pair,
        )
        de_errs.extend(cv.violations)
        try:
            unalloc_reported = round(float(row["unallocated_budget_usd"]), 2)
            if abs(unalloc_reported - cv.unallocated_budget_usd) > 0.01:
                de_errs.append(
                    f"unallocated mismatch ({unalloc_reported} vs {cv.unallocated_budget_usd})"
                )
        except ValueError:
            de_errs.append(f"Invalid unallocated_budget_usd: {row['unallocated_budget_usd']}")

        ev_ok = len(ev_errs) == 0
        re_ok = len(re_errs) == 0
        de_ok = len(de_errs) == 0
        if ev_ok and re_ok and de_ok:
            passed += 1
            verdict = "PASS"
            reason = "All evidence, reasoning, and decision checks passed."
        else:
            failed += 1
            verdict = "FAIL"
            reason = "; ".join(ev_errs + re_errs + de_errs)

        verdicts.append(
            {
                "case_id": req.case_id,
                "verdict": verdict,
                "evidence": "PASS" if ev_ok else "FAIL",
                "reasoning": "PASS" if re_ok else "FAIL",
                "decision": "PASS" if de_ok else "FAIL",
                "reason": reason,
            }
        )

    # Write evaluation.md
    eval_md_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Evaluation Report — HackerRank Orchestrate December 2026",
        "",
        f"- **Total Scored Requests**: {len(requests)}",
        f"- **PASS**: {passed}",
        f"- **FAIL**: {failed}",
        f"- **MISSING**: {missing}",
        "",
        "| case_id | verdict | evidence | reasoning | decision | reason |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for v in verdicts:
        safe_reason = str(v["reason"]).replace("|", "/").replace("\n", " ")
        lines.append(
            f"| {v['case_id']} | {v['verdict']} | {v['evidence']} | {v['reasoning']} | {v['decision']} | {safe_reason} |"
        )
    eval_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    # Write usage_report.md
    total_calls = sum(u["calls"] for u in usage.values())
    total_pt = sum(u["prompt_tokens"] for u in usage.values())
    total_ct = sum(u["completion_tokens"] for u in usage.values())
    total_tok = total_pt + total_ct
    denom = max(1, len(requests))

    u_lines = [
        "# Token Usage and Cost Report",
        "",
        f"- **Total Requests in Evaluation**: {len(requests)}",
        f"- **Total Model Calls**: {total_calls}",
        f"- **Total Input (Prompt) Tokens**: {total_pt}",
        f"- **Total Output (Completion) Tokens**: {total_ct}",
        f"- **Total Tokens**: {total_tok}",
        f"- **Average Tokens / Request**: {total_tok / denom:.2f}",
        "- **Estimated Total Cost (USD)**: $0.00 (local Ollama runtime)",
        "- **Estimated Cost / Request (USD)**: $0.00",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Cases | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for (provider, model), stats in sorted(usage.items()):
        mtok = stats["prompt_tokens"] + stats["completion_tokens"]
        u_lines.append(
            f"| {provider} | {model} | {stats['cases']} | {stats['calls']} | {stats['prompt_tokens']} | {stats['completion_tokens']} | {mtok} | $0.00 |"
        )
    usage_md_path.write_text("\n".join(u_lines) + "\n", encoding="utf-8", newline="\n")
    return passed, failed, missing


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate agent outputs and traces.")
    parser.add_argument("--requests", default=str(DATASET_DIR / "marketing_requests.csv"))
    parser.add_argument("--output", default=str(REPO_ROOT / "output.csv"))
    parser.add_argument("--traces", default=str(TRACES_DIR))
    parser.add_argument("--eval-md", default=str(EVAL_MD))
    parser.add_argument("--usage-md", default=str(USAGE_MD))
    args = parser.parse_args()

    passed, failed, missing = evaluate_run(
        Path(args.requests),
        Path(args.output),
        Path(args.traces),
        Path(args.eval_md),
        Path(args.usage_md),
    )
    print(f"EVALUATION: PASS={passed} FAIL={failed} MISSING={missing}")
    return 0 if (failed == 0 and missing == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
