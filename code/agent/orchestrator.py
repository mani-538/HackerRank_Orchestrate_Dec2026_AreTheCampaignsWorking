"""Agent orchestration loop with retry-on-validation-error and per-case trace logging."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from code.data.models import MarketingRequest
from .evidence import EvidencePack, EvidencePackBuilder
from .llm import LLMProvider
from .prompts import build_messages
from .validator import parse_and_validate_response


@dataclass(frozen=True)
class CaseRunResult:
    """Outcome of running the agent on a single MarketingRequest."""

    case_id: str
    status: str  # "ok" | "failed"
    output: Optional[Dict[str, Any]]
    attempts: int
    prompt_tokens: int
    completion_tokens: int
    latency_sec: float
    validation_errors: List[str]
    error: Optional[str] = None


class CampaignAgent:
    """Orchestrates evidence retrieval, LLM reasoning, validation, retries, and tracing."""

    def __init__(
        self,
        llm: LLMProvider,
        evidence_builder: EvidencePackBuilder,
        traces_dir: Path | str,
        max_retries: int = 2,
    ) -> None:
        self.llm = llm
        self.evidence_builder = evidence_builder
        self.traces_dir = Path(traces_dir)
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries

    def _trace_path(self, case_id: str) -> Path:
        return self.traces_dir / f"{case_id}.json"

    def run_case(
        self, request: MarketingRequest, skip_existing: bool = True
    ) -> CaseRunResult:
        """Run the agent for one case, returning CaseRunResult and writing a trace file."""
        trace_file = self._trace_path(request.case_id)
        if skip_existing and trace_file.exists():
            try:
                cached = json.loads(trace_file.read_text(encoding="utf-8"))
                if cached.get("status") == "ok" and cached.get("final_output"):
                    return CaseRunResult(
                        case_id=request.case_id,
                        status="ok",
                        output=cached["final_output"],
                        attempts=len(cached.get("attempts", [])),
                        prompt_tokens=sum(a.get("prompt_tokens", 0) for a in cached.get("attempts", [])),
                        completion_tokens=sum(a.get("completion_tokens", 0) for a in cached.get("attempts", [])),
                        latency_sec=round(sum(a.get("latency_sec", 0.0) for a in cached.get("attempts", [])), 3),
                        validation_errors=[],
                    )
            except (json.JSONDecodeError, OSError):
                pass

        if not self.llm.is_available():
            raise RuntimeError(
                f"LLM provider '{self.llm.provider_name}' ({self.llm.model_name}) is unavailable."
            )

        evidence_pack: EvidencePack = self.evidence_builder.build(request)
        attempt_logs: List[Dict[str, Any]] = []
        total_prompt = 0
        total_completion = 0
        total_latency = 0.0
        last_errors: List[str] = []
        last_raw: Optional[str] = None
        final_output: Optional[Dict[str, Any]] = None
        fatal_error: Optional[str] = None

        for attempt in range(1, self.max_retries + 2):
            messages = build_messages(
                evidence_pack,
                validation_errors=last_errors if last_errors else None,
                previous_response=last_raw,
            )
            try:
                resp = self.llm.generate_json(messages)
            except Exception as exc:
                fatal_error = str(exc)
                attempt_logs.append(
                    {
                        "attempt": attempt,
                        "error": fatal_error,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "latency_sec": 0.0,
                        "validation_errors": [],
                    }
                )
                break

            total_prompt += resp.prompt_tokens
            total_completion += resp.completion_tokens
            total_latency += resp.latency_sec
            last_raw = resp.content

            val = parse_and_validate_response(resp.content, evidence_pack)
            attempt_logs.append(
                {
                    "attempt": attempt,
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "latency_sec": resp.latency_sec,
                    "raw_response": resp.content,
                    "is_valid": val.is_valid,
                    "validation_errors": list(val.errors),
                }
            )
            if val.is_valid and val.parsed is not None:
                final_output = val.parsed
                last_errors = []
                break
            last_errors = list(val.errors)

        status = "ok" if final_output is not None else "failed"
        trace_payload = {
            "case_id": request.case_id,
            "campaign_id": request.campaign_id,
            "as_of": request.as_of,
            "status": status,
            "provider": self.llm.provider_name,
            "model": self.llm.model_name,
            "evidence_source_ids": sorted(evidence_pack.valid_source_ids),
            "attempts": attempt_logs,
            "final_output": final_output,
            "error": fatal_error or ("; ".join(last_errors) if last_errors else None),
        }
        trace_file.write_text(
            json.dumps(trace_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        return CaseRunResult(
            case_id=request.case_id,
            status=status,
            output=final_output,
            attempts=len(attempt_logs),
            prompt_tokens=total_prompt,
            completion_tokens=total_completion,
            latency_sec=round(total_latency, 3),
            validation_errors=last_errors,
            error=trace_payload["error"],
        )
