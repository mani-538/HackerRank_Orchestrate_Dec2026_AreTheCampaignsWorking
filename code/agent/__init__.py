"""Agentic campaign recommendation system."""

from .csv_writer import OUTPUT_COLUMNS, validate_output_csv, write_output_csv
from .evidence import CandidateOption, EvidencePack, EvidencePackBuilder
from .llm import LLMProvider, LLMResponse, OllamaLLMProvider
from .orchestrator import CampaignAgent, CaseRunResult
from .prompts import SYSTEM_PROMPT, build_messages
from .validator import ValidationResult, extract_json_object, parse_and_validate_response

__all__ = [
    "CampaignAgent",
    "CandidateOption",
    "CaseRunResult",
    "EvidencePack",
    "EvidencePackBuilder",
    "LLMProvider",
    "LLMResponse",
    "OUTPUT_COLUMNS",
    "OllamaLLMProvider",
    "SYSTEM_PROMPT",
    "ValidationResult",
    "build_messages",
    "extract_json_object",
    "parse_and_validate_response",
    "validate_output_csv",
    "write_output_csv",
]
