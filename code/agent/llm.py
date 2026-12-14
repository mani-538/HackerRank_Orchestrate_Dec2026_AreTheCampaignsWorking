"""LLM provider interface and Ollama implementation."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response from an LLM provider."""

    content: str
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    latency_sec: float
    raw: Optional[Dict[str, Any]] = None


class LLMProvider(ABC):
    """Replaceable abstract interface for chat/JSON LLM providers."""

    provider_name: str = "base"
    model_name: str = "unknown"

    @abstractmethod
    def is_available(self) -> bool:
        """Check whether the provider and model are reachable."""

    @abstractmethod
    def generate_json(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 768,
    ) -> LLMResponse:
        """Send chat messages and return an LLMResponse expected to contain JSON."""


class OllamaLLMProvider(LLMProvider):
    """Local Ollama provider using /api/chat (stdlib urllib only)."""

    def __init__(
        self,
        model: str = "qwen2.5-coder:3b",
        base_url: str = "http://localhost:11434",
        timeout_sec: int = 300,
        num_ctx: int = 6144,
        keep_alive: str = "30m",
    ) -> None:
        self.model_name = model
        self.provider_name = "ollama"
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive

    def is_available(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = {m.get("name", "") for m in data.get("models", [])}
            return self.model_name in models or f"{self.model_name}:latest" in models
        except (urllib.error.URLError, OSError, json.JSONDecodeError):
            return False

    def generate_json(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 768,
    ) -> LLMResponse:
        payload = json.dumps(
            {
                "model": self.model_name,
                "messages": messages,
                "stream": False,
                "format": "json",
                "keep_alive": self.keep_alive,
                "options": {
                    "temperature": temperature,
                    "num_ctx": self.num_ctx,
                    "num_predict": max_tokens,
                },
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Ollama request failed: {exc}") from exc
        latency = round(time.perf_counter() - t0, 3)

        content = body.get("message", {}).get("content", "")
        return LLMResponse(
            content=content,
            model=body.get("model", self.model_name),
            provider=self.provider_name,
            prompt_tokens=int(body.get("prompt_eval_count") or 0),
            completion_tokens=int(body.get("eval_count") or 0),
            latency_sec=latency,
            raw=body,
        )
