"""Provider-independent vision inspection interface with graceful fallback."""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


@dataclass(frozen=True)
class VisionAnalysis:
    """Structured output returned by a VisionInspector provider."""

    provider: str
    status: str  # "completed" | "unavailable" | "failed"
    observable_visual_facts: List[str] = field(default_factory=list)
    visible_text: List[str] = field(default_factory=list)
    cta_elements: List[str] = field(default_factory=list)
    uncertain_findings: List[str] = field(default_factory=list)
    raw_response: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class VisionInspector(ABC):
    """Abstract provider-independent interface for inspecting images/frames."""

    provider_name: str = "base"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the vision backend is ready to process images."""

    @abstractmethod
    def inspect_images(
        self,
        image_paths: Sequence[Path],
        context_prompt: str = "",
    ) -> VisionAnalysis:
        """Inspect one or more images/frames and return grounded visual observations."""


class NullVisionInspector(VisionInspector):
    """Graceful fallback when no local or remote vision model is configured."""

    provider_name = "none"

    def is_available(self) -> bool:
        return False

    def inspect_images(
        self,
        image_paths: Sequence[Path],
        context_prompt: str = "",
    ) -> VisionAnalysis:
        return VisionAnalysis(
            provider=self.provider_name,
            status="unavailable",
            uncertain_findings=[
                "No vision model configured; visual content of image/video frames was not inspected."
            ],
        )


class OllamaVisionInspector(VisionInspector):
    """Local Ollama vision-model inspector using /api/generate (stdlib urllib only)."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        timeout_sec: int = 60,
    ) -> None:
        self.model = model
        self.provider_name = f"ollama:{model}"
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec

    def is_available(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=3) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = {m.get("name", "") for m in data.get("models", [])}
            return self.model in models or f"{self.model}:latest" in models
        except (urllib.error.URLError, OSError, json.JSONDecodeError):
            return False

    def inspect_images(
        self,
        image_paths: Sequence[Path],
        context_prompt: str = "",
    ) -> VisionAnalysis:
        if not self.is_available():
            return VisionAnalysis(
                provider=self.provider_name,
                status="unavailable",
                uncertain_findings=[
                    f"Ollama model '{self.model}' is not available locally."
                ],
            )

        encoded_images: List[str] = []
        for p in image_paths:
            encoded_images.append(base64.b64encode(p.read_bytes()).decode("ascii"))

        prompt = (
            "Inspect only what is directly visible in the image(s). "
            "Return strict JSON with keys: observable_visual_facts (list[str]), "
            "visible_text (list[str]), cta_elements (list[str]), uncertain_findings (list[str]). "
            "Never invent elements that are not clearly visible.\n"
            f"Context: {context_prompt}"
        )
        payload = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "images": encoded_images,
                "stream": False,
                "format": "json",
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            parsed = json.loads(body.get("response", "{}"))
            return VisionAnalysis(
                provider=self.provider_name,
                status="completed",
                observable_visual_facts=list(parsed.get("observable_visual_facts", [])),
                visible_text=list(parsed.get("visible_text", [])),
                cta_elements=list(parsed.get("cta_elements", [])),
                uncertain_findings=list(parsed.get("uncertain_findings", [])),
                raw_response=parsed,
            )
        except Exception as exc:
            return VisionAnalysis(
                provider=self.provider_name,
                status="failed",
                error=str(exc),
                uncertain_findings=[f"Vision inspection failed: {exc}"],
            )
