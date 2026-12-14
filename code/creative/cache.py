"""Persistent JSON cache for creative descriptions keyed by (media_path, sha256)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

from .models import CreativeDescription


class CreativeCache:
    """Persistent file-backed cache keyed by media_path and file SHA-256."""

    def __init__(self, cache_file: Path | str) -> None:
        self.cache_file = Path(cache_file)
        self._entries: Dict[str, Dict] = {}
        self._load()

    @staticmethod
    def _make_key(media_path: str, sha256: str) -> str:
        return f"{media_path}::{sha256}"

    def _load(self) -> None:
        if not self.cache_file.exists():
            self._entries = {}
            return
        try:
            data = json.loads(self.cache_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._entries = data
        except (json.JSONDecodeError, OSError):
            self._entries = {}

    def get(self, media_path: str, sha256: str) -> Optional[CreativeDescription]:
        """Return cached CreativeDescription if present and hash matches."""
        key = self._make_key(media_path, sha256)
        raw = self._entries.get(key)
        if raw is None:
            return None
        return CreativeDescription.from_dict(raw)

    def put(self, description: CreativeDescription) -> None:
        """Store or update a CreativeDescription in memory."""
        key = self._make_key(description.media_path, description.sha256)
        self._entries[key] = description.to_dict()

    def save(self) -> None:
        """Persist cache to disk using UTF-8 JSON."""
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache_file.write_text(
            json.dumps(self._entries, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def __len__(self) -> int:
        return len(self._entries)
