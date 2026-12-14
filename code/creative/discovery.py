"""Media asset discovery and mapping to ads.sqlite records."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Dict, List

from code.data.models import AdRecord
from .models import MediaAsset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv"}


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def split_media_paths(raw_media_path: str) -> List[str]:
    """Split newline-separated carousel media paths into normalized relative paths."""
    if not raw_media_path:
        return []
    return [line.strip() for line in raw_media_path.splitlines() if line.strip()]


def discover_media_assets(dataset_dir: Path | str) -> List[MediaAsset]:
    """Discover all image and video files under dataset/media/ with SHA-256 hashes."""
    dataset_root = Path(dataset_dir)
    media_root = dataset_root / "media"
    if not media_root.exists():
        raise FileNotFoundError(f"Media directory not found: {media_root}")

    assets: List[MediaAsset] = []
    for path in sorted(media_root.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext in IMAGE_EXTENSIONS:
            media_type = "image"
        elif ext in VIDEO_EXTENSIONS:
            media_type = "video"
        else:
            continue

        rel_path = path.relative_to(dataset_root).as_posix()
        assets.append(
            MediaAsset(
                media_path=rel_path,
                absolute_path=str(path.resolve()),
                media_type=media_type,
                extension=ext,
                size_bytes=path.stat().st_size,
                sha256=compute_sha256(path),
            )
        )
    return assets


def map_media_to_ads(dataset_dir: Path | str) -> Dict[str, List[AdRecord]]:
    """Map each normalized media_path to the list of AdRecord objects referencing it."""
    ads_db = (Path(dataset_dir) / "ads.sqlite").resolve()
    conn = sqlite3.connect(f"file:{ads_db.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT * FROM ads ORDER BY ad_id").fetchall()
    finally:
        conn.close()

    mapping: Dict[str, List[AdRecord]] = {}
    for row in rows:
        ad = AdRecord(**dict(row))
        for path in split_media_paths(ad.media_path):
            mapping.setdefault(path, []).append(ad)
    return mapping
