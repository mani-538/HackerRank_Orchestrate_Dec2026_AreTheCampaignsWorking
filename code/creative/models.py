"""Typed models for creative media discovery, metadata, frames, and descriptions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class MediaAsset:
    """A discovered local media asset and its SHA-256 hash."""

    media_path: str  # Relative to dataset/ (e.g., "media/starbucks/...")
    absolute_path: str
    media_type: str  # "image" | "video"
    extension: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class ImageMetadata:
    """Technical metadata extracted from an image file via Pillow."""

    width: int
    height: int
    format: Optional[str]
    mode: str
    aspect_ratio: float


@dataclass(frozen=True)
class VideoMetadata:
    """Technical metadata extracted from a video file via ffprobe."""

    duration_sec: float
    width: int
    height: int
    fps: Optional[float]
    video_codec: Optional[str]
    has_audio: bool
    audio_codec: Optional[str]


@dataclass(frozen=True)
class ExtractedFrame:
    """A representative frame extracted from a video via ffmpeg."""

    timestamp_sec: float
    timestamp_label: str  # e.g. "00:03"
    frame_path: str
    source_video_path: str


@dataclass(frozen=True)
class CreativeObservation:
    """A single grounded observation with source reference and timestamp."""

    category: str  # e.g. "metadata", "ad_copy", "cta", "video_segment", "visual"
    fact: str
    source_ref: str
    timestamp_range: Optional[str] = None
    confidence: str = "observed"  # "observed" | "inferred" | "uncertain"


@dataclass
class CreativeDescription:
    """Structured, cached creative inspection record for one media asset."""

    media_path: str
    sha256: str
    media_type: str
    ad_variant_ids: List[str] = field(default_factory=list)
    campaign_ids: List[str] = field(default_factory=list)
    brands: List[str] = field(default_factory=list)
    image_metadata: Optional[ImageMetadata] = None
    video_metadata: Optional[VideoMetadata] = None
    extracted_frames: List[ExtractedFrame] = field(default_factory=list)
    observable_facts: List[CreativeObservation] = field(default_factory=list)
    interpretations: List[CreativeObservation] = field(default_factory=list)
    uncertain_findings: List[str] = field(default_factory=list)
    vision_provider: str = "none"
    vision_status: str = "unavailable"  # "completed" | "unavailable" | "failed"
    vision_raw: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CreativeDescription":
        """Deserialize from a cached dictionary."""
        img = (
            ImageMetadata(**data["image_metadata"])
            if data.get("image_metadata")
            else None
        )
        vid = (
            VideoMetadata(**data["video_metadata"])
            if data.get("video_metadata")
            else None
        )
        frames = [ExtractedFrame(**f) for f in data.get("extracted_frames", [])]
        obs = [CreativeObservation(**o) for o in data.get("observable_facts", [])]
        interp = [CreativeObservation(**o) for o in data.get("interpretations", [])]
        return cls(
            media_path=data["media_path"],
            sha256=data["sha256"],
            media_type=data["media_type"],
            ad_variant_ids=list(data.get("ad_variant_ids", [])),
            campaign_ids=list(data.get("campaign_ids", [])),
            brands=list(data.get("brands", [])),
            image_metadata=img,
            video_metadata=vid,
            extracted_frames=frames,
            observable_facts=obs,
            interpretations=interp,
            uncertain_findings=list(data.get("uncertain_findings", [])),
            vision_provider=data.get("vision_provider", "none"),
            vision_status=data.get("vision_status", "unavailable"),
            vision_raw=data.get("vision_raw"),
            error=data.get("error"),
        )
