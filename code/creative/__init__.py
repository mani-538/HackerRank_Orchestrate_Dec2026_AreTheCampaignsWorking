"""Creative and multimodal media inspection pipeline."""

from .cache import CreativeCache
from .discovery import discover_media_assets, map_media_to_ads, split_media_paths
from .inspector import (
    choose_representative_timestamps,
    extract_video_frames,
    format_timestamp,
    inspect_image,
    inspect_video,
)
from .models import (
    CreativeDescription,
    CreativeObservation,
    ExtractedFrame,
    ImageMetadata,
    MediaAsset,
    VideoMetadata,
)
from .pipeline import CreativePipeline, PipelineRunSummary
from .vision import (
    NullVisionInspector,
    OllamaVisionInspector,
    VisionAnalysis,
    VisionInspector,
)

__all__ = [
    "CreativeCache",
    "CreativeDescription",
    "CreativeObservation",
    "CreativePipeline",
    "ExtractedFrame",
    "ImageMetadata",
    "MediaAsset",
    "NullVisionInspector",
    "OllamaVisionInspector",
    "PipelineRunSummary",
    "VideoMetadata",
    "VisionAnalysis",
    "VisionInspector",
    "choose_representative_timestamps",
    "discover_media_assets",
    "extract_video_frames",
    "format_timestamp",
    "inspect_image",
    "inspect_video",
    "map_media_to_ads",
    "split_media_paths",
]
