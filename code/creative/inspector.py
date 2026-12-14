"""Image and video metadata inspection and FFmpeg frame extraction."""

from __future__ import annotations

import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import List, Optional, Sequence

from PIL import Image

from .models import ExtractedFrame, ImageMetadata, VideoMetadata


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS."""
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def inspect_image(image_path: Path | str) -> ImageMetadata:
    """Extract width, height, format, mode, and aspect ratio using Pillow."""
    path = Path(image_path)
    with Image.open(path) as img:
        width, height = img.size
        aspect = round(width / height, 4) if height > 0 else 0.0
        return ImageMetadata(
            width=width,
            height=height,
            format=img.format,
            mode=img.mode,
            aspect_ratio=aspect,
        )


def _parse_fps(raw_fps: str) -> Optional[float]:
    if not raw_fps or raw_fps == "0/0":
        return None
    try:
        return round(float(Fraction(raw_fps)), 2)
    except (ValueError, ZeroDivisionError):
        return None


def inspect_video(video_path: Path | str) -> VideoMetadata:
    """Extract duration, resolution, fps, and codecs using ffprobe."""
    if shutil.which("ffprobe") is None:
        raise RuntimeError("ffprobe executable not found on PATH.")

    path = Path(video_path)
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout)

    streams = info.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video_stream is None:
        raise ValueError(f"No video stream found in {path}")

    duration_raw = (
        info.get("format", {}).get("duration")
        or video_stream.get("duration")
        or 0.0
    )
    duration = round(float(duration_raw), 2)
    width = int(video_stream.get("width", 0))
    height = int(video_stream.get("height", 0))
    fps = _parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate", ""))

    return VideoMetadata(
        duration_sec=duration,
        width=width,
        height=height,
        fps=fps,
        video_codec=video_stream.get("codec_name"),
        has_audio=audio_stream is not None,
        audio_codec=audio_stream.get("codec_name") if audio_stream else None,
    )


def choose_representative_timestamps(
    duration_sec: float,
    segment_midpoints_sec: Optional[Sequence[float]] = None,
    max_frames: int = 5,
) -> List[float]:
    """Select sorted, deduplicated timestamps within [0, duration_sec]."""
    if duration_sec <= 0:
        return [0.0]

    candidates: List[float] = []
    if segment_midpoints_sec:
        candidates.extend(
            round(max(0.0, min(t, max(0.0, duration_sec - 0.1))), 2)
            for t in segment_midpoints_sec
        )

    # Always include opening, middle, and late anchors
    anchors = [
        min(0.5, duration_sec * 0.1),
        duration_sec * 0.5,
        max(0.0, duration_sec - 0.5),
    ]
    candidates.extend(round(t, 2) for t in anchors)

    deduped: List[float] = []
    for t in sorted(candidates):
        if not deduped or abs(t - deduped[-1]) >= 0.75:
            deduped.append(t)
    return deduped[:max_frames]


def extract_video_frames(
    video_path: Path | str,
    output_dir: Path | str,
    timestamps_sec: Sequence[float],
    source_video_relpath: str,
) -> List[ExtractedFrame]:
    """Extract representative JPG frames at specified timestamps using ffmpeg."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg executable not found on PATH.")

    src = Path(video_path)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    frames: List[ExtractedFrame] = []
    for idx, ts in enumerate(timestamps_sec):
        frame_file = out_root / f"frame_{idx:02d}_{int(round(ts * 1000))}ms.jpg"
        if not frame_file.exists():
            cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                f"{ts:.3f}",
                "-i",
                str(src),
                "-frames:v",
                "1",
                "-q:v",
                "3",
                str(frame_file),
            ]
            subprocess.run(cmd, capture_output=True, text=True, check=True)
        if frame_file.exists():
            frames.append(
                ExtractedFrame(
                    timestamp_sec=ts,
                    timestamp_label=format_timestamp(ts),
                    frame_path=str(frame_file.resolve()),
                    source_video_path=source_video_relpath,
                )
            )
    return frames
