"""End-to-end creative & media inspection pipeline with persistent caching."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from code.data.models import AdRecord
from .cache import CreativeCache
from .discovery import discover_media_assets, map_media_to_ads
from .inspector import (
    choose_representative_timestamps,
    extract_video_frames,
    format_timestamp,
    inspect_image,
    inspect_video,
)
from .models import CreativeDescription, CreativeObservation, MediaAsset
from .vision import NullVisionInspector, VisionInspector


@dataclass(frozen=True)
class PipelineRunSummary:
    """Coverage and execution statistics from running CreativePipeline."""

    total_assets: int
    image_count: int
    video_count: int
    cache_hits: int
    newly_processed: int
    failures: int
    mapped_to_ads_count: int
    unmapped_count: int
    vision_completed_count: int
    vision_unavailable_count: int


def _ms_range_label(start_ms: int, end_ms: int) -> str:
    return f"{format_timestamp(start_ms / 1000.0)}–{format_timestamp(end_ms / 1000.0)}"


class CreativePipeline:
    """Reusable creative inspection pipeline for images, videos, segments, and ad copy."""

    def __init__(
        self,
        dataset_dir: Path | str,
        cache_dir: Path | str,
        vision_inspector: Optional[VisionInspector] = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.cache_dir = Path(cache_dir)
        self.frames_dir = self.cache_dir / "frames"
        self.cache = CreativeCache(self.cache_dir / "media_cache.json")
        self.vision = vision_inspector or NullVisionInspector()

    def _load_video_segments_by_ad(self) -> Dict[str, List[Dict]]:
        """Load video_segment_metrics joined with delivery_report.ad_id (read-only)."""
        deliv_db = (self.dataset_dir / "delivery_report.sqlite").resolve()
        seg_db = (self.dataset_dir / "video_segment_metrics.sqlite").resolve()
        if not deliv_db.exists() or not seg_db.exists():
            return {}

        d_conn = sqlite3.connect(f"file:{deliv_db.as_posix()}?mode=ro", uri=True)
        d_conn.row_factory = sqlite3.Row
        s_conn = sqlite3.connect(f"file:{seg_db.as_posix()}?mode=ro", uri=True)
        s_conn.row_factory = sqlite3.Row
        try:
            deliv_to_ad = {
                r["delivery_id"]: r["ad_id"]
                for r in d_conn.execute("SELECT delivery_id, ad_id FROM delivery_report")
            }
            seg_rows = s_conn.execute(
                "SELECT * FROM video_segment_metrics ORDER BY delivery_id, segment_start_ms"
            ).fetchall()
        finally:
            d_conn.close()
            s_conn.close()

        by_ad: Dict[str, List[Dict]] = {}
        for r in seg_rows:
            ad_id = deliv_to_ad.get(r["delivery_id"])
            if ad_id:
                by_ad.setdefault(ad_id, []).append(dict(r))
        return by_ad

    def inspect_asset(
        self,
        asset: MediaAsset,
        linked_ads: List[AdRecord],
        segments_by_ad: Dict[str, List[Dict]],
        force_refresh: bool = False,
    ) -> Tuple[CreativeDescription, bool]:
        """Inspect one media asset, returning (CreativeDescription, cache_hit)."""
        if not force_refresh:
            cached = self.cache.get(asset.media_path, asset.sha256)
            if cached is not None:
                return cached, True

        desc = CreativeDescription(
            media_path=asset.media_path,
            sha256=asset.sha256,
            media_type=asset.media_type,
            ad_variant_ids=[a.ad_id for a in linked_ads],
            campaign_ids=sorted({a.campaign_id for a in linked_ads}),
            brands=sorted({a.brand for a in linked_ads}),
            vision_provider=self.vision.provider_name,
        )

        # Grounded ad copy & CTA observations from ads.sqlite
        for ad in linked_ads:
            if ad.ad_copy:
                desc.observable_facts.append(
                    CreativeObservation(
                        category="ad_copy",
                        fact=f"[{ad.ad_id}] Copy: {ad.ad_copy}",
                        source_ref=f"ads.sqlite:{ad.ad_id}",
                    )
                )
            if ad.cta:
                desc.observable_facts.append(
                    CreativeObservation(
                        category="cta",
                        fact=f"[{ad.ad_id}] CTA: {ad.cta}",
                        source_ref=f"ads.sqlite:{ad.ad_id}",
                    )
                )

        # Media inspection
        src_path = Path(asset.absolute_path)
        frame_paths: List[Path] = []
        try:
            if asset.media_type == "image":
                img_meta = inspect_image(src_path)
                desc.image_metadata = img_meta
                desc.observable_facts.append(
                    CreativeObservation(
                        category="metadata",
                        fact=f"Image {img_meta.width}x{img_meta.height} ({img_meta.format}, mode={img_meta.mode}, aspect={img_meta.aspect_ratio}).",
                        source_ref=asset.media_path,
                    )
                )
                frame_paths = [src_path]
            elif asset.media_type == "video":
                vid_meta = inspect_video(src_path)
                desc.video_metadata = vid_meta
                desc.observable_facts.append(
                    CreativeObservation(
                        category="metadata",
                        fact=(
                            f"Video duration={vid_meta.duration_sec}s, "
                            f"{vid_meta.width}x{vid_meta.height}, fps={vid_meta.fps}, "
                            f"codec={vid_meta.video_codec}, has_audio={vid_meta.has_audio}."
                        ),
                        source_ref=asset.media_path,
                    )
                )

                # Attach video_segment_metrics if available for linked ads
                seg_midpoints: List[float] = []
                for ad in linked_ads:
                    for seg in segments_by_ad.get(ad.ad_id, []):
                        start_ms = seg["segment_start_ms"]
                        end_ms = seg["segment_end_ms"]
                        seg_midpoints.append(((start_ms + end_ms) / 2.0) / 1000.0)
                        ts_label = _ms_range_label(start_ms, end_ms)
                        desc.observable_facts.append(
                            CreativeObservation(
                                category="video_segment",
                                fact=(
                                    f"[{ad.ad_id}/{seg['delivery_id']}] "
                                    f"playbacks {seg['playbacks_at_start']}->{seg['playbacks_at_end']}, "
                                    f"cta_clicks={seg['cta_clicks']} (reported_on={seg['reported_on']})."
                                ),
                                source_ref=f"video_segment_metrics.sqlite:{seg['segment_report_id']}",
                                timestamp_range=ts_label,
                            )
                        )

                timestamps = choose_representative_timestamps(
                    vid_meta.duration_sec,
                    segment_midpoints_sec=seg_midpoints,
                )
                asset_frame_dir = self.frames_dir / asset.sha256[:16]
                extracted = extract_video_frames(
                    src_path, asset_frame_dir, timestamps, asset.media_path
                )
                desc.extracted_frames = extracted
                frame_paths = [Path(f.frame_path) for f in extracted]
        except Exception as exc:
            desc.error = str(exc)
            desc.uncertain_findings.append(f"Media inspection failed: {exc}")

        # Provider-independent vision inspection (graceful fallback if unavailable)
        if frame_paths and desc.error is None:
            context = "; ".join(
                f"{a.brand} ({a.ad_id}): {a.ad_copy or ''}" for a in linked_ads
            )
            vis = self.vision.inspect_images(frame_paths, context_prompt=context)
            desc.vision_provider = vis.provider
            desc.vision_status = vis.status
            desc.vision_raw = vis.raw_response
            if vis.error and not desc.error:
                desc.error = vis.error
            for fact in vis.observable_visual_facts:
                desc.observable_facts.append(
                    CreativeObservation(
                        category="visual",
                        fact=fact,
                        source_ref=asset.media_path,
                    )
                )
            for txt in vis.visible_text:
                desc.observable_facts.append(
                    CreativeObservation(
                        category="visible_text",
                        fact=txt,
                        source_ref=asset.media_path,
                    )
                )
            for cta in vis.cta_elements:
                desc.observable_facts.append(
                    CreativeObservation(
                        category="visual_cta",
                        fact=cta,
                        source_ref=asset.media_path,
                    )
                )
            desc.uncertain_findings.extend(vis.uncertain_findings)
        else:
            desc.vision_status = "unavailable"

        self.cache.put(desc)
        return desc, False

    def inspect_all(
        self, force_refresh: bool = False, save_cache: bool = True
    ) -> Tuple[List[CreativeDescription], PipelineRunSummary]:
        """Discover and inspect all media assets under dataset/media/."""
        assets = discover_media_assets(self.dataset_dir)
        media_to_ads = map_media_to_ads(self.dataset_dir)
        segments_by_ad = self._load_video_segments_by_ad()

        descriptions: List[CreativeDescription] = []
        cache_hits = 0
        newly_processed = 0
        failures = 0
        mapped_count = 0
        unmapped_count = 0
        vision_completed = 0
        vision_unavailable = 0

        for asset in assets:
            linked_ads = media_to_ads.get(asset.media_path, [])
            if linked_ads:
                mapped_count += 1
            else:
                unmapped_count += 1

            desc, hit = self.inspect_asset(
                asset, linked_ads, segments_by_ad, force_refresh=force_refresh
            )
            descriptions.append(desc)
            if hit:
                cache_hits += 1
            else:
                newly_processed += 1
            if desc.error:
                failures += 1
            if desc.vision_status == "completed":
                vision_completed += 1
            else:
                vision_unavailable += 1

        if save_cache:
            self.cache.save()

        summary = PipelineRunSummary(
            total_assets=len(assets),
            image_count=sum(1 for a in assets if a.media_type == "image"),
            video_count=sum(1 for a in assets if a.media_type == "video"),
            cache_hits=cache_hits,
            newly_processed=newly_processed,
            failures=failures,
            mapped_to_ads_count=mapped_count,
            unmapped_count=unmapped_count,
            vision_completed_count=vision_completed,
            vision_unavailable_count=vision_unavailable,
        )
        return descriptions, summary
