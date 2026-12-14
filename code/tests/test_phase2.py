"""Unit tests for Phase 2 creative & media inspection pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Sequence

from PIL import Image

from code.creative import (
    CreativeCache,
    CreativeDescription,
    CreativePipeline,
    NullVisionInspector,
    VisionAnalysis,
    VisionInspector,
    choose_representative_timestamps,
    discover_media_assets,
    inspect_image,
    map_media_to_ads,
    split_media_paths,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"


class _MockVisionInspector(VisionInspector):
    provider_name = "mock-vision"

    def is_available(self) -> bool:
        return True

    def inspect_images(
        self, image_paths: Sequence[Path], context_prompt: str = ""
    ) -> VisionAnalysis:
        return VisionAnalysis(
            provider=self.provider_name,
            status="completed",
            observable_visual_facts=[f"Observed {len(image_paths)} image(s)."],
            visible_text=["Order ahead"],
            cta_elements=["Install Now"],
        )


class TestCreativeHelpersAndCache(unittest.TestCase):
    """Test path splitting, timestamp selection, cache reuse, and vision fallback."""

    def test_split_media_paths_carousel(self) -> None:
        raw = "media/a/1.jpg\nmedia/a/2.jpg\n"
        self.assertEqual(split_media_paths(raw), ["media/a/1.jpg", "media/a/2.jpg"])
        self.assertEqual(split_media_paths(""), [])

    def test_choose_representative_timestamps(self) -> None:
        ts = choose_representative_timestamps(10.0, segment_midpoints_sec=[3.5], max_frames=5)
        self.assertTrue(all(0.0 <= t <= 10.0 for t in ts))
        self.assertIn(3.5, ts)
        self.assertLessEqual(len(ts), 5)

    def test_image_inspection_and_cache_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_path = tmp_path / "sample.jpg"
            Image.new("RGB", (120, 60), color=(255, 0, 0)).save(img_path)

            meta = inspect_image(img_path)
            self.assertEqual((meta.width, meta.height), (120, 60))
            self.assertEqual(meta.aspect_ratio, 2.0)

            cache_file = tmp_path / "cache.json"
            cache = CreativeCache(cache_file)
            desc = CreativeDescription(
                media_path="media/test/sample.jpg",
                sha256="abc123",
                media_type="image",
                image_metadata=meta,
            )
            cache.put(desc)
            cache.save()

            reloaded = CreativeCache(cache_file)
            hit = reloaded.get("media/test/sample.jpg", "abc123")
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertEqual(hit.image_metadata, meta)
            self.assertIsNone(reloaded.get("media/test/sample.jpg", "different_hash"))

    def test_null_and_mock_vision_inspectors(self) -> None:
        null_vis = NullVisionInspector()
        self.assertFalse(null_vis.is_available())
        res = null_vis.inspect_images([])
        self.assertEqual(res.status, "unavailable")
        self.assertEqual(res.observable_visual_facts, [])

        mock_vis = _MockVisionInspector()
        self.assertTrue(mock_vis.is_available())
        mres = mock_vis.inspect_images([Path("dummy.jpg")])
        self.assertEqual(mres.status, "completed")
        self.assertEqual(mres.visible_text, ["Order ahead"])


class TestCreativeDatasetIntegrationReadOnly(unittest.TestCase):
    """Read-only verification of media discovery and ad mapping on dataset/."""

    def test_all_88_assets_discovered_and_mapped(self) -> None:
        assets = discover_media_assets(DATASET_DIR)
        self.assertEqual(len(assets), 88)
        self.assertEqual(sum(1 for a in assets if a.media_type == "image"), 60)
        self.assertEqual(sum(1 for a in assets if a.media_type == "video"), 28)

        mapping = map_media_to_ads(DATASET_DIR)
        for asset in assets:
            self.assertIn(asset.media_path, mapping, f"Unmapped asset: {asset.media_path}")
            self.assertGreater(len(mapping[asset.media_path]), 0)

    def test_cached_pipeline_reuse(self) -> None:
        cache_dir = REPO_ROOT / "code" / "creative" / "cache"
        if not (cache_dir / "media_cache.json").exists():
            self.skipTest("media_cache.json not populated yet")
        pipe = CreativePipeline(DATASET_DIR, cache_dir)
        descs, summary = pipe.inspect_all(save_cache=False)
        self.assertEqual(summary.total_assets, 88)
        self.assertEqual(summary.cache_hits, 88)
        self.assertEqual(summary.failures, 0)
        self.assertEqual(len(descs), 88)


if __name__ == "__main__":
    unittest.main()
