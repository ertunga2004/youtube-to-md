"""Offline unit tests for Slice 3 features (vault preset, Map-Reduce, download fallback)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from youtube_to_md.analyzer import (  # noqa: E402
    AnalysisResult,
    analyze_video_with_gemini,
    synthesize_videos_with_gemini,
)
from youtube_to_md.formatter import render_video_note, write_note_atomic  # noqa: E402
from youtube_to_md.transcript import TranscriptSegment, VideoData  # noqa: E402


class TestSlice3Offline(unittest.TestCase):
    def test_bilig_vault_preset_and_atomic_write(self) -> None:
        video = VideoData(
            video_id="biligVid001",
            canonical_url="https://www.youtube.com/watch?v=biligVid001",
            title="Knowledge Systems",
            channel="Bilig Lab",
            duration_seconds=120.0,
            segments=[
                TranscriptSegment(5.0, 4.0, "Knowledge graphs connect ideas cleanly."),
                TranscriptSegment(15.0, 4.0, "Knowledge notes need clear sources."),
            ],
            source_kind="youtube-transcript-api",
        )
        md = render_video_note(video, mode="knowledge", vault_preset="bilig")
        self.assertIn('kind: "source"', md)
        self.assertIn('source_type: "youtube"', md)
        self.assertIn("tags: [youtube, knowledge", md)
        self.assertIn("[[knowledge]]", md)

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "sub" / "note.md"
            write_note_atomic(dest, md)
            self.assertTrue(dest.exists())
            self.assertFalse(dest.with_name(".note.md.tmp").exists())
            self.assertEqual(dest.read_text(encoding="utf-8"), md)

    def test_map_reduce_synthesis_for_more_than_10_videos(self) -> None:
        videos = [
            VideoData(
                video_id=f"vid{i:08d}",
                canonical_url=f"https://www.youtube.com/watch?v=vid{i:08d}",
                title=f"Video {i}",
                channel="Ch",
                duration_seconds=60.0,
                segments=[TranscriptSegment(0.0, 5.0, f"Topic {i} content.")],
            )
            for i in range(12)
        ]
        analyses = {
            v.video_id: AnalysisResult(markdown_body=f"Summary of {v.title}", model_used="gemini-4-hydrogen")
            for v in videos
        }

        fake_client = MagicMock()
        fake_client.interactions.create.side_effect = [
            SimpleNamespace(output_text="Batch 1 mapped summary"),
            SimpleNamespace(output_text="Batch 2 mapped summary"),
            SimpleNamespace(output_text="Final reduced synthesis"),
        ]
        fake_genai = SimpleNamespace(Client=MagicMock(return_value=fake_client))

        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}),
            patch.dict(sys.modules, {"google": SimpleNamespace(genai=fake_genai), "google.genai": fake_genai}),
        ):
            result = synthesize_videos_with_gemini(videos, analyses)

        self.assertEqual(result, "Final reduced synthesis")
        # 2 map calls (8 + 4) + 1 reduce call = 3 total calls
        self.assertEqual(fake_client.interactions.create.call_count, 3)

    def test_download_fallback_on_public_url_failure(self) -> None:
        video = VideoData(
            video_id="privVid0001",
            canonical_url="https://www.youtube.com/watch?v=privVid0001",
            title="Unlisted Talk",
            channel="Private Channel",
            duration_seconds=90.0,
            segments=[TranscriptSegment(0.0, 5.0, "Unlisted segment.")],
        )
        fake_client = MagicMock()
        fake_client.interactions.create.side_effect = RuntimeError("Video URL not accessible")
        fake_genai = SimpleNamespace(Client=MagicMock(return_value=fake_client))

        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}),
            patch.dict(sys.modules, {"google": SimpleNamespace(genai=fake_genai), "google.genai": fake_genai}),
            patch(
                "youtube_to_md.analyzer._analyze_via_file_upload",
                return_value="Fallback file analysis\n```json\n{\"keyframes\": []}\n```",
            ) as mock_fb,
        ):
            res = analyze_video_with_gemini(video, mode="knowledge", download_fallback=True)

        self.assertIsNotNone(res)
        self.assertEqual(res.markdown_body, "Fallback file analysis")
        mock_fb.assert_called_once()


if __name__ == "__main__":
    unittest.main()
