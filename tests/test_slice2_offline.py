"""Offline unit tests for Slice 2 modules (metadata, cache, fallbacks, frames, formatter)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from youtube_to_md.analyzer import AnalysisResult, KeyframeHint, _parse_keyframes_block  # noqa: E402
from youtube_to_md.cache import LocalCache  # noqa: E402
from youtube_to_md.formatter import render_cross_video_note, render_video_note  # noqa: E402
from youtube_to_md.frames import ExtractedFrame, select_target_keyframes  # noqa: E402
from youtube_to_md.metadata import ChapterInfo, VideoMetadata, parse_yt_dlp_metadata  # noqa: E402
from youtube_to_md.transcript import (  # noqa: E402
    TranscriptFetchError,
    TranscriptSegment,
    VideoData,
    fetch_transcript_with_fallback,
)
from youtube_to_md.urls import is_playlist_url  # noqa: E402


class TestSlice2Offline(unittest.TestCase):
    def test_playlist_url_detection(self) -> None:
        self.assertTrue(is_playlist_url("https://www.youtube.com/playlist?list=PL1234567890"))
        self.assertTrue(is_playlist_url("https://www.youtube.com/watch?list=PL1234567890"))
        self.assertFalse(is_playlist_url("https://www.youtube.com/watch?v=aircAruvnKk&list=PL123"))
        self.assertFalse(is_playlist_url("aircAruvnKk"))

    def test_metadata_parse_and_cache_roundtrip(self) -> None:
        raw_payload = {
            "title": "Deep Learning Intro",
            "channel": "3Blue1Brown",
            "duration": 1152,
            "upload_date": "20171005",
            "chapters": [
                {"title": "Intro", "start_time": 0, "end_time": 60},
                {"title": "Neurons", "start_time": 60, "end_time": 240},
            ],
        }
        meta = parse_yt_dlp_metadata("aircAruvnKk", raw_payload)
        self.assertEqual(meta.title, "Deep Learning Intro")
        self.assertEqual(meta.channel, "3Blue1Brown")
        self.assertEqual(len(meta.chapters), 2)

        with tempfile.TemporaryDirectory() as tmp:
            cache = LocalCache(Path(tmp), enabled=True)
            cache.set_json("aircAruvnKk", "metadata", meta)
            loaded = cache.get_json("aircAruvnKk", "metadata")
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["title"], "Deep Learning Intro")

    def test_transcript_fallback_chain_to_whisper(self) -> None:
        meta = VideoMetadata(
            video_id="vidFallback1",
            title="Audio Only Talk",
            channel="Test Channel",
            duration_seconds=120.0,
        )
        whisper_segs = [TranscriptSegment(0.0, 5.0, "Hello from whisper audio.")]
        with tempfile.TemporaryDirectory() as tmp:
            cache = LocalCache(Path(tmp), enabled=True)
            with (
                patch(
                    "youtube_to_md.transcript.fetch_live_transcript",
                    side_effect=TranscriptFetchError("no captions"),
                ),
                patch(
                    "youtube_to_md.transcript.fetch_via_markitdown",
                    side_effect=TranscriptFetchError("markitdown unavailable"),
                ),
                patch(
                    "youtube_to_md.audio_transcribe.fetch_audio_transcript",
                    return_value=(whisper_segs, "faster-whisper:small"),
                ),
            ):
                video = fetch_transcript_with_fallback(
                    "vidFallback1",
                    "https://www.youtube.com/watch?v=vidFallback1",
                    metadata=meta,
                    backend="auto",
                    cache=cache,
                )
            self.assertEqual(video.source_kind, "faster-whisper:small")
            self.assertEqual(video.title, "Audio Only Talk")
            self.assertEqual(len(video.segments), 1)
            # Second call should hit cache without invoking backends
            cached_video = fetch_transcript_with_fallback(
                "vidFallback1",
                "https://www.youtube.com/watch?v=vidFallback1",
                metadata=meta,
                backend="auto",
                cache=cache,
            )
            self.assertEqual(cached_video.segments[0].text, "Hello from whisper audio.")

    def test_parse_keyframes_and_render_visual_note(self) -> None:
        raw_llm = (
            "### Architecture\n\n```python\nprint('hello')\n```\n\n"
            "```json\n"
            '{"keyframes": [{"timestamp_seconds": 75, "caption": "Code demo"}]}\n'
            "```"
        )
        body, hints = _parse_keyframes_block(raw_llm)
        self.assertIn("print('hello')", body)
        self.assertNotIn('"keyframes"', body)
        self.assertEqual(len(hints), 1)
        self.assertEqual(hints[0].timestamp_seconds, 75.0)

        video = VideoData(
            video_id="vidVisual01",
            canonical_url="https://www.youtube.com/watch?v=vidVisual01",
            title="Visual Code Demo",
            channel="Dev Channel",
            duration_seconds=300.0,
            segments=[TranscriptSegment(10.0, 5.0, "Let's inspect the code.")],
            source_kind="markitdown",
            chapters=[ChapterInfo("Setup", 0.0, 60.0)],
        )
        targets = select_target_keyframes(video, hints=hints)
        self.assertEqual(targets[0].caption, "Code demo")

        analysis = AnalysisResult(markdown_body=body, keyframes=hints, model_used="gemini-4-hydrogen")
        frames = [ExtractedFrame(75.0, "Code demo", "assets/vidVisual01/01_15.png")]
        md = render_video_note(video, mode="visual-code", analysis=analysis, frames=frames)
        self.assertIn('llm_model: "gemini-4-hydrogen"', md)
        self.assertIn("## Chapters", md)
        self.assertIn("## Visual & Code Analysis", md)
        self.assertIn("![01:15 - Code demo](assets/vidVisual01/01_15.png)", md)

        cross = render_cross_video_note(
            [video],
            [],
            {"vidVisual01": Path("vidVisual01-visual-code-demo.md")},
            gemini_synthesis="Unified synthesis paragraph.",
        )
        self.assertIn("## Semantic Cross-Video Synthesis", cross)
        self.assertIn("Unified synthesis paragraph.", cross)


if __name__ == "__main__":
    unittest.main()
