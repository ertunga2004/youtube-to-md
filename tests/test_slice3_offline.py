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

    def test_dotenv_loader_does_not_override_existing_env(self) -> None:
        from youtube_to_md.cli import _load_dotenv_if_present

        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text('YT2MD_TEST_A="from_file"\nYT2MD_TEST_B=from_file\n', encoding="utf-8")
            with (
                patch("youtube_to_md.cli.Path.cwd", return_value=Path(tmp)),
                patch.dict(os.environ, {"YT2MD_TEST_A": "already_set"}, clear=False),
            ):
                os.environ.pop("YT2MD_TEST_B", None)
                _load_dotenv_if_present()
                self.assertEqual(os.environ.get("YT2MD_TEST_A"), "already_set")
                self.assertEqual(os.environ.get("YT2MD_TEST_B"), "from_file")
                os.environ.pop("YT2MD_TEST_B", None)

    def test_frames_fast_stream_seek_skips_full_download(self) -> None:
        from youtube_to_md.frames import ExtractedFrame, extract_video_frames

        video = VideoData(
            video_id="streamVid01",
            canonical_url="https://www.youtube.com/watch?v=streamVid01",
            title="Stream Seek Test",
            channel="Dev",
            duration_seconds=120.0,
        )
        fake_frame = ExtractedFrame(15.0, "Key moment", "assets/streamVid01/00_15.png")
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch("youtube_to_md.frames.shutil.which", return_value="ffmpeg"),
                patch("youtube_to_md.frames._find_yt_dlp_cmd", return_value=["yt-dlp"]),
                patch("youtube_to_md.frames._resolve_stream_url", return_value="https://example.com/stream.mp4"),
                patch("youtube_to_md.frames._extract_from_input", return_value=[fake_frame]) as mock_ext,
                patch("youtube_to_md.frames.subprocess.run") as mock_subproc,
            ):
                frames = extract_video_frames(video, Path(tmp))

        self.assertEqual(len(frames), 1)
        mock_ext.assert_called_once()
        mock_subproc.assert_not_called()

    def test_turkish_filler_stopwords_excluded_and_extract_playlist_url(self) -> None:
        from youtube_to_md.formatter import extract_keywords
        from youtube_to_md.urls import extract_playlist_url

        self.assertEqual(
            extract_playlist_url("https://www.youtube.com/watch?v=PXbg6xw652A&list=PLALRQSLvgHLQ"),
            "https://www.youtube.com/playlist?list=PLALRQSLvgHLQ",
        )
        self.assertIsNone(extract_playlist_url("https://www.youtube.com/watch?v=FLSmKg4qhlA"))

        video = VideoData(
            video_id="trStop00001",
            canonical_url="https://www.youtube.com/watch?v=trStop00001",
            title="Türkçe Stopword Testi",
            channel="Avenox",
            duration_seconds=60.0,
            segments=[
                TranscriptSegment(0.0, 5.0, "Yani bu şekilde gemini ajan mimarisi çok temiz."),
                TranscriptSegment(5.0, 5.0, "Şimdi burada sadece yani gemini ajan diyoruz."),
            ],
        )
        kws = extract_keywords([video], top_n=4)
        self.assertIn("gemini", kws)
        self.assertIn("ajan", kws)
        self.assertNotIn("şekilde", kws)
        self.assertNotIn("yani", kws)


if __name__ == "__main__":
    unittest.main()
