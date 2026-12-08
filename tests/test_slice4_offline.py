"""Offline unit tests for Slice 4 (OpenCode runner, smart keyframes, Turkish slugs, inline frames)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from youtube_to_md.analyzer import (  # noqa: E402
    AnalysisResult,
    _parse_analysis_tail_json,
    detect_primary_language,
    parse_timestamp_str,
)
from youtube_to_md.formatter import render_video_note, slugify_ascii  # noqa: E402
from youtube_to_md.frames import ExtractedFrame, select_target_keyframes  # noqa: E402
from youtube_to_md.metadata import ChapterInfo  # noqa: E402
from youtube_to_md.opencode_runner import DEFAULT_VLM_MODEL, run_opencode_prompt  # noqa: E402
from youtube_to_md.transcript import TranscriptSegment, VideoData  # noqa: E402


class TestSlice4Offline(unittest.TestCase):
    def test_turkish_slugify_ascii(self) -> None:
        self.assertEqual(
            slugify_ascii("Gemini ile Ajan Ekibi Nasıl Kurulur?", max_len=64),
            "gemini-ile-ajan-ekibi-nasil-kurulur",
        )
        self.assertEqual(slugify_ascii("Çalışma Şekli ve Öğrenme Üzerine"), "calisma-sekli-ve-ogrenme-uzerine")

    def test_smart_chapter_offset_and_even_sampling(self) -> None:
        chapters = [
            ChapterInfo(title=f"Chapter {i}", start_seconds=float(i * 40), end_seconds=float((i + 1) * 40))
            for i in range(20)
        ]
        video = VideoData(
            video_id="chSample001",
            canonical_url="https://www.youtube.com/watch?v=chSample001",
            title="20 Chapters",
            channel="Ch",
            duration_seconds=800.0,
            chapters=chapters,
        )
        selected = select_target_keyframes(video, max_frames=10)
        self.assertEqual(len(selected), 10)
        # First chapter settles +4s past transition start, last chapter near the end
        self.assertEqual(selected[0].timestamp_seconds, 4.0)
        self.assertEqual(selected[-1].caption, "Chapter 19")
        self.assertEqual(selected[-1].timestamp_seconds, 764.0)

    def test_parse_timestamp_str_and_tail_json(self) -> None:
        self.assertEqual(parse_timestamp_str("05:39"), 339.0)
        self.assertEqual(parse_timestamp_str("01:02:03"), 3723.0)
        self.assertEqual(parse_timestamp_str(65), 65.0)

        raw = (
            "### 1. Mimari\n\nAçıklama metni.\n\n"
            "```json\n"
            '{"keyframes": [{"timestamp": "05:39", "caption": "CLI Mimari"}], '
            '"tags": ["Antigravity", "Swarm", "Claude-CLI"]}\n'
            "```"
        )
        md, hints, tags = _parse_analysis_tail_json(raw)
        self.assertEqual(md, "### 1. Mimari\n\nAçıklama metni.")
        self.assertEqual(len(hints), 1)
        self.assertEqual(hints[0].timestamp_seconds, 339.0)
        self.assertEqual(tags, ["antigravity", "swarm", "claude-cli"])

    def test_opencode_runner_security_and_stdin_devnull(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img = tmp_path / "assets" / "demo" / "00_10.png"
            img.parent.mkdir(parents=True, exist_ok=True)
            img.write_bytes(b"png")

            with self.assertRaises(ValueError):
                run_opencode_prompt("hi", model="opencode/free-model", cwd=tmp_path)

            jsonl = "\n".join(
                [
                    json.dumps({"type": "step_start", "part": {}}),
                    json.dumps({"type": "text", "part": {"text": "Parsed frame ok."}}),
                    json.dumps({"type": "step_finish", "part": {"reason": "stop"}}),
                ]
            )
            fake_proc = SimpleNamespace(returncode=0, stdout=jsonl, stderr="")

            with (
                patch("youtube_to_md.opencode_runner.find_opencode_executable", return_value="C:/bin/opencode.exe"),
                patch("youtube_to_md.opencode_runner.subprocess.run", return_value=fake_proc) as mock_run,
            ):
                out = run_opencode_prompt(
                    "Describe image",
                    model=DEFAULT_VLM_MODEL,
                    cwd=tmp_path,
                    files=[img],
                )

            self.assertEqual(out, "Parsed frame ok.")
            call_kwargs = mock_run.call_args.kwargs
            call_argv = mock_run.call_args.args[0]
            self.assertIs(call_kwargs["stdin"], subprocess.DEVNULL)
            self.assertIn("--file", call_argv)
            rel_idx = call_argv.index("--file") + 1
            self.assertEqual(Path(call_argv[rel_idx]), Path("assets/demo/00_10.png"))

    def test_render_inline_frame_dedup_turkish_ui_and_collapsible_transcript(self) -> None:
        video = VideoData(
            video_id="trInline001",
            canonical_url="https://www.youtube.com/watch?v=trInline001",
            title="Ajan Ekibi Nasıl Kurulur?",
            channel="Avenox",
            duration_seconds=90.0,
            segments=[
                TranscriptSegment(0.0, 5.0, "Merhaba arkadaşlar bugün ajan ekibi kuruyoruz."),
                TranscriptSegment(15.0, 5.0, "İkinci bölümde swarm yapısını inceliyoruz."),
            ],
            source_kind="youtube-transcript-api",
        )
        self.assertEqual(detect_primary_language(video), "tr")

        analysis = AnalysisResult(
            markdown_body="### 1. Yöntemler\n\n![00:10 - Yol Haritası](assets/trInline001/00_10.png)\n\nDetaylar.",
            model_used="nvidia/nvidia/nemotron-3-ultra-550b-a55b",
            semantic_tags=["antigravity", "swarm", "orchestrator"],
        )
        frames = [
            ExtractedFrame(10.0, "Yol Haritası", "assets/trInline001/00_10.png"),
            ExtractedFrame(30.0, "Ekran", "assets/trInline001/00_30.png"),
        ]
        md = render_video_note(
            video,
            mode="visual-code",
            analysis=analysis,
            frames=frames,
            vault_preset="obsidian",
            ui_language="tr",
            include_full_transcript=True,
        )
        self.assertIn("## Ana Temalar", md)
        self.assertIn("[[antigravity]], [[swarm]], [[orchestrator]]", md)
        self.assertIn("## Görsel ve Teknik Analiz", md)
        self.assertIn("## Önemli Görsel Kareler", md)
        # 00_10.png was inline so should appear once, not duplicated under bottom gallery
        self.assertEqual(md.count("assets/trInline001/00_10.png"), 1)
        self.assertIn("assets/trInline001/00_30.png", md)
        self.assertIn("## Tam Zaman Damgalı Transkript", md)
        self.assertIn("<details>", md)
        self.assertIn("Merhaba arkadaşlar bugün ajan ekibi kuruyoruz.", md)


if __name__ == "__main__":
    unittest.main()
