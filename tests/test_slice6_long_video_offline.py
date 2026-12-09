"""Offline unit tests for Slice 6 (long-video prompt file transport, chunk synthesis, scaling max-frames, TR stopwords)."""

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
    _renumber_markdown_subsections,
    _split_segments_into_chunks,
    analyze_video_with_opencode,
)
from youtube_to_md.cache import LocalCache  # noqa: E402
from youtube_to_md.cli import main  # noqa: E402
from youtube_to_md.formatter import render_cross_video_note  # noqa: E402
from youtube_to_md.frames import ExtractedFrame  # noqa: E402
from youtube_to_md.metadata import ChapterInfo, VideoMetadata  # noqa: E402
from youtube_to_md.opencode_runner import (  # noqa: E402
    _MAX_CLI_PROMPT_CHARS,
    DEFAULT_SYNTH_MODEL,
    DEFAULT_VLM_MODEL,
    run_opencode_prompt,
)
from youtube_to_md.transcript import TranscriptSegment, VideoData  # noqa: E402


def _ok_opencode_jsonl(text: str) -> str:
    return "\n".join(
        [
            json.dumps({"type": "step_start", "part": {}}),
            json.dumps({"type": "text", "part": {"text": text}}),
            json.dumps({"type": "step_finish", "part": {"reason": "stop"}}),
        ]
    )


class TestSlice6PromptFileTransport(unittest.TestCase):
    def test_short_prompt_stays_inline_without_temp_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            short_prompt = "x" * _MAX_CLI_PROMPT_CHARS
            ok_proc = SimpleNamespace(returncode=0, stdout=_ok_opencode_jsonl("ok"), stderr="")

            with (
                patch("youtube_to_md.opencode_runner.find_opencode_executable", return_value="C:/bin/opencode.exe"),
                patch("youtube_to_md.opencode_runner.subprocess.run", return_value=ok_proc) as mock_run,
            ):
                out = run_opencode_prompt(short_prompt, model=DEFAULT_SYNTH_MODEL, cwd=cwd)

            self.assertEqual(out, "ok")
            argv = mock_run.call_args.args[0]
            self.assertEqual(argv[-1], short_prompt)
            self.assertNotIn("--file", argv)
            self.assertEqual(list(cwd.glob(".yt2md_prompt_*.md")), [])

    def test_long_prompt_uses_file_and_cleans_up_on_success_and_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            long_prompt = "Context line\n" * 900  # > 8000 chars
            self.assertGreater(len(long_prompt), _MAX_CLI_PROMPT_CHARS)
            observed_files: list[tuple[str, str]] = []

            def _fake_success(argv, **kwargs):
                self.assertIs(kwargs["stdin"], subprocess.DEVNULL)
                idx = argv.index("--file") + 1
                fname = argv[idx]
                self.assertTrue(fname.startswith(".yt2md_prompt_"))
                p = cwd / fname
                self.assertTrue(p.is_file())
                observed_files.append((fname, p.read_text(encoding="utf-8")))
                return SimpleNamespace(returncode=0, stdout=_ok_opencode_jsonl("Long OK"), stderr="")

            with (
                patch("youtube_to_md.opencode_runner.find_opencode_executable", return_value="C:/bin/opencode.exe"),
                patch("youtube_to_md.opencode_runner.subprocess.run", side_effect=_fake_success) as mock_run,
            ):
                out = run_opencode_prompt(long_prompt, model=DEFAULT_SYNTH_MODEL, cwd=cwd)

            self.assertEqual(out, "Long OK")
            argv = mock_run.call_args.args[0]
            self.assertIn("attached prompt file", argv[-1])
            self.assertLess(len(argv[-1]), 300)
            self.assertEqual(observed_files[0][1], long_prompt)
            # Cleanup verified on success
            self.assertEqual(list(cwd.glob(".yt2md_prompt_*.md")), [])

            # Verify cleanup ALSO happens on non-retryable / exhausted TimeoutExpired
            def _fake_timeout(argv, **kwargs):
                idx = argv.index("--file") + 1
                self.assertTrue((cwd / argv[idx]).is_file())
                raise subprocess.TimeoutExpired(cmd=argv, timeout=10)

            with (
                patch("youtube_to_md.opencode_runner.find_opencode_executable", return_value="C:/bin/opencode.exe"),
                patch("youtube_to_md.opencode_runner.time.sleep"),
                patch("youtube_to_md.opencode_runner.subprocess.run", side_effect=_fake_timeout),
            ):
                with self.assertRaises(subprocess.TimeoutExpired):
                    run_opencode_prompt(long_prompt, model=DEFAULT_SYNTH_MODEL, cwd=cwd, max_retries=1)

            self.assertEqual(list(cwd.glob(".yt2md_prompt_*.md")), [])


class TestSlice6LongVideoChunking(unittest.TestCase):
    def test_split_segments_preserves_tail_and_aligns_chapters(self) -> None:
        chapters = [
            ChapterInfo("Ch1", 0.0, 100.0),
            ChapterInfo("Ch2", 100.0, 200.0),
            ChapterInfo("Ch3", 200.0, 300.0),
        ]
        # Each segment ~48 chars; budget=300 -> 60% = 180 chars (~4 segs)
        segs = [
            TranscriptSegment(float(i * 25), 20.0, f"Segment {i:02d} technical discussion words here.")
            for i in range(12)  # Ch1: 0,25,50,75; Ch2: 100,125,150,175; Ch3: 200,225,250,275
        ]
        video = VideoData(
            video_id="chunkSplit1",
            canonical_url="https://www.youtube.com/watch?v=chunkSplit1",
            title="Long Video",
            channel="Ch",
            duration_seconds=300.0,
            segments=segs,
            chapters=chapters,
        )
        chunks = _split_segments_into_chunks(video, max_chunk_chars=300)
        self.assertEqual(len(chunks), 3)
        # Aligned cleanly at chapter starts 0, 100, 200 and preserves final segment 11
        self.assertEqual(chunks[0][0], 0.0)
        self.assertEqual(chunks[1][0], 100.0)
        self.assertEqual(chunks[2][0], 200.0)
        all_reconstructed = [s for _, _, part in chunks for s in part]
        self.assertEqual(all_reconstructed, segs)

    def test_renumber_markdown_subsections_skips_fenced_code_blocks(self) -> None:
        c1 = (
            "### 1. İlk Bölüm\n\nMetin.\n\n"
            "```markdown\n"
            "### 99. Kod Bloğu İçi Başlık\n"
            "```\n\n"
            "### 2. İkinci Bölüm\n\nDevam."
        )
        c2 = (
            "### 1. Üçüncü Bölüm\n\n"
            "~~~text\n"
            "### 42. Tilde Bloğu İçi\n"
            "~~~\n\n"
            "### 2. Son Bölüm"
        )
        stitched = _renumber_markdown_subsections([c1, c2])
        self.assertIn("### 1. İlk Bölüm", stitched)
        self.assertIn("### 2. İkinci Bölüm", stitched)
        self.assertIn("### 3. Üçüncü Bölüm", stitched)
        self.assertIn("### 4. Son Bölüm", stitched)
        self.assertIn("### 99. Kod Bloğu İçi Başlık", stitched)
        self.assertIn("### 42. Tilde Bloğu İçi", stitched)

    def test_chunked_synthesis_partitions_frames_caches_and_isolates_failure(self) -> None:
        segs = [
            TranscriptSegment(float(i * 10), 9.0, f"Konu {i:03d} hakkında uzun teknik açıklama içeriği.")
            for i in range(60)  # ~3600 chars total
        ]
        chapters = [
            ChapterInfo("Giriş", 0.0, 200.0),
            ChapterInfo("Orta", 200.0, 400.0),
            ChapterInfo("Final", 400.0, 600.0),
        ]
        video = VideoData(
            video_id="longChunk01",
            canonical_url="https://www.youtube.com/watch?v=longChunk01",
            title="Uzun Video",
            channel="Avenox",
            duration_seconds=600.0,
            segments=segs,
            chapters=chapters,
        )
        frames = [
            ExtractedFrame(20.0, "Giriş Kare", "assets/longChunk01/00_20.png"),
            ExtractedFrame(220.0, "Orta Kare", "assets/longChunk01/03_40.png"),
            ExtractedFrame(450.0, "Final Kare", "assets/longChunk01/07_30.png"),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            for f in frames:
                p = out_dir / f.relative_path
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"png")
            cache = LocalCache(out_dir / ".cache", enabled=True)

            chunk_prompts: list[str] = []

            def _fake_opencode(prompt: str, model: str, cwd: Path, files=None, timeout=600, **kwargs):
                if model == DEFAULT_VLM_MODEL and files:
                    return "\n".join(
                        f"- `{f.relative_path}` | STATUS: INFORMATIVE\n  - Note for {f.relative_path}"
                        for f in frames
                        if (out_dir / f.relative_path) in files
                    )
                if "Part 2/" in prompt:
                    raise RuntimeError("Simulated Part 2 outage")
                chunk_prompts.append(prompt)
                if "Part 1/" in prompt:
                    return "### 1. Giriş Analizi\n\n![00:20 - Giriş](assets/longChunk01/00_20.png)\n```json\n{\"tags\": [\"giris\", \"ortak\"]}\n```"
                return "### 1. Final Analizi\n\n![07:30 - Final](assets/longChunk01/07_30.png)\n```json\n{\"tags\": [\"final\", \"ortak\"]}\n```"

            with (
                patch("youtube_to_md.analyzer.is_opencode_available", return_value=True),
                patch("youtube_to_md.analyzer.run_opencode_prompt", side_effect=_fake_opencode),
            ):
                res = analyze_video_with_opencode(
                    video,
                    frames,
                    out_dir,
                    mode="visual-code",
                    cache=cache,
                    output_language="tr",
                    vlm_workers=1,
                    progress=False,
                    chunk_threshold_chars=1500,
                    chunk_target_chars=1300,
                )

            self.assertIsNotNone(res)
            # Chunk 1 and Chunk 3 received ONLY their own frames
            p1 = next(p for p in chunk_prompts if "Part 1/" in p)
            p3 = next(p for p in chunk_prompts if "Part 3/" in p)
            self.assertIn("assets/longChunk01/00_20.png", p1)
            self.assertNotIn("assets/longChunk01/07_30.png", p1)
            self.assertIn("assets/longChunk01/07_30.png", p3)
            self.assertNotIn("assets/longChunk01/00_20.png", p3)

            # Surviving chunks + fallback for failed chunk 2 stitched and renumbered 1..3
            self.assertIn("### 1. Giriş Analizi", res.markdown_body)
            self.assertIn("### 2. [Bölüm özeti alınamadı:", res.markdown_body)
            self.assertIn("### 3. Final Analizi", res.markdown_body)
            self.assertEqual(res.semantic_tags, ["giris", "ortak", "final"])

            # Chunk caches persisted under opencode_chunk_*
            chunk_cache_files = list((out_dir / ".cache" / "longChunk01").glob("opencode_chunk_*.json"))
            self.assertEqual(len(chunk_cache_files), 2)

            # Full-video cache hit on re-run
            with (
                patch("youtube_to_md.analyzer.is_opencode_available", return_value=True),
                patch("youtube_to_md.analyzer.run_opencode_prompt") as mock_hit,
            ):
                res2 = analyze_video_with_opencode(
                    video,
                    frames,
                    out_dir,
                    mode="visual-code",
                    cache=cache,
                    output_language="tr",
                    progress=False,
                    chunk_threshold_chars=1500,
                    chunk_target_chars=1300,
                )
            mock_hit.assert_not_called()
            self.assertEqual(res2.markdown_body, res.markdown_body)

    def test_tx_fingerprint_detects_tail_edits_over_250_segments(self) -> None:
        base_segs = [
            TranscriptSegment(float(i * 5), 4.0, f"Ortak segment {i:03d}")
            for i in range(280)
        ]
        edited_segs = list(base_segs)
        edited_segs[-1] = TranscriptSegment(279 * 5.0, 4.0, "Tamamen değiştirilmiş son segment")

        v1 = VideoData("tailFp00001", "https://www.youtube.com/watch?v=tailFp00001", "T", "C", 1400.0, base_segs)
        v2 = VideoData("tailFp00001", "https://www.youtube.com/watch?v=tailFp00001", "T", "C", 1400.0, edited_segs)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cache = LocalCache(out_dir / ".cache", enabled=True)
            calls = 0

            def _fake_synth(prompt, model, cwd, **kwargs):
                nonlocal calls
                calls += 1
                return f"### 1. Sentez {calls}\n\n```json\n{{\"tags\": [\"t\"]}}\n```"

            with (
                patch("youtube_to_md.analyzer.is_opencode_available", return_value=True),
                patch("youtube_to_md.analyzer.run_opencode_prompt", side_effect=_fake_synth),
            ):
                r1 = analyze_video_with_opencode(v1, [], out_dir, cache=cache, output_language="tr", progress=False)
                r2 = analyze_video_with_opencode(v2, [], out_dir, cache=cache, output_language="tr", progress=False)

            self.assertEqual(calls, 2)
            self.assertNotEqual(r1.markdown_body, r2.markdown_body)


class TestSlice6CliMaxFramesAndStopwords(unittest.TestCase):
    def test_auto_max_frames_scales_for_long_and_unchaptered_videos(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            recorded: dict[str, int] = {}

            def _fake_meta(vid, url, cache=None, sponsorblock_categories=()):
                if vid == "longCh25001":
                    chs = [ChapterInfo(f"C{i}", float(i * 80), float((i + 1) * 80)) for i in range(25)]
                    return VideoMetadata(vid, "Long 25Ch", "Ch", 2000.0, chapters=chs)
                if vid == "shortCh2501":
                    chs = [ChapterInfo(f"C{i}", float(i * 40), float((i + 1) * 40)) for i in range(25)]
                    return VideoMetadata(vid, "Short 25Ch", "Ch", 1000.0, chapters=chs)
                # Unchaptered 45-min video -> 2700 // 180 = 15 frames
                return VideoMetadata(vid, "Unchaptered Long", "Ch", 2700.0, chapters=[])

            def _fake_tx(vid, url, metadata=None, **kwargs):
                return VideoData(
                    vid,
                    url,
                    metadata.title,
                    metadata.channel,
                    metadata.duration_seconds,
                    segments=[TranscriptSegment(0.0, 5.0, "Video content")],
                    chapters=metadata.chapters,
                )

            def _fake_extract(video, out_dir, hints=None, max_frames=10, **kwargs):
                recorded[video.video_id] = max_frames
                return []

            with (
                patch("youtube_to_md.cli.fetch_video_metadata", side_effect=_fake_meta),
                patch("youtube_to_md.cli.fetch_transcript_with_fallback", side_effect=_fake_tx),
                patch("youtube_to_md.cli.extract_video_frames", side_effect=_fake_extract),
                patch("youtube_to_md.cli.is_opencode_available", return_value=False),
                patch("youtube_to_md.cli.is_gemini_available", return_value=False),
            ):
                rc = main(
                    [
                        "longCh25001",
                        "shortCh2501",
                        "unchLong001",
                        "--mode",
                        "visual-code",
                        "--llm-provider",
                        "none",
                        "--workers",
                        "1",
                        "--no-cache",
                        "--out-dir",
                        str(out_dir),
                    ]
                )

            self.assertEqual(rc, 0)
            self.assertEqual(recorded["longCh25001"], 20)
            self.assertEqual(recorded["shortCh2501"], 16)
            self.assertEqual(recorded["unchLong001"], 15)

    def test_cross_video_shared_topics_exclude_turkish_filler(self) -> None:
        v1 = VideoData(
            "trFill00001",
            "https://www.youtube.com/watch?v=trFill00001",
            "Video 1",
            "Ch",
            60.0,
            segments=[TranscriptSegment(5.0, 5.0, "Bakın aldım artık aynı mimari kubernetes üzerinde çalışıyor.")],
        )
        v2 = VideoData(
            "trFill00002",
            "https://www.youtube.com/watch?v=trFill00002",
            "Video 2",
            "Ch",
            60.0,
            segments=[TranscriptSegment(10.0, 5.0, "Bakın aldım artık aynı kubernetes kümesi burada.")],
        )
        cross_md = render_cross_video_note(
            [v1, v2],
            failures=[],
            note_paths={
                v1.video_id: Path("v1.md"),
                v2.video_id: Path("v2.md"),
            },
        )
        shared_section = cross_md.split("## Shared Topics")[1].split("## Individual Topics")[0]
        self.assertIn("### `kubernetes`", shared_section)
        for filler in ("### `bakın`", "### `aldım`", "### `artık`", "### `aynı`"):
            self.assertNotIn(filler, shared_section)


if __name__ == "__main__":
    unittest.main()
