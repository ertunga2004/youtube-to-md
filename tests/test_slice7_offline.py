"""Offline unit tests for Slice 7 (local media, --doctor, windowing, --why, --grid, scene-detect, 15s overlap)."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from youtube_to_md.analyzer import (  # noqa: E402
    _split_segments_into_chunks,
    analyze_video_with_gemini,
    analyze_video_with_opencode,
)
from youtube_to_md.cache import LocalCache  # noqa: E402
from youtube_to_md.cli import main, run_doctor  # noqa: E402
from youtube_to_md.frames import (  # noqa: E402
    ExtractedFrame,
    build_vlm_contact_sheets,
    deduplicate_frames,
    detect_scene_timestamps,
    extract_video_frames,
)
from youtube_to_md.metadata import (  # noqa: E402
    ChapterInfo,
    VideoMetadata,
    probe_local_media_metadata,
)
from youtube_to_md.opencode_runner import DEFAULT_SYNTH_MODEL, DEFAULT_VLM_MODEL  # noqa: E402
from youtube_to_md.transcript import (  # noqa: E402
    TranscriptSegment,
    VideoData,
    fetch_local_transcript,
    filter_segments_by_window,
    parse_sidecar_subtitles,
)
from youtube_to_md.urls import parse_timecode, parse_video_target  # noqa: E402


class TestSlice7DoctorAndTimecodes(unittest.TestCase):
    def test_run_doctor_passes_when_ffmpeg_and_cache_ok_and_fails_if_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            buf = io.StringIO()
            with (
                patch("youtube_to_md.cli.shutil.which", side_effect=lambda name: f"C:/bin/{name}.exe"),
                patch("youtube_to_md.cli.find_opencode_executable", return_value="C:/bin/opencode.exe"),
                patch("youtube_to_md.cli._find_yt_dlp_cmd", return_value=["yt-dlp"]),
                redirect_stdout(buf),
            ):
                rc_ok = run_doctor(cache_dir)
            self.assertEqual(rc_ok, 0)
            self.assertIn("[OK] ffmpeg:", buf.getvalue())
            self.assertIn("[OK] cache_dir writable:", buf.getvalue())
            self.assertEqual(list(cache_dir.glob(".doctor_probe_*.tmp")), [])

            buf_fail = io.StringIO()
            with (
                patch("youtube_to_md.cli.shutil.which", return_value=None),
                patch("youtube_to_md.cli.find_opencode_executable", return_value=None),
                patch("youtube_to_md.cli._find_yt_dlp_cmd", return_value=None),
                redirect_stdout(buf_fail),
            ):
                rc_fail = main(["--doctor", "--cache-dir", str(cache_dir)])
            self.assertEqual(rc_fail, 1)
            self.assertIn("[MISSING] ffmpeg:", buf_fail.getvalue())

    def test_parse_timecode_valid_and_invalid(self) -> None:
        self.assertEqual(parse_timecode("90"), 90.0)
        self.assertEqual(parse_timecode("90.5"), 90.5)
        self.assertEqual(parse_timecode("01:30"), 90.0)
        self.assertEqual(parse_timecode("01:02:03.5"), 3723.5)
        self.assertEqual(parse_timecode(45), 45.0)
        for bad in ("-5", "abc", "01:75", "1:2:3:4", True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                parse_timecode(bad)  # type: ignore[arg-type]


class TestSlice7LocalMedia(unittest.TestCase):
    def test_parse_video_target_local_media_and_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = Path(tmp) / "demo talk.mp4"
            mp4.write_bytes(b"fake-mp4")
            target = parse_video_target(str(mp4))
            self.assertTrue(target.is_local)
            self.assertEqual(target.local_path, mp4.resolve())
            self.assertTrue(target.video_id.startswith("local_"))
            self.assertEqual(len(target.video_id), 16)
            self.assertTrue(target.canonical_url.startswith("file://"))

            with self.assertRaises(ValueError):
                parse_video_target(str(Path(tmp) / "missing_video.mp4"))

    def test_probe_local_media_metadata_ffprobe_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp) / "lecture.mp4"
            media.write_bytes(b"mp4")
            ffprobe_payload = {
                "format": {
                    "duration": "125.4",
                    "tags": {"title": "Local Lecture", "artist": "Avenox Local"},
                },
                "chapters": [
                    {"start_time": "0.0", "end_time": "60.0", "tags": {"title": "Part 1"}},
                ],
            }
            fake_proc = SimpleNamespace(returncode=0, stdout=json.dumps(ffprobe_payload), stderr="")
            with (
                patch("youtube_to_md.metadata.shutil.which", return_value="C:/bin/ffprobe.exe"),
                patch("youtube_to_md.metadata.subprocess.run", return_value=fake_proc),
            ):
                meta = probe_local_media_metadata(media, "local_abc1234567")
            self.assertEqual(meta.source_kind, "local_ffprobe")
            self.assertEqual(meta.title, "Local Lecture")
            self.assertEqual(meta.channel, "Avenox Local")
            self.assertAlmostEqual(meta.duration_seconds, 125.4)
            self.assertEqual(len(meta.chapters), 1)

            with patch("youtube_to_md.metadata.shutil.which", return_value=None):
                fb = probe_local_media_metadata(media, "local_abc1234567")
            self.assertEqual(fb.source_kind, "local_fallback")
            self.assertEqual(fb.title, "lecture")
            self.assertEqual(fb.channel, "Local Media")

    def test_parse_sidecar_subtitles_and_fetch_local_transcript(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp) / "clip.mp4"
            media.write_bytes(b"mp4")
            srt = Path(tmp) / "clip.srt"
            srt.write_text(
                "\ufeff1\n00:00:01,000 --> 00:00:03,500\n<b>Merhaba</b> dünya\n\n"
                "2\n00:00:05,000 --> 00:00:07,000\nİkinci satır\n",
                encoding="utf-8",
            )
            segs = parse_sidecar_subtitles(media)
            self.assertIsNotNone(segs)
            self.assertEqual(len(segs), 2)
            self.assertEqual(segs[0].text, "Merhaba dünya")
            self.assertAlmostEqual(segs[0].start_seconds, 1.0)
            self.assertAlmostEqual(segs[0].duration_seconds, 2.5)

            meta = VideoMetadata("local_0000000001", "Clip", "Local Media", 10.0)
            vd = fetch_local_transcript("local_0000000001", media, meta)
            self.assertEqual(vd.source_kind, "local_sidecar")
            self.assertEqual(len(vd.segments), 2)

            # Without sidecar, falls back to faster-whisper and caches result
            srt.unlink()
            vtt = Path(tmp) / "clip.tr.vtt"
            vtt.write_text("WEBVTT\n\n00:10.000 --> 00:12.500 align:start\n<c>VTT cue</c>\n", encoding="utf-8")
            segs_vtt = parse_sidecar_subtitles(media)
            self.assertIsNotNone(segs_vtt)
            self.assertEqual(segs_vtt[0].text, "VTT cue")
            vtt.unlink()

            cache = LocalCache(Path(tmp) / ".cache", enabled=True)
            whisper_segs = [TranscriptSegment(0.0, 2.0, "Whisper output")]
            with patch(
                "youtube_to_md.audio_transcribe.transcribe_with_faster_whisper",
                return_value=whisper_segs,
            ) as mock_wh:
                vd_w1 = fetch_local_transcript("local_0000000001", media, meta, whisper_model="small", language="tr", cache=cache)
                vd_w2 = fetch_local_transcript("local_0000000001", media, meta, whisper_model="small", language="tr", cache=cache)
            self.assertEqual(mock_wh.call_count, 1)
            self.assertEqual(vd_w1.source_kind, "faster-whisper:small")
            self.assertEqual(vd_w2.segments[0].text, "Whisper output")


class TestSlice7WindowFramesAndGrid(unittest.TestCase):
    def test_filter_segments_by_window_preserves_timestamps(self) -> None:
        segs = [
            TranscriptSegment(0.0, 10.0, "Intro"),
            TranscriptSegment(25.0, 10.0, "Boundary overlap"),
            TranscriptSegment(45.0, 5.0, "Inside window"),
            TranscriptSegment(105.0, 5.0, "After window"),
        ]
        filtered = filter_segments_by_window(segs, start_seconds=30.0, end_seconds=100.0)
        self.assertEqual([s.text for s in filtered], ["Boundary overlap", "Inside window"])
        self.assertEqual(filtered[0].start_seconds, 25.0)
        self.assertEqual(filtered[1].start_seconds, 45.0)

    def test_dedup_window_sliding_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            frames = []
            for i in range(6):
                rel = f"assets/v/f{i}.png"
                p = out_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"png")
                frames.append(ExtractedFrame(float(i * 10), f"F{i}", rel))

            # Frame 5 has identical hash to Frame 0, with 4 distinct hashes (1..4) in between.
            hashes = [0x0000000000000000, 0x000000000000FFFF, 0x0000FFFF00000000, 0xFFFF000000000000, 0x00FF00FF00FF00FF, 0x0000000000000000]
            with patch("youtube_to_md.frames.compute_frame_dhash", side_effect=hashes):
                kept_win4 = deduplicate_frames(frames, out_dir, ffmpeg_exe="ffmpeg", threshold=6, dedup_window=4)
            self.assertEqual(len(kept_win4), 6)

            with patch("youtube_to_md.frames.compute_frame_dhash", side_effect=hashes):
                kept_all = deduplicate_frames(frames, out_dir, ffmpeg_exe="ffmpeg", threshold=6, dedup_window=0)
            self.assertEqual(len(kept_all), 5)

    def test_detect_scene_timestamps_adds_start_offset(self) -> None:
        stderr = (
            "[Parsed_showinfo_1] n: 0 pts: 100 pts_time:2.500 pos:123\n"
            "[Parsed_showinfo_1] n: 1 pts: 200 pts_time:14.200 pos:456\n"
        )
        fake_proc = SimpleNamespace(returncode=0, stdout="", stderr=stderr)
        with patch("youtube_to_md.frames.subprocess.run", return_value=fake_proc):
            ts_list = detect_scene_timestamps("video.mp4", "ffmpeg", start_seconds=30.0, end_seconds=60.0)
        self.assertEqual(ts_list, [32.5, 44.2])

    def test_extract_video_frames_local_media_scene_detect_and_frame_width(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            local_mp4 = out_dir / "sample.mp4"
            local_mp4.write_bytes(b"mp4")
            video = VideoData(
                video_id="local_1234567890",
                canonical_url=local_mp4.as_uri(),
                title="Local",
                channel="Local Media",
                duration_seconds=60.0,
            )

            seen_cmds: list[list[str]] = []

            def _fake_run(cmd, **kwargs):
                seen_cmds.append(cmd)
                Path(cmd[-1]).write_bytes(b"png-bytes")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with (
                patch("youtube_to_md.frames.shutil.which", return_value="ffmpeg"),
                patch("youtube_to_md.frames._find_yt_dlp_cmd", side_effect=AssertionError("yt-dlp must not be called for local media")),
                patch("youtube_to_md.frames.detect_scene_timestamps", return_value=[12.0, 28.0]),
                patch("youtube_to_md.frames.subprocess.run", side_effect=_fake_run),
            ):
                frames = extract_video_frames(
                    video,
                    out_dir,
                    frame_width=640,
                    local_media_path=local_mp4,
                    scene_detect=True,
                    start_seconds=10.0,
                    end_seconds=40.0,
                    dedup=False,
                )
            self.assertEqual(len(frames), 2)
            self.assertEqual([f.timestamp_seconds for f in frames], [12.0, 28.0])
            self.assertTrue(any("scale='min(640,iw)':-2" in arg for cmd in seen_cmds for arg in cmd))

    def test_build_contact_sheets_and_grid_cleanup_in_analyzer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            frames = []
            for idx, ts in enumerate((10.0, 20.0, 30.0)):
                rel = f"assets/gridVid01/00_{int(ts):02d}.png"
                p = out_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"png")
                frames.append(ExtractedFrame(ts, f"Frame {idx}", rel))

            def _fake_ffmpeg(cmd, **kwargs):
                Path(cmd[-1]).write_bytes(b"sheet")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch("youtube_to_md.frames.subprocess.run", side_effect=_fake_ffmpeg):
                sheets = build_vlm_contact_sheets(frames, out_dir, ffmpeg_exe="ffmpeg", cols=2, rows=2, tile_width=640)
            self.assertEqual(len(sheets), 1)
            self.assertTrue(sheets[0][0].name.startswith(".yt2md_grid_"))
            self.assertTrue(sheets[0][0].is_file())
            sheets[0][0].unlink()

            # Verify analyzer creates grid, maps Top-Left..Bottom-Left in VLM prompt, and unlinks on success & error
            video = VideoData(
                video_id="gridVid01",
                canonical_url="https://www.youtube.com/watch?v=gridVid01",
                title="Grid Video",
                channel="Avenox",
                duration_seconds=60.0,
                segments=[TranscriptSegment(0.0, 10.0, "Kurulum komutu git status.")],
            )
            seen_vlm_prompts: list[str] = []
            seen_vlm_files: list[list[Path]] = []

            def _fake_opencode(prompt: str, model: str, cwd: Path, files=None, **kwargs):
                if model == DEFAULT_VLM_MODEL:
                    seen_vlm_prompts.append(prompt)
                    seen_vlm_files.append(list(files or []))
                    self.assertTrue(files and files[0].name.startswith(".yt2md_grid_") and files[0].is_file())
                    return "- `assets/gridVid01/00_10.png` ([00:10]) | STATUS: INFORMATIVE\n  - Slide A"
                return "### 1. Kurulum\n\n![00:10 - Slide A](assets/gridVid01/00_10.png)\n```json\n{\"tags\": [\"cli\"]}\n```"

            with (
                patch("youtube_to_md.analyzer.is_opencode_available", return_value=True),
                patch("youtube_to_md.frames.shutil.which", return_value="ffmpeg"),
                patch("youtube_to_md.frames.subprocess.run", side_effect=_fake_ffmpeg),
                patch("youtube_to_md.analyzer.run_opencode_prompt", side_effect=_fake_opencode),
            ):
                res = analyze_video_with_opencode(
                    video,
                    frames,
                    out_dir,
                    mode="visual-code",
                    use_grid=True,
                    progress=False,
                )
            self.assertIsNotNone(res)
            self.assertIn("Top-Left", seen_vlm_prompts[0])
            self.assertIn("assets/gridVid01/00_10.png", seen_vlm_prompts[0])
            self.assertEqual(len(seen_vlm_files[0]), 1)
            self.assertEqual(list((out_dir / "assets" / "gridVid01").glob(".yt2md_grid_*.png")), [])

            # Also verify cleanup if run_opencode_prompt raises!
            def _fake_opencode_fail(prompt: str, model: str, cwd: Path, files=None, **kwargs):
                if model == DEFAULT_VLM_MODEL:
                    raise RuntimeError("VLM error")
                return "### 1. Özet\n```json\n{\"tags\": [\"cli\"]}\n```"

            with (
                patch("youtube_to_md.analyzer.is_opencode_available", return_value=True),
                patch("youtube_to_md.frames.shutil.which", return_value="ffmpeg"),
                patch("youtube_to_md.frames.subprocess.run", side_effect=_fake_ffmpeg),
                patch("youtube_to_md.analyzer.run_opencode_prompt", side_effect=_fake_opencode_fail),
            ):
                analyze_video_with_opencode(
                    video,
                    frames,
                    out_dir,
                    mode="visual-code",
                    use_grid=True,
                    progress=False,
                )
            self.assertEqual(list((out_dir / "assets" / "gridVid01").glob(".yt2md_grid_*.png")), [])


class TestSlice7OverlapWhyAndCli(unittest.TestCase):
    def test_split_segments_15s_overlap_and_forward_progress(self) -> None:
        segs = [
            TranscriptSegment(float(i * 10), 9.0, f"Segment {i:02d} technical sentence words.")
            for i in range(10)
        ]
        video = VideoData(
            video_id="ovl0000001",
            canonical_url="https://www.youtube.com/watch?v=ovl0000001",
            title="Overlap Video",
            channel="Ch",
            duration_seconds=100.0,
            segments=segs,
        )
        chunks = _split_segments_into_chunks(video, max_chunk_chars=220, overlap_seconds=15.0)
        self.assertGreaterEqual(len(chunks), 2)
        # Chunk 1 includes trailing segment(s) from Chunk 0 within 15s, and strictly advances forward.
        chunk0_end_seg = chunks[0][2][-1]
        self.assertIn(chunk0_end_seg, chunks[1][2])
        self.assertGreater(chunks[1][2][-1].start_seconds, chunk0_end_seg.start_seconds)

        # Tiny budget edge case: overlap never causes an infinite loop or full duplication.
        dense_segs = [TranscriptSegment(float(i), 0.5, "Word line content here.") for i in range(6)]
        dense_video = VideoData("ovl0000002", "https://youtu.be/ovl0000002", "Dense", "Ch", 10.0, segments=dense_segs)
        dense_chunks = _split_segments_into_chunks(dense_video, max_chunk_chars=40, overlap_seconds=15.0)
        self.assertEqual(len(dense_chunks), 6)

    def test_why_focus_lens_and_cache_separation(self) -> None:
        video = VideoData(
            video_id="whyVid0001",
            canonical_url="https://www.youtube.com/watch?v=whyVid0001",
            title="Focus Video",
            channel="Avenox",
            duration_seconds=60.0,
            segments=[TranscriptSegment(0.0, 5.0, "Kurulum ve maliyet kıyaslaması.")],
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cache = LocalCache(out_dir / ".cache", enabled=True)
            prompts: list[str] = []

            def _fake_opencode(prompt: str, model: str, cwd: Path, **kwargs):
                prompts.append(prompt)
                return "### 1. Odak\n\nSonuç.\n```json\n{\"tags\": [\"focus\"]}\n```"

            with (
                patch("youtube_to_md.analyzer.is_opencode_available", return_value=True),
                patch("youtube_to_md.analyzer.run_opencode_prompt", side_effect=_fake_opencode),
            ):
                analyze_video_with_opencode(video, [], out_dir, cache=cache, focus_why="Sadece kurulum komutları", progress=False)
                # Same --why hits cache
                analyze_video_with_opencode(video, [], out_dir, cache=cache, focus_why="Sadece kurulum komutları", progress=False)
                # Different --why misses cache and injects new Focus Lens
                analyze_video_with_opencode(video, [], out_dir, cache=cache, focus_why="Sadece fiyat analizi", progress=False)

            self.assertEqual(len(prompts), 2)
            self.assertIn("PRIORITY FOCUS LENS (--why): Sadece kurulum komutları", prompts[0])
            self.assertIn("PRIORITY FOCUS LENS (--why): Sadece fiyat analizi", prompts[1])

            # Also verify Gemini focus_why cache separation & injection
            gem_prompts: list[str] = []

            def _fake_create(**kwargs):
                gem_prompts.append(kwargs["input"][0]["text"])
                return SimpleNamespace(output_text="### 1. Gemini\n```json\n{\"tags\": [\"g\"]}\n```")

            fake_client = SimpleNamespace(interactions=SimpleNamespace(create=_fake_create))
            fake_genai = SimpleNamespace(Client=lambda: fake_client)
            with (
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}),
                patch.dict(sys.modules, {"google": SimpleNamespace(genai=fake_genai), "google.genai": fake_genai}),
            ):
                analyze_video_with_gemini(video, cache=cache, focus_why="Goal A")
                analyze_video_with_gemini(video, cache=cache, focus_why="Goal B")
            self.assertEqual(len(gem_prompts), 2)
            self.assertIn("PRIORITY FOCUS LENS (--why): Goal A", gem_prompts[0])
            self.assertIn("PRIORITY FOCUS LENS (--why): Goal B", gem_prompts[1])

    def test_cli_window_why_grid_and_local_media_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "out"
            local_mp4 = tmp_path / "my_demo.mp4"
            local_mp4.write_bytes(b"mp4")
            (tmp_path / "my_demo.srt").write_text(
                "1\n00:00:02,000 --> 00:00:05,000\nEarly skipped line\n\n"
                "2\n00:00:15,000 --> 00:00:20,000\nWindowed technical content\n",
                encoding="utf-8",
            )

            # Invalid --to <= --from returns 1
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc_bad = main([str(local_mp4), "--from", "01:00", "--to", "00:30"])
            self.assertEqual(rc_bad, 1)

            captured_extract: dict = {}
            captured_analyze: dict = {}

            def _fake_extract(video, out_dir_arg, **kwargs):
                captured_extract["segments"] = [s.text for s in video.segments]
                captured_extract.update(kwargs)
                return [ExtractedFrame(16.0, "Frame", f"assets/{video.video_id}/00_16.png")]

            def _fake_analyze(video, **kwargs):
                captured_analyze["segments"] = [s.text for s in video.segments]
                captured_analyze.update(kwargs)
                return None

            meta = VideoMetadata("local_demo000001", "My Demo", "Local Media", 40.0, source_kind="local_ffprobe")
            with (
                patch("youtube_to_md.cli.probe_local_media_metadata", return_value=meta),
                patch("youtube_to_md.cli.is_opencode_available", return_value=True),
                patch("youtube_to_md.cli.extract_video_frames", side_effect=_fake_extract),
                patch("youtube_to_md.cli.analyze_video_with_opencode", side_effect=_fake_analyze),
            ):
                rc = main(
                    [
                        str(local_mp4),
                        "--mode",
                        "visual-code",
                        "--extract-frames",
                        "--from",
                        "00:10",
                        "--to",
                        "00:30",
                        "--why",
                        "Sadece teknik kısım",
                        "--frame-width",
                        "800",
                        "--dedup-window",
                        "3",
                        "--scene-detect",
                        "--grid",
                        "--no-cache",
                        "--out-dir",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(captured_extract["segments"], ["Windowed technical content"])
            self.assertEqual(captured_extract["frame_width"], 800)
            self.assertEqual(captured_extract["dedup_window"], 3)
            self.assertTrue(captured_extract["scene_detect"])
            self.assertEqual(captured_extract["start_seconds"], 10.0)
            self.assertEqual(captured_extract["end_seconds"], 30.0)
            self.assertEqual(captured_extract["local_media_path"], local_mp4.resolve())

            self.assertEqual(captured_analyze["focus_why"], "Sadece teknik kısım")
            self.assertTrue(captured_analyze["use_grid"])
            md_files = list(out_dir.glob("*.md"))
            self.assertEqual(len(md_files), 1)
            md_text = md_files[0].read_text(encoding="utf-8")
            self.assertIn("Windowed technical content", md_text)
            self.assertNotIn("Early skipped line", md_text)


if __name__ == "__main__":
    unittest.main()
