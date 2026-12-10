from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from youtube_to_md.analyzer import (  # noqa: E402
    _analyze_via_file_upload,
    analyze_video_with_gemini,
    analyze_video_with_opencode,
)
from youtube_to_md.audio_transcribe import (  # noqa: E402
    DEFAULT_GEMINI_MODEL,
    download_audio,
    fetch_audio_transcript,
    gemini_uploaded_file,
    transcribe_audio_with_gemini,
)
from youtube_to_md.cache import LocalCache  # noqa: E402
from youtube_to_md.frames import extract_video_frames  # noqa: E402
from youtube_to_md.opencode_runner import DEFAULT_SYNTH_MODEL, DEFAULT_VLM_MODEL  # noqa: E402
from youtube_to_md.transcript import TranscriptFetchError, TranscriptSegment, VideoData  # noqa: E402


class TestHardeningOffline(unittest.TestCase):
    def test_gemini_uploaded_file_deletes_on_success_error_and_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "clip.mp3"
            sample.write_bytes(b"mp3")

            client = MagicMock()
            client.files.upload.return_value = SimpleNamespace(
                name="files/abc",
                uri="https://generativelanguage.googleapis.com/v1beta/files/abc",
                mime_type="audio/mpeg",
                state=SimpleNamespace(name="ACTIVE"),
            )

            with gemini_uploaded_file(client, sample, poll_interval=0.0, timeout_seconds=5.0) as up:
                self.assertEqual(up.name, "files/abc")
            client.files.delete.assert_called_once_with(name="files/abc")

            client.files.delete.reset_mock()
            with self.assertRaises(RuntimeError):
                with gemini_uploaded_file(client, sample, poll_interval=0.0, timeout_seconds=5.0):
                    raise RuntimeError("boom inside block")
            client.files.delete.assert_called_once_with(name="files/abc")

            client.files.delete.reset_mock()
            client.files.upload.return_value = SimpleNamespace(
                name="files/stuck",
                uri="https://example.invalid/stuck",
                mime_type="audio/mpeg",
                state=SimpleNamespace(name="PROCESSING"),
            )
            client.files.get.return_value = SimpleNamespace(
                name="files/stuck",
                state=SimpleNamespace(name="PROCESSING"),
            )
            with patch("youtube_to_md.audio_transcribe.time.monotonic", side_effect=[0.0, 2.0, 2.0]):
                with self.assertRaises(TimeoutError):
                    with gemini_uploaded_file(client, sample, poll_interval=0.0, timeout_seconds=1.0):
                        pass
            client.files.delete.assert_called_once_with(name="files/stuck")

    def test_transcribe_and_download_fallback_both_delete_gemini_files(self) -> None:
        fake_client = MagicMock()
        fake_client.files.upload.return_value = SimpleNamespace(
            name="files/f1",
            uri="https://example.invalid/f1",
            mime_type="audio/mpeg",
            state=SimpleNamespace(name="ACTIVE"),
        )
        fake_client.interactions.create.return_value = SimpleNamespace(
            output_text='[{"start_seconds": 0.0, "duration_seconds": 2.0, "text": "Merhaba"}]'
        )
        fake_genai = SimpleNamespace(Client=lambda: fake_client)

        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "a.mp3"
            audio.write_bytes(b"mp3")
            with (
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=False),
                patch.dict(sys.modules, {"google": SimpleNamespace(genai=fake_genai), "google.genai": fake_genai}),
            ):
                segs = transcribe_audio_with_gemini(audio)
            self.assertEqual(segs[0].text, "Merhaba")
            fake_client.files.delete.assert_called_with(name="files/f1")

            fake_client.files.delete.reset_mock()

            def _fake_yt_dlp(cmd, **kwargs):
                out_dir = Path(cmd[cmd.index("-o") + 1]).parent
                (out_dir / "vid123.mp4.part").write_bytes(b"9" * 5000)
                (out_dir / "vid123.mp4").write_bytes(b"1" * 100)
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            video = VideoData(
                video_id="vid123",
                canonical_url="https://www.youtube.com/watch?v=vid123",
                title="Vid",
                channel="Ch",
                duration_seconds=10.0,
            )
            fake_client.interactions.create.return_value = SimpleNamespace(output_text="Fallback ok")
            with (
                patch("youtube_to_md.analyzer._find_yt_dlp_cmd", return_value=["yt-dlp"]),
                patch("youtube_to_md.analyzer.subprocess.run", side_effect=_fake_yt_dlp),
            ):
                out_txt = _analyze_via_file_upload(fake_client, video, "Prompt", DEFAULT_GEMINI_MODEL)
            self.assertEqual(out_txt, "Fallback ok")
            uploaded_path = fake_client.files.upload.call_args.kwargs["file"]
            self.assertTrue(uploaded_path.endswith("vid123.mp4"))
            fake_client.files.delete.assert_called_with(name="files/f1")

    def test_fetch_audio_transcript_blocks_silent_gemini_fallback_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dummy_audio = Path(tmp) / "audio.webm"
            dummy_audio.write_bytes(b"webm")
            with (
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=False),
                patch("youtube_to_md.audio_transcribe.download_audio", return_value=dummy_audio),
                patch(
                    "youtube_to_md.audio_transcribe.transcribe_with_faster_whisper",
                    side_effect=TranscriptFetchError("whisper missing"),
                ),
                patch(
                    "youtube_to_md.audio_transcribe.transcribe_audio_with_gemini",
                    return_value=[TranscriptSegment(0.0, 2.0, "Gemini tx")],
                ) as mock_gemini,
            ):
                with self.assertRaises(TranscriptFetchError):
                    fetch_audio_transcript("https://www.youtube.com/watch?v=abcdefghijk")
                mock_gemini.assert_not_called()

                segs, kind = fetch_audio_transcript(
                    "https://www.youtube.com/watch?v=abcdefghijk",
                    allow_gemini_fallback=True,
                )
                self.assertEqual(segs[0].text, "Gemini tx")
                self.assertTrue(kind.startswith("gemini-audio:"))
                mock_gemini.assert_called_once()

    def test_download_audio_and_frames_ignore_part_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            def _fake_audio_dl(cmd, **kwargs):
                out_dir = Path(cmd[cmd.index("-o") + 1]).parent
                (out_dir / "abc.webm.part").write_bytes(b"p" * 2048)
                (out_dir / "abc.m4a").write_bytes(b"ok")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with (
                patch("youtube_to_md.audio_transcribe._find_yt_dlp_cmd", return_value=["yt-dlp"]),
                patch("youtube_to_md.audio_transcribe.subprocess.run", side_effect=_fake_audio_dl),
            ):
                picked = download_audio("https://www.youtube.com/watch?v=abcdefghijk", tmp_path)
            self.assertEqual(picked.name, "abc.m4a")

            video = VideoData(
                video_id="partVid01",
                canonical_url="https://www.youtube.com/watch?v=partVid01",
                title="Part Ignore",
                channel="Ch",
                duration_seconds=30.0,
            )
            seen_sources: list[str] = []

            def _fake_video_dl(cmd, **kwargs):
                out_dir = Path(cmd[cmd.index("-o") + 1]).parent
                (out_dir / "partVid01.mp4.ytdl").write_bytes(b"y" * 5000)
                (out_dir / "partVid01.mp4.part").write_bytes(b"p" * 5000)
                (out_dir / "partVid01.mp4").write_bytes(b"v" * 200)
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            def _fake_ext(ffmpeg_exe, input_source, targets, assets_dir, video_id, **kwargs):
                seen_sources.append(input_source)
                return []

            with (
                patch("youtube_to_md.frames.shutil.which", return_value="ffmpeg"),
                patch("youtube_to_md.frames._find_yt_dlp_cmd", return_value=["yt-dlp"]),
                patch("youtube_to_md.frames._resolve_stream_url", return_value=None),
                patch("youtube_to_md.frames.subprocess.run", side_effect=_fake_video_dl),
                patch("youtube_to_md.frames._extract_from_input", side_effect=_fake_ext),
            ):
                extract_video_frames(video, tmp_path / "out", max_frames=2, dedup=False)
            self.assertEqual(len(seen_sources), 1)
            self.assertTrue(seen_sources[0].endswith("partVid01.mp4"))

    def test_opencode_fallback_not_cached_and_chunk_overlap_plus_gemini_window_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cache = LocalCache(out_dir / ".cache", enabled=True)

            short_video = VideoData(
                video_id="fbCache01",
                canonical_url="https://www.youtube.com/watch?v=fbCache01",
                title="Fallback Cache",
                channel="Ch",
                duration_seconds=60.0,
                segments=[TranscriptSegment(0.0, 5.0, "Tek parça transkript.")],
            )

            synth_calls = 0

            def _fail_synth_once(prompt: str, model: str, cwd: Path, **kwargs):
                nonlocal synth_calls
                if model == DEFAULT_SYNTH_MODEL:
                    synth_calls += 1
                    if synth_calls == 1:
                        raise RuntimeError("503 temporary")
                    return "### 1. Ultra Başarılı\n\nKaliteli çıktı.\n```json\n{\"tags\": [\"ok\"]}\n```"
                return "### 1. Yedek Çıktı\n\nVLM yedeği.\n```json\n{\"tags\": [\"fb\"]}\n```"

            with (
                patch("youtube_to_md.analyzer.is_opencode_available", return_value=True),
                patch("youtube_to_md.analyzer.run_opencode_prompt", side_effect=_fail_synth_once),
            ):
                res_fb = analyze_video_with_opencode(short_video, [], out_dir, cache=cache, output_language="tr", progress=False)
                res_real = analyze_video_with_opencode(short_video, [], out_dir, cache=cache, output_language="tr", progress=False)
            self.assertEqual(res_fb.model_used, DEFAULT_VLM_MODEL)
            self.assertEqual(res_real.model_used, DEFAULT_SYNTH_MODEL)
            self.assertIn("Ultra Başarılı", res_real.markdown_body)
            self.assertEqual(synth_calls, 2)

            # Chunked mixed fallback lists both models and does not persist primary chunk/main cache for fallback chunk
            long_segs = [TranscriptSegment(float(i * 10), 9.0, f"Bölüm {i:02d} teknik içerik " + ("x" * 70)) for i in range(26)]
            long_video = VideoData(
                video_id="mixChunk01",
                canonical_url="https://www.youtube.com/watch?v=mixChunk01",
                title="Mixed Chunk",
                channel="Ch",
                duration_seconds=260.0,
                segments=long_segs,
            )

            def _mixed_chunk(prompt: str, model: str, cwd: Path, **kwargs):
                if "Part 2/" in prompt and model == DEFAULT_SYNTH_MODEL:
                    raise RuntimeError("Part 2 primary failed")
                return f"### 1. Parça ({model})\n\nİçerik.\n```json\n{{\"tags\": [\"a\"]}}\n```"

            with (
                patch("youtube_to_md.analyzer.is_opencode_available", return_value=True),
                patch("youtube_to_md.analyzer.run_opencode_prompt", side_effect=_mixed_chunk),
            ):
                res_mix = analyze_video_with_opencode(
                    long_video,
                    [],
                    out_dir,
                    cache=cache,
                    output_language="tr",
                    progress=False,
                    chunk_threshold_chars=1500,
                    chunk_target_chars=1300,
                    chunk_overlap_seconds=15.0,
                )
            self.assertIn(DEFAULT_SYNTH_MODEL, res_mix.model_used)
            self.assertIn(DEFAULT_VLM_MODEL, res_mix.model_used)
            chunk_cache_files = list((out_dir / ".cache" / "mixChunk01").glob("opencode_chunk_*.json"))
            self.assertEqual(len(chunk_cache_files), 2)
            for cf in chunk_cache_files:
                self.assertNotIn(DEFAULT_VLM_MODEL, cf.read_text(encoding="utf-8"))
            self.assertEqual(len(list((out_dir / ".cache" / "mixChunk01").glob("opencode_knowledge_*.json"))), 0)

            # Overlap change invalidates OpenCode main cache key
            ov_video = VideoData(
                video_id="ovCache01",
                canonical_url="https://www.youtube.com/watch?v=ovCache01",
                title="Overlap Cache",
                channel="Ch",
                duration_seconds=60.0,
                segments=[TranscriptSegment(0.0, 5.0, "Tek parça overlap testi.")],
            )
            with (
                patch("youtube_to_md.analyzer.is_opencode_available", return_value=True),
                patch(
                    "youtube_to_md.analyzer.run_opencode_prompt",
                    return_value="### 1. Özet\n```json\n{\"tags\": [\"t\"]}\n```",
                ) as mock_ov,
            ):
                analyze_video_with_opencode(ov_video, [], out_dir, cache=cache, output_language="tr", progress=False, chunk_overlap_seconds=15.0)
                analyze_video_with_opencode(ov_video, [], out_dir, cache=cache, output_language="tr", progress=False, chunk_overlap_seconds=5.0)
            self.assertEqual(mock_ov.call_count, 2)

            # Gemini cache isolates different --from/--to segment windows
            fake_client = MagicMock()
            fake_client.interactions.create.side_effect = [
                SimpleNamespace(output_text="### 1. İlk Pencere"),
                SimpleNamespace(output_text="### 1. İkinci Pencere"),
            ]
            fake_genai = SimpleNamespace(Client=lambda: fake_client)
            v_win1 = VideoData("gemWin01", "https://youtu.be/gemWin01", "Win", "Ch", 100.0, [TranscriptSegment(10.0, 5.0, "ilk pencere")])
            v_win2 = VideoData("gemWin01", "https://youtu.be/gemWin01", "Win", "Ch", 100.0, [TranscriptSegment(50.0, 5.0, "ikinci pencere")])
            with (
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=False),
                patch.dict(sys.modules, {"google": SimpleNamespace(genai=fake_genai), "google.genai": fake_genai}),
            ):
                g1 = analyze_video_with_gemini(v_win1, cache=cache, output_language="tr")
                g2 = analyze_video_with_gemini(v_win2, cache=cache, output_language="tr")
            self.assertIn("İlk Pencere", g1.markdown_body)
            self.assertIn("İkinci Pencere", g2.markdown_body)
            self.assertEqual(fake_client.interactions.create.call_count, 2)

    def test_extract_video_frames_invalidates_disk_cache_when_frame_width_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            local_mp4 = out_dir / "clip.mp4"
            local_mp4.write_bytes(b"mp4")
            video = VideoData(
                video_id="widthVid01",
                canonical_url=local_mp4.as_uri(),
                title="Width Cache",
                channel="Local Media",
                duration_seconds=30.0,
            )

            seen_widths: list[int] = []

            def _fake_extract(ffmpeg_exe, input_source, targets, assets_dir, video_id, frame_width=1280, **kwargs):
                seen_widths.append(frame_width)
                out = []
                for h in targets:
                    rel = f"assets/{video_id}/{int(h.timestamp_seconds) // 60:02d}_{int(h.timestamp_seconds) % 60:02d}.png"
                    p = out_dir / rel
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(f"w={frame_width}".encode("utf-8"))
                    from youtube_to_md.frames import ExtractedFrame

                    out.append(ExtractedFrame(h.timestamp_seconds, h.caption, rel))
                return out

            with (
                patch("youtube_to_md.frames.shutil.which", return_value="ffmpeg"),
                patch("youtube_to_md.frames._extract_from_input", side_effect=_fake_extract),
            ):
                extract_video_frames(video, out_dir, max_frames=1, frame_width=1280, local_media_path=local_mp4, dedup=False)
                extract_video_frames(video, out_dir, max_frames=1, frame_width=1280, local_media_path=local_mp4, dedup=False)
                extract_video_frames(video, out_dir, max_frames=1, frame_width=1600, local_media_path=local_mp4, dedup=False)

            self.assertEqual(seen_widths, [1280, 1600])


if __name__ == "__main__":
    unittest.main()
