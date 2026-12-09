"""Offline unit tests for Slice 5 (resilience, parallelism, SponsorBlock, dHash dedup, archive, vault index)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from youtube_to_md.analyzer import (  # noqa: E402
    AnalysisResult,
    _language_rule,
    analyze_video_with_opencode,
    synthesize_videos_with_opencode,
)
from youtube_to_md.cache import (  # noqa: E402
    LocalCache,
    append_archive_id,
    compute_fingerprint,
    load_archive_ids,
)
from youtube_to_md.cli import main  # noqa: E402
from youtube_to_md.formatter import (  # noqa: E402
    clean_turkish_prose,
    deduplicate_inline_frame_embeds,
    load_vault_concepts,
    render_video_note,
)
from youtube_to_md.frames import (  # noqa: E402
    ExtractedFrame,
    compute_frame_dhash,
    deduplicate_frames,
    extract_video_frames,
    hamming_distance,
    select_target_keyframes,
)
from youtube_to_md.metadata import (  # noqa: E402
    ChapterInfo,
    SponsorSegment,
    _pick_720p_stream_url,
    fetch_video_metadata,
    parse_yt_dlp_metadata,
)
from youtube_to_md.opencode_runner import (  # noqa: E402
    DEFAULT_SYNTH_MODEL,
    DEFAULT_VLM_MODEL,
    run_opencode_prompt,
)
from youtube_to_md.transcript import (  # noqa: E402
    TranscriptSegment,
    VideoData,
    fetch_transcript_with_fallback,
    filter_sponsor_segments,
)


def _ok_opencode_jsonl(text: str) -> str:
    return "\n".join(
        [
            json.dumps({"type": "step_start", "part": {}}),
            json.dumps({"type": "text", "part": {"text": text}}),
            json.dumps({"type": "step_finish", "part": {"reason": "stop"}}),
        ]
    )


class TestSlice5CacheAndArchive(unittest.TestCase):
    def test_compute_fingerprint_deterministic_and_sensitive(self) -> None:
        fp1 = compute_fingerprint("alpha", "beta", "123")
        fp2 = compute_fingerprint("alpha", "beta", "123")
        fp3 = compute_fingerprint("alpha", "beta", "124")
        self.assertEqual(len(fp1), 12)
        self.assertEqual(fp1, fp2)
        self.assertNotEqual(fp1, fp3)

    def test_atomic_local_cache_under_concurrent_threads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = LocalCache(Path(tmp), enabled=True)

            def _write(idx: int) -> None:
                cache.set_json("vidConc0001", "analysis", {"seq": idx, "ok": True})

            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(_write, range(24)))

            loaded = cache.get_json("vidConc0001", "analysis")
            self.assertIsNotNone(loaded)
            self.assertTrue(loaded["ok"])
            self.assertIn(loaded["seq"], range(24))
            leftover_tmps = list((Path(tmp) / "vidConc0001").glob("*.tmp"))
            self.assertEqual(leftover_tmps, [])

    def test_archive_load_and_thread_safe_append(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "sub" / "archive.txt"
            self.assertEqual(load_archive_ids(archive), set())

            archive.parent.mkdir(parents=True, exist_ok=True)
            archive.write_text("# comment\n\nvid00000001\n  vid00000002  \n", encoding="utf-8")
            self.assertEqual(load_archive_ids(archive), {"vid00000001", "vid00000002"})

            # Duplicate should not be appended again
            append_archive_id(archive, "vid00000001")
            lines = archive.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines.count("vid00000001"), 1)

            # Concurrent appends of overlapping IDs stay deduplicated
            ids_to_add = [f"vidA{i:07d}" for i in range(10)] * 2
            with ThreadPoolExecutor(max_workers=6) as pool:
                list(pool.map(lambda vid: append_archive_id(archive, vid), ids_to_add))

            final_ids = load_archive_ids(archive)
            self.assertEqual(len(final_ids), 12)
            raw_ids = [ln.strip() for ln in archive.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
            self.assertEqual(len(raw_ids), 12)


class TestSlice5OpenCodeResilience(unittest.TestCase):
    def test_retries_on_429_503_and_timeout_then_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            err_429 = SimpleNamespace(returncode=1, stdout="", stderr="HTTP 429 Too Many Requests")
            err_503 = SimpleNamespace(
                returncode=0,
                stdout=json.dumps({"type": "error", "error": "503 Service Unavailable"}),
                stderr="",
            )
            ok_proc = SimpleNamespace(returncode=0, stdout=_ok_opencode_jsonl("Recovered!"), stderr="")

            with (
                patch("youtube_to_md.opencode_runner.find_opencode_executable", return_value="C:/bin/opencode.exe"),
                patch("youtube_to_md.opencode_runner.time.sleep") as mock_sleep,
                patch(
                    "youtube_to_md.opencode_runner.subprocess.run",
                    side_effect=[err_429, subprocess.TimeoutExpired(cmd="opencode", timeout=10), err_503, ok_proc],
                ) as mock_run,
            ):
                out = run_opencode_prompt("Summarize", model=DEFAULT_VLM_MODEL, cwd=tmp_path, max_retries=3)

            self.assertEqual(out, "Recovered!")
            self.assertEqual(mock_run.call_count, 4)
            self.assertEqual(mock_sleep.call_count, 3)
            last_kwargs = mock_run.call_args.kwargs
            self.assertIs(last_kwargs["stdin"], subprocess.DEVNULL)
            self.assertEqual(last_kwargs["env"]["OPENCODE_PURE"], "1")

    def test_no_retry_on_value_error_or_tool_use_security_violation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with self.assertRaises(ValueError):
                run_opencode_prompt("hi", model="openai/gpt-4o", cwd=tmp_path)

            tool_proc = SimpleNamespace(
                returncode=0,
                stdout=json.dumps({"type": "tool_use", "part": {"type": "tool", "name": "bash"}}),
                stderr="",
            )
            with (
                patch("youtube_to_md.opencode_runner.find_opencode_executable", return_value="C:/bin/opencode.exe"),
                patch("youtube_to_md.opencode_runner.time.sleep") as mock_sleep,
                patch("youtube_to_md.opencode_runner.subprocess.run", return_value=tool_proc) as mock_run,
            ):
                with self.assertRaises(RuntimeError):
                    run_opencode_prompt("Summarize", model=DEFAULT_VLM_MODEL, cwd=tmp_path, max_retries=3)

            self.assertEqual(mock_run.call_count, 1)
            mock_sleep.assert_not_called()


class TestSlice5SponsorBlockAndMetadata(unittest.TestCase):
    def test_pick_720p_stream_url_and_sponsorblock_parsing_and_cache_isolation(self) -> None:
        payload = {
            "title": "SB Video",
            "channel": "Avenox",
            "duration": 180,
            "formats": [
                {"url": "https://cdn.example/1080.mp4", "height": 1080, "ext": "mp4", "vcodec": "avc1", "protocol": "https"},
                {"url": "https://cdn.example/720.webm", "height": 720, "ext": "webm", "vcodec": "vp9", "protocol": "https"},
                {"url": "https://cdn.example/720.mp4", "height": 720, "ext": "mp4", "vcodec": "avc1", "protocol": "https", "tbr": 1200},
                {"url": "https://cdn.example/audio.m4a", "ext": "m4a", "vcodec": "none", "protocol": "https"},
            ],
            "sponsorblock_chapters": [
                {"category": "sponsor", "start_time": 20.0, "end_time": 50.0, "title": "[SponsorBlock]: Sponsor"}
            ],
            "chapters": [
                {"title": "Intro", "start_time": 0.0, "end_time": 20.0},
                {"title": "[SponsorBlock]: Self Promotion", "start_time": 55.0, "end_time": 70.0},
                {"title": "Deep Dive", "start_time": 70.0, "end_time": 180.0},
            ],
        }
        self.assertEqual(_pick_720p_stream_url(payload), "https://cdn.example/720.mp4")

        meta = parse_yt_dlp_metadata("sbVid000001", payload)
        self.assertEqual(meta.stream_url, "https://cdn.example/720.mp4")
        self.assertEqual([c.title for c in meta.chapters], ["Intro", "Deep Dive"])
        self.assertEqual(len(meta.sponsor_segments), 2)
        self.assertEqual(meta.sponsor_segments[0].category, "sponsor")
        self.assertEqual(meta.sponsor_segments[1].category, "self promotion")

        with tempfile.TemporaryDirectory() as tmp:
            cache = LocalCache(Path(tmp), enabled=True)
            fake_proc = SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")
            with (
                patch("youtube_to_md.metadata._find_yt_dlp_cmd", return_value=["yt-dlp"]),
                patch("youtube_to_md.metadata.subprocess.run", return_value=fake_proc) as mock_run,
            ):
                fetched_sb = fetch_video_metadata(
                    "sbVid000001",
                    "https://www.youtube.com/watch?v=sbVid000001",
                    cache=cache,
                    sponsorblock_categories=("sponsor", "selfpromo"),
                )
            cmd = mock_run.call_args.args[0]
            self.assertIn("--sponsorblock-mark", cmd)
            self.assertEqual(cmd[cmd.index("--sponsorblock-mark") + 1], "sponsor,selfpromo")
            self.assertEqual(fetched_sb.stream_url, "https://cdn.example/720.mp4")

            # stream_url must NOT be persisted in cache JSON; non-SB metadata cache key must stay isolated
            sb_files = list((Path(tmp) / "sbVid000001").glob("metadata_sb_*.json"))
            self.assertEqual(len(sb_files), 1)
            raw_cached = json.loads(sb_files[0].read_text(encoding="utf-8"))
            self.assertNotIn("stream_url", raw_cached)
            self.assertIsNone(cache.get_json("sbVid000001", "metadata"))

            # Cache hit rebuilds stream_url as empty string
            with patch("youtube_to_md.metadata._find_yt_dlp_cmd", return_value=["yt-dlp"]) as mock_cmd:
                hit = fetch_video_metadata(
                    "sbVid000001",
                    "https://www.youtube.com/watch?v=sbVid000001",
                    cache=cache,
                    sponsorblock_categories=("sponsor", "selfpromo"),
                )
                mock_cmd.assert_not_called()
            self.assertEqual(hit.stream_url, "")
            self.assertEqual(len(hit.sponsor_segments), 2)

    def test_filter_sponsor_segments_and_metadata_propagation(self) -> None:
        sponsors = [SponsorSegment(category="sponsor", start_seconds=20.0, end_seconds=50.0)]
        segs = [
            TranscriptSegment(5.0, 4.0, "Real intro content."),
            TranscriptSegment(22.0, 6.0, "Today's video is sponsored by Acme."),
            TranscriptSegment(48.0, 4.0, "Check the link below for 20% off."),
            TranscriptSegment(55.0, 5.0, "Back to technical architecture."),
        ]
        kept, removed = filter_sponsor_segments(segs, sponsors)
        self.assertEqual(removed, 2)
        self.assertEqual([s.text for s in kept], ["Real intro content.", "Back to technical architecture."])

        meta = parse_yt_dlp_metadata(
            "sbTx0000001",
            {
                "title": "Tx SB",
                "channel": "Ch",
                "duration": 90,
                "sponsorblock_chapters": [{"category": "sponsor", "start_time": 20, "end_time": 40}],
            },
        )
        with patch(
            "youtube_to_md.transcript.fetch_live_transcript",
            return_value=VideoData("sbTx0000001", "https://www.youtube.com/watch?v=sbTx0000001", "Tx SB", "Ch", 90.0, segs),
        ):
            vd = fetch_transcript_with_fallback(
                "sbTx0000001",
                "https://www.youtube.com/watch?v=sbTx0000001",
                metadata=meta,
                backend="yt-api",
            )
        self.assertEqual(len(vd.sponsor_segments), 1)


class TestSlice5FramesAndDedup(unittest.TestCase):
    def test_select_target_keyframes_avoids_sponsors(self) -> None:
        chapters = [
            ChapterInfo("Intro", 0.0, 20.0),
            ChapterInfo("Sponsor Read", 20.0, 50.0),
            ChapterInfo("Mixed Chapter", 50.0, 100.0),
        ]
        sponsors = [
            SponsorSegment("sponsor", 20.0, 50.0),
            SponsorSegment("selfpromo", 50.0, 60.0),
        ]
        video = VideoData(
            video_id="kfSb0000001",
            canonical_url="https://www.youtube.com/watch?v=kfSb0000001",
            title="Sponsor Avoidance",
            channel="Ch",
            duration_seconds=100.0,
            chapters=chapters,
        )
        targets = select_target_keyframes(video, max_frames=10, sponsor_segments=sponsors)
        captions = [t.caption for t in targets]
        self.assertEqual(captions, ["Intro", "Mixed Chapter"])
        self.assertEqual(targets[0].timestamp_seconds, 4.0)
        # 54.0 overlaps [50, 60] -> shifted to 62.0
        self.assertEqual(targets[1].timestamp_seconds, 62.0)

    def test_extract_video_frames_reuses_disk_cache_without_ffmpeg(self) -> None:
        video = VideoData(
            video_id="reuse000001",
            canonical_url="https://www.youtube.com/watch?v=reuse000001",
            title="Reuse",
            channel="Ch",
            duration_seconds=60.0,
            chapters=[ChapterInfo("Start", 0.0, 60.0)],
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            png = out_dir / "assets" / "reuse000001" / "00_04.png"
            png.parent.mkdir(parents=True, exist_ok=True)
            png.write_bytes(b"fake-png-bytes")

            with (
                patch("youtube_to_md.frames.shutil.which", return_value="ffmpeg"),
                patch("youtube_to_md.frames.subprocess.run") as mock_subproc,
                patch("youtube_to_md.frames._resolve_stream_url") as mock_resolve,
            ):
                frames = extract_video_frames(video, out_dir, force=False, dedup=False)

            self.assertEqual(len(frames), 1)
            self.assertEqual(frames[0].relative_path, "assets/reuse000001/00_04.png")
            mock_subproc.assert_not_called()
            mock_resolve.assert_not_called()

    def test_single_frame_retry_and_zero_frame_fallback_rule(self) -> None:
        video = VideoData(
            video_id="retryFrm001",
            canonical_url="https://www.youtube.com/watch?v=retryFrm001",
            title="Retry",
            channel="Ch",
            duration_seconds=80.0,
            chapters=[ChapterInfo("Ch1", 0.0, 40.0), ChapterInfo("Ch2", 40.0, 80.0)],
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            call_counts: dict[str, int] = {}

            def _fake_subproc(cmd, **kwargs):
                out_arg = str(cmd[-1])
                if out_arg.endswith("00_04.png"):
                    call_counts[out_arg] = call_counts.get(out_arg, 0) + 1
                    if call_counts[out_arg] == 1:
                        raise subprocess.TimeoutExpired(cmd=cmd, timeout=15)
                    Path(out_arg).write_bytes(b"ok-png-1")
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                # Second frame fails both attempts -> 1/2 succeeds (>=1), so NO full download fallback!
                return SimpleNamespace(returncode=1, stdout="", stderr="err")

            with (
                patch("youtube_to_md.frames.shutil.which", return_value="ffmpeg"),
                patch("youtube_to_md.frames._find_yt_dlp_cmd", return_value=["yt-dlp"]),
                patch("youtube_to_md.frames.subprocess.run", side_effect=_fake_subproc) as mock_run,
            ):
                frames = extract_video_frames(
                    video,
                    out_dir,
                    stream_url="https://cdn.example/720.mp4",
                    max_workers=2,
                    dedup=False,
                )

            self.assertEqual(len(frames), 1)
            self.assertEqual(frames[0].relative_path, "assets/retryFrm001/00_04.png")
            # Confirm no yt-dlp full download command was invoked
            invoked_bins = [c.args[0][0] for c in mock_run.call_args_list]
            self.assertNotIn("yt-dlp", invoked_bins)
            # Confirm -vf scale='min(1280,iw)':-2 and -compression_level 6 were used
            first_cmd = mock_run.call_args_list[0].args[0]
            self.assertIn("scale='min(1280,iw)':-2", first_cmd)
            self.assertIn("-compression_level", first_cmd)

        # When 0 stream-seek frames succeed, full 720p download fallback MUST trigger
        with tempfile.TemporaryDirectory() as tmp2:
            out_dir2 = Path(tmp2)

            def _zero_then_dl(cmd, **kwargs):
                if cmd[0] == "yt-dlp":
                    # Write downloaded file to temp dir (-o <tmp>/%(id)s.%(ext)s)
                    out_tpl = cmd[cmd.index("-o") + 1]
                    dl_file = Path(out_tpl.replace("%(id)s.%(ext)s", "retryFrm001.mp4"))
                    dl_file.write_bytes(b"mp4")
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                in_src = cmd[cmd.index("-i") + 1]
                if in_src.startswith("https://"):
                    return SimpleNamespace(returncode=1, stdout="", stderr="403")
                Path(cmd[-1]).write_bytes(b"from-local-dl")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with (
                patch("youtube_to_md.frames.shutil.which", return_value="ffmpeg"),
                patch("youtube_to_md.frames._find_yt_dlp_cmd", return_value=["yt-dlp"]),
                patch("youtube_to_md.frames.subprocess.run", side_effect=_zero_then_dl) as mock_dl_run,
            ):
                frames2 = extract_video_frames(
                    video,
                    out_dir2,
                    stream_url="https://cdn.example/720.mp4",
                    max_workers=2,
                    dedup=False,
                )

            self.assertEqual(len(frames2), 2)
            self.assertTrue(any(c.args[0][0] == "yt-dlp" for c in mock_dl_run.call_args_list))

    def test_dhash_hamming_and_deduplicate_frames(self) -> None:
        self.assertEqual(hamming_distance(0b1010, 0b1001), 2)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            assets = out_dir / "assets" / "dhash000001"
            assets.mkdir(parents=True)
            p1 = assets / "00_04.png"
            p2 = assets / "00_20.png"
            p3 = assets / "00_40.png"
            for p in (p1, p2, p3):
                p.write_bytes(b"png")

            # Build raw 9x8 grayscale gradients for compute_frame_dhash
            row_asc = bytes(range(10, 100, 10))  # strictly ascending -> all 1 bits
            raw_asc = row_asc * 8
            with patch(
                "youtube_to_md.frames.subprocess.run",
                return_value=SimpleNamespace(returncode=0, stdout=raw_asc, stderr=b""),
            ):
                h_asc = compute_frame_dhash(p1, "ffmpeg")
            self.assertEqual(h_asc, (1 << 64) - 1)

            frames = [
                ExtractedFrame(4.0, "Slide A", "assets/dhash000001/00_04.png"),
                ExtractedFrame(20.0, "Slide A again", "assets/dhash000001/00_20.png"),
                ExtractedFrame(40.0, "Slide B", "assets/dhash000001/00_40.png"),
            ]
            # p1=0x0, p2=0x3 (distance 2 <= 6 -> drop), p3=0xFFFFFFFFFFFFFFFF (distance 64 -> keep)
            hashes = {p1: 0, p2: 0b11, p3: (1 << 64) - 1}
            with patch(
                "youtube_to_md.frames.compute_frame_dhash",
                side_effect=lambda path, _exe: hashes[path],
            ):
                deduped = deduplicate_frames(frames, out_dir, ffmpeg_exe="ffmpeg", threshold=6)

            self.assertEqual([f.relative_path for f in deduped], [
                "assets/dhash000001/00_04.png",
                "assets/dhash000001/00_40.png",
            ])


class TestSlice5AnalyzerParallelAndCache(unittest.TestCase):
    def test_parallel_vlm_order_partial_resilience_and_fingerprint_invalidation(self) -> None:
        video = VideoData(
            video_id="vlmPar00001",
            canonical_url="https://www.youtube.com/watch?v=vlmPar00001",
            title="Parallel VLM",
            channel="Ch",
            duration_seconds=120.0,
            segments=[TranscriptSegment(0.0, 10.0, "Merhaba arkadaşlar burada mimari anlatılıyor.")],
        )
        frames = [
            ExtractedFrame(float(i * 10 + 4), f"Frame {i}", f"assets/vlmPar00001/00_{i * 10 + 4:02d}.png")
            for i in range(6)  # 2 VLM batches (4 + 2)
        ]

        tr_rule = _language_rule("tr")
        self.assertIn("über", tr_rule)
        self.assertIn("агент", tr_rule)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            for f in frames:
                fp = out_dir / f.relative_path
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_bytes(b"png")
            cache = LocalCache(out_dir / ".cache", enabled=True)

            captured_synth_prompts: list[str] = []

            def _fake_opencode(prompt: str, model: str, cwd: Path, files=None, timeout=300, **kwargs):
                if model == DEFAULT_VLM_MODEL:
                    # Batch 2 (2 files) fails; Batch 1 (4 files) succeeds
                    if files and len(files) == 2:
                        raise RuntimeError("Simulated VLM batch 2 outage")
                    return "- `assets/vlmPar00001/00_04.png` ([00:04]) | STATUS: INFORMATIVE\n  - Slide 1"
                captured_synth_prompts.append(prompt)
                return "### 1. Özet\n\nAnaliz metni.\n```json\n{\"tags\": [\"mimari\"]}\n```"

            with (
                patch("youtube_to_md.analyzer.is_opencode_available", return_value=True),
                patch("youtube_to_md.analyzer.run_opencode_prompt", side_effect=_fake_opencode) as mock_oc,
            ):
                res = analyze_video_with_opencode(
                    video,
                    frames,
                    out_dir,
                    mode="visual-code",
                    cache=cache,
                    output_language="tr",
                    vlm_workers=2,
                    progress=False,
                )

            self.assertIsNotNone(res)
            self.assertEqual(res.markdown_body, "### 1. Özet\n\nAnaliz metni.")
            self.assertIn("AT MOST ONCE", captured_synth_prompts[0])
            self.assertIn("Slide 1", captured_synth_prompts[0])
            self.assertIn("[VLM batch 2 unavailable:", captured_synth_prompts[0])
            # 2 VLM batches + 1 synth = 3 calls
            self.assertEqual(mock_oc.call_count, 3)

            # Re-run with unchanged transcript+frames hits cache (0 new calls)
            with (
                patch("youtube_to_md.analyzer.is_opencode_available", return_value=True),
                patch("youtube_to_md.analyzer.run_opencode_prompt", side_effect=_fake_opencode) as mock_hit,
            ):
                res_cached = analyze_video_with_opencode(
                    video, frames, out_dir, mode="visual-code", cache=cache, output_language="tr", progress=False
                )
            self.assertEqual(res_cached.markdown_body, res.markdown_body)
            mock_hit.assert_not_called()

            # Mutate transcript -> fingerprint changes -> cache invalidates -> synth runs again
            video_changed = VideoData(
                video_id="vlmPar00001",
                canonical_url="https://www.youtube.com/watch?v=vlmPar00001",
                title="Parallel VLM",
                channel="Ch",
                duration_seconds=120.0,
                segments=[TranscriptSegment(0.0, 10.0, "Güncellenmiş whisper transkripti.")],
            )
            with (
                patch("youtube_to_md.analyzer.is_opencode_available", return_value=True),
                patch("youtube_to_md.analyzer.run_opencode_prompt", side_effect=_fake_opencode) as mock_inv,
            ):
                analyze_video_with_opencode(
                    video_changed, frames, out_dir, mode="visual-code", cache=cache, output_language="tr", progress=False
                )
            # Batch 1 VLM cache still valid (same fr_fp), batch 2 re-tried (was not cached), synth re-run -> 2 calls
            self.assertEqual(mock_inv.call_count, 2)

    def test_map_reduce_cross_cache_and_batch_isolation(self) -> None:
        videos = [
            VideoData(
                video_id=f"mrVid{i:06d}",
                canonical_url=f"https://www.youtube.com/watch?v=mrVid{i:06d}",
                title=f"Video {i}",
                channel="Ch",
                duration_seconds=60.0,
                segments=[TranscriptSegment(0.0, 5.0, f"Topic {i}")],
            )
            for i in range(12)
        ]
        analyses = {
            v.video_id: AnalysisResult(markdown_body=f"Summary {v.video_id}", model_used=DEFAULT_SYNTH_MODEL)
            for v in videos
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cache = LocalCache(out_dir / ".cache", enabled=True)
            calls: list[str] = []

            def _fake_synth(prompt: str, model: str, cwd: Path, timeout=450, **kwargs):
                calls.append(prompt[:40])
                if "Batch 2 of" in prompt:
                    raise RuntimeError("Transient failure in batch 2")
                if "final Reduce" in prompt:
                    return "Reduced Cross Report"
                return "Mapped Batch 1"

            with (
                patch("youtube_to_md.analyzer.is_opencode_available", return_value=True),
                patch("youtube_to_md.analyzer.run_opencode_prompt", side_effect=_fake_synth),
            ):
                out1 = synthesize_videos_with_opencode(videos, analyses, out_dir, output_language="en", cache=cache)

            self.assertEqual(out1, "Reduced Cross Report")
            # Batch 1 succeeded, Batch 2 failed gracefully, Reduce succeeded
            self.assertEqual(len(calls), 3)
            cross_files = list((out_dir / ".cache" / "_cross").glob("opencode_*.json"))
            self.assertEqual(len(cross_files), 2)  # map batch 1 + final reduce

            # On second call with Batch 1 cached, Batch 2 still retries, and Reduce hits cache once Batch 1 alone is mapped
            calls.clear()
            with (
                patch("youtube_to_md.analyzer.is_opencode_available", return_value=True),
                patch("youtube_to_md.analyzer.run_opencode_prompt", side_effect=_fake_synth),
            ):
                out2 = synthesize_videos_with_opencode(videos, analyses, out_dir, output_language="en", cache=cache)
            self.assertEqual(out2, "Reduced Cross Report")
            # Only uncached Batch 2 attempted! Batch 1 and Reduce both served from _cross cache.
            self.assertEqual(len(calls), 1)


class TestSlice5FormatterAndVaultConcepts(unittest.TestCase):
    def test_dedup_inline_frames_and_clean_turkish_prose(self) -> None:
        raw_md = (
            "### 1. Giriş\n\n"
            "Video,Claude ve `kod,ornek` ile [Bağlantı](https://site.com/a,b) anlatılır.\n\n"
            "![00:10 - İlk](assets/vid1/00_10.png)\n\n"
            "### 2. Tekrar\n\n"
            "![00:10 - Tekrar](assets/vid1/00_10.png)\n\n"
            "```markdown\n"
            "![00:10 - Kod Bloğu İçi](assets/vid1/00_10.png)\n"
            "Video,Claude\n"
            "```\n"
        )
        deduped = deduplicate_inline_frame_embeds(raw_md)
        self.assertEqual(deduped.count("assets/vid1/00_10.png"), 2)  # 1 outside fence + 1 inside fence
        cleaned = clean_turkish_prose(deduped)
        self.assertIn("Video, Claude ve `kod,ornek` ile [Bağlantı](https://site.com/a,b)", cleaned)
        self.assertIn("Video,Claude", cleaned.split("```markdown")[1])

    def test_load_vault_concepts_resolves_wikilinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            idx_path = Path(tmp) / "index.md"
            idx_path.write_text(
                "# Bilgi Dizini\n"
                "- [Ajan Mimarisi](concepts/ajan-mimarisi.md)\n"
                "- [Yapay Zekâ Güvenliği](concepts/yapay-zeka-guvenligi.md)\n"
                "- [External](https://example.com)\n",
                encoding="utf-8",
            )
            concepts = load_vault_concepts(idx_path)
            self.assertEqual(concepts["ajan mimarisi"], "Ajan Mimarisi")
            self.assertEqual(concepts["yapay-zeka-guvenligi"], "Yapay Zekâ Güvenliği")
            self.assertEqual(load_vault_concepts(Path(tmp) / "missing.md"), {})

            video = VideoData(
                video_id="vaultLnk001",
                canonical_url="https://www.youtube.com/watch?v=vaultLnk001",
                title="Ajanlar",
                channel="Bilig",
                duration_seconds=60.0,
            )
            analysis = AnalysisResult(
                markdown_body="### 1. Özet\n\nVideo,Claude notu.",
                semantic_tags=["ajan mimarisi", "yapay zeka guvenligi", "yeni-kavram"],
            )
            md = render_video_note(
                video,
                mode="knowledge",
                analysis=analysis,
                vault_preset="bilig",
                ui_language="tr",
                vault_concepts=concepts,
            )
            self.assertIn("[[Ajan Mimarisi]], [[Yapay Zekâ Güvenliği]], [[yeni-kavram]]", md)
            self.assertIn("Video, Claude notu.", md)


class TestSlice5CliFlags(unittest.TestCase):
    def test_archive_skip_and_append_plus_enhanced_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "out"
            archive = tmp_path / "archive.txt"
            archive.write_text("dQw4w9WgXcQ\n", encoding="utf-8")

            import io
            from contextlib import redirect_stdout

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_dry = main(
                    [
                        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                        "https://www.youtube.com/watch?v=jNQXAC9IVRw",
                        "--archive-file",
                        str(archive),
                        "--skip-sponsors",
                        "--workers",
                        "2",
                        "--dry-run",
                    ]
                )
            self.assertEqual(rc_dry, 0)
            dry_out = buf.getvalue()
            self.assertIn("Dry-run summary:", dry_out)
            self.assertIn("skip_sponsors=True", dry_out)
            self.assertIn("archive_skipped=1", dry_out)
            self.assertIn("strategy=single", dry_out)

            # Live-mocked fixture run skips archived dQw4w9WgXcQ and processes + archives jNQXAC9IVRw
            fx_dir = ROOT / "tests" / "fixtures"
            rc = main(
                [
                    "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                    "https://www.youtube.com/watch?v=jNQXAC9IVRw",
                    "--fixture-dir",
                    str(fx_dir),
                    "--archive-file",
                    str(archive),
                    "--out-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertFalse((out_dir / "dQw4w9WgXcQ-python-packaging-and-cli-design.md").exists())
            self.assertTrue((out_dir / "jNQXAC9IVRw-structured-knowledge-notes-in-markdown.md").exists())
            self.assertEqual(load_archive_ids(archive), {"dQw4w9WgXcQ", "jNQXAC9IVRw"})

    def test_auto_max_frames_and_workers_preserve_order(self) -> None:
        from youtube_to_md.metadata import VideoMetadata

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            seen_max_frames: list[int] = []

            def _fake_meta(vid, url, cache=None, sponsorblock_categories=()):
                count = 13 if vid == "autoCh13001" else 20
                chapters = [ChapterInfo(f"C{i}", float(i * 10), float((i + 1) * 10)) for i in range(count)]
                return VideoMetadata(video_id=vid, title=f"Title {vid}", channel="Ch", duration_seconds=float(count * 10), chapters=chapters)

            def _fake_tx(vid, url, metadata=None, **kwargs):
                return VideoData(
                    video_id=vid,
                    canonical_url=url,
                    title=metadata.title,
                    channel=metadata.channel,
                    duration_seconds=metadata.duration_seconds,
                    segments=[TranscriptSegment(0.0, 5.0, f"Segment for {vid}")],
                    chapters=metadata.chapters,
                )

            def _fake_extract(video, out_dir, hints=None, max_frames=10, **kwargs):
                seen_max_frames.append(max_frames)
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
                        "autoCh13001",
                        "autoCh20001",
                        "--mode",
                        "visual-code",
                        "--llm-provider",
                        "none",
                        "--workers",
                        "2",
                        "--no-cache",
                        "--out-dir",
                        str(out_dir),
                    ]
                )

            self.assertEqual(rc, 0)
            # 13 chapters -> 13 frames, 20 chapters -> capped at 16
            self.assertEqual(sorted(seen_max_frames), [13, 16])
            cross = (out_dir / "cross-video-synthesis.md").read_text(encoding="utf-8")
            # Input order preserved in cross-video synthesis regardless of worker completion order
            self.assertLess(cross.index("autoCh13001"), cross.index("autoCh20001"))

    def test_fast_profile_defaults_and_explicit_overrides(self) -> None:
        from youtube_to_md.metadata import VideoMetadata

        video_meta = VideoMetadata(
            video_id="fastProf001",
            title="Fast Profile",
            channel="Ch",
            duration_seconds=300.0,
            chapters=[ChapterInfo(f"C{i}", float(i * 20), float((i + 1) * 20)) for i in range(12)],
        )
        video_data = VideoData(
            video_id="fastProf001",
            canonical_url="https://www.youtube.com/watch?v=fastProf001",
            title="Fast Profile",
            channel="Ch",
            duration_seconds=300.0,
            segments=[TranscriptSegment(0.0, 5.0, "Hello world")],
            chapters=video_meta.chapters,
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            seen_max: list[int] = []
            seen_synth: list[str] = []

            def _fake_extract(video, out_dir, hints=None, max_frames=10, **kwargs):
                seen_max.append(max_frames)
                return []

            def _fake_analyze(video, frames, out_dir, synth_model="", **kwargs):
                seen_synth.append(synth_model)
                return AnalysisResult(markdown_body="### 1. Özet\n\nTamam.", model_used=synth_model)

            with (
                patch("youtube_to_md.cli.fetch_video_metadata", return_value=video_meta),
                patch("youtube_to_md.cli.fetch_transcript_with_fallback", return_value=video_data),
                patch("youtube_to_md.cli.extract_video_frames", side_effect=_fake_extract),
                patch("youtube_to_md.cli.analyze_video_with_opencode", side_effect=_fake_analyze),
                patch("youtube_to_md.cli.is_opencode_available", return_value=True),
            ):
                rc1 = main(
                    [
                        "fastProf001",
                        "--mode",
                        "visual-code",
                        "--fast",
                        "--no-cache",
                        "--out-dir",
                        str(out_dir),
                    ]
                )
                rc2 = main(
                    [
                        "fastProf001",
                        "--mode",
                        "visual-code",
                        "--fast",
                        "--max-frames",
                        "12",
                        "--synth-model",
                        DEFAULT_SYNTH_MODEL,
                        "--no-cache",
                        "--out-dir",
                        str(out_dir),
                    ]
                )

            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            self.assertEqual(seen_max, [6, 12])
            self.assertEqual(seen_synth, [DEFAULT_VLM_MODEL, DEFAULT_SYNTH_MODEL])


class TestSlice5PolishQuality(unittest.TestCase):
    def test_single_line_transcript_bullets_and_english_filler_stopwords(self) -> None:
        from youtube_to_md.formatter import extract_keywords

        video = VideoData(
            video_id="txLine00001",
            canonical_url="https://www.youtube.com/watch?v=txLine00001",
            title="MiniMax Test",
            channel="Avenox",
            duration_seconds=60.0,
            segments=[
                TranscriptSegment(0.0, 4.0, "I say really like gave\nminimax claude minimax"),
                TranscriptSegment(4.0, 4.0, "really say like\nkubernetes kubernetes"),
            ],
        )
        kw = extract_keywords([video], top_n=4)
        self.assertIn("minimax", kw)
        self.assertIn("kubernetes", kw)
        for filler in ("say", "really", "like", "gave"):
            self.assertNotIn(filler, kw)

        md_tx = render_video_note(video, mode="transcript", ui_language="tr")
        self.assertIn("I say really like gave minimax claude minimax", md_tx)
        self.assertNotIn("gave\nminimax", md_tx)

        md_full = render_video_note(
            video,
            mode="visual-code",
            analysis=AnalysisResult(markdown_body="### 1. Giriş\n\nÖzet."),
            ui_language="tr",
            include_full_transcript=True,
        )
        self.assertIn("really say like kubernetes kubernetes", md_full)
        self.assertNotIn("like\nkubernetes", md_full)

    def test_opencode_prompts_include_strict_mermaid_and_unit_consistency_rules(self) -> None:
        video = VideoData(
            video_id="promptPol01",
            canonical_url="https://www.youtube.com/watch?v=promptPol01",
            title="Model Özeti",
            channel="Avenox",
            duration_seconds=90.0,
            segments=[TranscriptSegment(0.0, 5.0, "Model 428B parametre.")],
        )
        captured: list[str] = []

        def _fake_prompt(prompt: str, model: str, cwd: Path, files=None, timeout=300, **kwargs):
            captured.append(prompt)
            return "### 1. Giriş\n\nMetin."

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            frame_file = out_dir / "assets" / "promptPol01" / "00_04.png"
            frame_file.parent.mkdir(parents=True, exist_ok=True)
            frame_file.write_bytes(b"png")
            frames = [ExtractedFrame(4.0, "Kart", "assets/promptPol01/00_04.png")]

            with (
                patch("youtube_to_md.analyzer.is_opencode_available", return_value=True),
                patch("youtube_to_md.analyzer.run_opencode_prompt", side_effect=_fake_prompt),
            ):
                analyze_video_with_opencode(
                    video,
                    frames,
                    out_dir,
                    mode="visual-code",
                    output_language="tr",
                    progress=False,
                )

        self.assertEqual(len(captured), 2)
        vlm_p, synth_p = captured
        self.assertIn("B/M/K", vlm_p)
        self.assertIn("ONLY when the video genuinely presents a multi-step architecture", synth_p)
        self.assertIn("428B", synth_p)
        self.assertIn("Evrİm", synth_p)


class TestSlice5PublicOnboarding(unittest.TestCase):
    def test_provider_fallback_notices_printed_to_stderr(self) -> None:
        import io
        from contextlib import redirect_stderr
        from youtube_to_md.metadata import VideoMetadata

        video_meta = VideoMetadata(
            video_id="onboard0001",
            title="Onboarding Notice",
            channel="Ch",
            duration_seconds=60.0,
        )
        video_data = VideoData(
            video_id="onboard0001",
            canonical_url="https://www.youtube.com/watch?v=onboard0001",
            title="Onboarding Notice",
            channel="Ch",
            duration_seconds=60.0,
            segments=[TranscriptSegment(0.0, 5.0, "Sample transcript line")],
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            err_none = io.StringIO()
            with (
                patch("youtube_to_md.cli.fetch_video_metadata", return_value=video_meta),
                patch("youtube_to_md.cli.fetch_transcript_with_fallback", return_value=video_data),
                patch("youtube_to_md.cli.is_opencode_available", return_value=False),
                patch("youtube_to_md.cli.is_gemini_available", return_value=False),
                redirect_stderr(err_none),
            ):
                rc_none = main(["onboard0001", "--mode", "knowledge", "--no-cache", "--out-dir", str(out_dir)])
            self.assertEqual(rc_none, 0)
            self.assertIn("No LLM provider configured", err_none.getvalue())

            err_gem = io.StringIO()
            with (
                patch("youtube_to_md.cli.fetch_video_metadata", return_value=video_meta),
                patch("youtube_to_md.cli.fetch_transcript_with_fallback", return_value=video_data),
                patch("youtube_to_md.cli.is_opencode_available", return_value=False),
                patch("youtube_to_md.cli.is_gemini_available", return_value=True),
                patch(
                    "youtube_to_md.cli.analyze_video_with_gemini",
                    return_value=AnalysisResult(markdown_body="### 1. Özet\n\nGemini.", model_used="gemini-4-hydrogen"),
                ),
                redirect_stderr(err_gem),
            ):
                rc_gem = main(["onboard0001", "--mode", "knowledge", "--no-cache", "--out-dir", str(out_dir)])
            self.assertEqual(rc_gem, 0)
            self.assertIn("falling back to Gemini API", err_gem.getvalue())

    def test_bilig_vault_dir_env_overrides_out_dir_and_index(self) -> None:
        import os
        from youtube_to_md.metadata import VideoMetadata

        with tempfile.TemporaryDirectory() as tmp:
            vault_root = Path(tmp) / "custom-bilig"
            idx = vault_root / "knowledge" / "index.md"
            idx.parent.mkdir(parents=True, exist_ok=True)
            idx.write_text("- [Ajan Ekibi](concepts/ajan-ekibi.md)\n", encoding="utf-8")

            video_meta = VideoMetadata(
                video_id="biligEnv001",
                title="Bilig Env Test",
                channel="Ch",
                duration_seconds=60.0,
            )
            video_data = VideoData(
                video_id="biligEnv001",
                canonical_url="https://www.youtube.com/watch?v=biligEnv001",
                title="Bilig Env Test",
                channel="Ch",
                duration_seconds=60.0,
                segments=[TranscriptSegment(0.0, 5.0, "Merhaba ajan ekibi")],
            )

            with (
                patch.dict(os.environ, {"BILIG_VAULT_DIR": str(vault_root)}),
                patch("youtube_to_md.cli.fetch_video_metadata", return_value=video_meta),
                patch("youtube_to_md.cli.fetch_transcript_with_fallback", return_value=video_data),
                patch("youtube_to_md.cli.is_opencode_available", return_value=False),
                patch("youtube_to_md.cli.is_gemini_available", return_value=False),
                patch("youtube_to_md.formatter.extract_keywords", return_value=["ajan ekibi"]),
            ):
                rc = main(["biligEnv001", "--vault-preset", "bilig", "--no-llm", "--no-cache"])

            self.assertEqual(rc, 0)
            expected_note = vault_root / "📥 000-Inbox" / "YouTube" / "biligEnv001-bilig-env-test.md"
            self.assertTrue(expected_note.is_file())
            content = expected_note.read_text(encoding="utf-8")
            self.assertIn("[[Ajan Ekibi]]", content)


if __name__ == "__main__":
    unittest.main()
