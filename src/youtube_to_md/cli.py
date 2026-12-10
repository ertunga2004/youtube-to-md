"""Command-line interface for youtube-to-md."""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from youtube_to_md.analyzer import (
    AnalysisResult,
    analyze_video_with_gemini,
    analyze_video_with_opencode,
    detect_primary_language,
    is_gemini_available,
    synthesize_videos_with_gemini,
    synthesize_videos_with_opencode,
)
from youtube_to_md.audio_transcribe import DEFAULT_GEMINI_MODEL
from youtube_to_md.opencode_runner import (
    DEFAULT_SYNTH_MODEL,
    DEFAULT_VLM_MODEL,
    find_opencode_executable,
    is_opencode_available,
)
from youtube_to_md.cache import LocalCache, append_archive_id, load_archive_ids
from youtube_to_md.formatter import (
    FailedVideo,
    load_vault_concepts,
    note_filename,
    render_cross_video_note,
    render_video_note,
    write_note_atomic,
)
from youtube_to_md.frames import ExtractedFrame, extract_video_frames
from youtube_to_md.metadata import (
    _find_yt_dlp_cmd,
    expand_playlist_urls,
    fetch_video_metadata,
    probe_local_media_metadata,
)
from youtube_to_md.transcript import (
    TranscriptFetchError,
    VideoData,
    fetch_from_fixture,
    fetch_local_transcript,
    fetch_transcript_with_fallback,
    filter_segments_by_window,
    filter_sponsor_segments,
)
from youtube_to_md.urls import (
    LOCAL_AUDIO_EXTENSIONS,
    VideoTarget,
    extract_playlist_url,
    is_playlist_url,
    load_urls_from_file,
    parse_timecode,
    parse_video_target,
)


def _load_dotenv_if_present() -> None:
    """Load key=value pairs from .env without overriding existing environment variables."""
    candidates = [Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"]
    seen: set[Path] = set()
    for env_path in candidates:
        resolved = env_path.resolve()
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        try:
            for raw_line in resolved.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key:
                    os.environ.setdefault(key, val)
        except OSError:
            continue


def run_doctor(cache_dir: Path = Path(".yt2md_cache")) -> int:
    """Verify local runtime tools, optional keys, and cache writability without network calls."""
    required_ok = True

    print(f"[OK] python: {sys.version.split()[0]} ({sys.executable})")

    ffmpeg_exe = shutil.which("ffmpeg")
    if ffmpeg_exe:
        print(f"[OK] ffmpeg: {ffmpeg_exe}")
    else:
        print("[MISSING] ffmpeg: required for frame extraction and local audio decoding")
        required_ok = False

    ffprobe_exe = shutil.which("ffprobe")
    if ffprobe_exe:
        print(f"[OK] ffprobe: {ffprobe_exe}")
    else:
        print("[WARN] ffprobe: not found (local media metadata falls back to defaults)")

    yt_dlp_cmd = _find_yt_dlp_cmd()
    if yt_dlp_cmd:
        print(f"[OK] yt-dlp: {' '.join(yt_dlp_cmd)}")
    else:
        print("[WARN] yt-dlp: not found (YouTube metadata/stream-seek unavailable)")

    opencode_exe = find_opencode_executable()
    if opencode_exe:
        print(f"[OK] opencode: {opencode_exe}")
    else:
        print("[WARN] opencode: not found (default NVIDIA NIM backend unavailable)")

    has_gemini = bool(os.environ.get("GEMINI_API_KEY"))
    print(f"[{'OK' if has_gemini else 'INFO'}] GEMINI_API_KEY: {'set' if has_gemini else 'not set'}")

    has_nvidia = bool(os.environ.get("NVIDIA_API_KEY"))
    print(f"[{'OK' if has_nvidia else 'INFO'}] NVIDIA_API_KEY: {'set' if has_nvidia else 'not set'}")

    has_whisper = importlib.util.find_spec("faster_whisper") is not None
    print(
        f"[{'OK' if has_whisper else 'INFO'}] faster_whisper: "
        f"{'installed' if has_whisper else 'not installed'}"
    )

    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        probe = cache_dir / f".doctor_probe_{os.getpid()}.tmp"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        print(f"[OK] cache_dir writable: {cache_dir.resolve()}")
    except OSError as exc:
        print(f"[FAIL] cache_dir not writable ({cache_dir}): {exc}")
        required_ok = False

    return 0 if required_ok else 1


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="yt2md",
        description="Convert public YouTube URLs into UTF-8 structured Markdown knowledge notes.",
    )
    parser.add_argument(
        "urls",
        nargs="*",
        help="One or more YouTube URLs, playlist URLs, or 11-character video IDs.",
    )
    parser.add_argument(
        "--url-file",
        type=Path,
        default=None,
        help="Path to a UTF-8 text file containing one YouTube URL per line.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory where Markdown notes will be written (default: ./output, or Bilig inbox with --vault-preset bilig).",
    )
    parser.add_argument(
        "--fixture-dir",
        type=Path,
        default=None,
        help="Optional local fixture directory for deterministic offline execution.",
    )
    parser.add_argument(
        "--mode",
        choices=["knowledge", "transcript", "visual-code"],
        default="knowledge",
        help="Output note mode (default: knowledge).",
    )
    parser.add_argument(
        "--transcript-backend",
        choices=["auto", "yt-api", "markitdown", "whisper"],
        default="auto",
        help="Transcript extraction strategy (default: auto).",
    )
    parser.add_argument(
        "--whisper-model",
        default="small",
        help="faster-whisper model size when using audio transcription (default: small).",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Preferred transcript/Whisper language code (e.g. tr, en).",
    )
    parser.add_argument(
        "--llm-provider",
        choices=["opencode", "gemini", "none"],
        default="opencode",
        help="Multimodal LLM backend (default: opencode using NVIDIA NIM).",
    )
    parser.add_argument(
        "--vlm-model",
        default=DEFAULT_VLM_MODEL,
        help=f"OpenCode NVIDIA VLM model for screenshot inspection (default: {DEFAULT_VLM_MODEL}).",
    )
    parser.add_argument(
        "--synth-model",
        default=None,
        help=f"OpenCode NVIDIA model for full-timeline synthesis (default: {DEFAULT_SYNTH_MODEL}; uses --vlm-model when --fast is set).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Faster cold multimodal profile: cap auto frames at 6 and synthesize with --vlm-model unless overridden.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum PNG keyframes extracted per video (default: auto up to 16 for chaptered videos, 6 with --fast, else 10).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Maximum concurrent video workers for multi-video runs (default: 2).",
    )
    parser.add_argument(
        "--frame-workers",
        type=int,
        default=4,
        help="Maximum concurrent ffmpeg frame extraction workers per video (default: 4).",
    )
    parser.add_argument(
        "--vlm-workers",
        type=int,
        default=3,
        help="Maximum concurrent OpenCode VLM batch workers per video (default: 3).",
    )
    parser.add_argument(
        "--skip-sponsors",
        action="store_true",
        help="Skip SponsorBlock sponsor/selfpromo/interaction segments from transcripts and keyframes.",
    )
    parser.add_argument(
        "--no-dedup-frames",
        action="store_true",
        help="Disable perceptual dHash frame deduplication.",
    )
    parser.add_argument(
        "--archive-file",
        type=Path,
        default=None,
        help="Path to processed video ID archive file (skips already archived IDs).",
    )
    parser.add_argument(
        "--vault-index",
        type=Path,
        default=None,
        help="Path to vault concept index Markdown file for wikilink resolution.",
    )
    parser.add_argument(
        "--no-full-transcript",
        action="store_true",
        help="Omit collapsible full timestamped transcript from knowledge/visual-code notes.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_GEMINI_MODEL,
        help=f"Gemini model when --llm-provider gemini is used (default: {DEFAULT_GEMINI_MODEL}).",
    )
    parser.add_argument(
        "--extract-frames",
        action="store_true",
        help="Extract PNG keyframes with ffmpeg and embed them in Markdown.",
    )
    parser.add_argument(
        "--no-frames",
        action="store_true",
        help="Disable automatic frame extraction even in visual-code mode.",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable Gemini multimodal analysis and use deterministic local formatting.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable local metadata/transcript/analysis caching.",
    )
    parser.add_argument(
        "--vault-preset",
        choices=["none", "obsidian", "bilig"],
        default="none",
        help="Format frontmatter/links for Obsidian or Bilig vault (default: none).",
    )
    parser.add_argument(
        "--download-fallback",
        action="store_true",
        help="Fall back to temporary yt-dlp download + Gemini Files API if public URL analysis fails.",
    )
    parser.add_argument(
        "--expand-playlist",
        action="store_true",
        help="Expand watch?v=...&list=... URLs as full playlists instead of single videos.",
    )
    parser.add_argument(
        "--reverse-playlist",
        action="store_true",
        help="Process expanded playlist entries in reverse order (e.g. newest to oldest).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".yt2md_cache"),
        help="Directory for local JSON cache (default: .yt2md_cache).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse inputs and report planned work without fetching transcripts or writing files.",
    )
    parser.add_argument(
        "--prompt-url",
        action="store_true",
        help="Prompt interactively for a single YouTube URL or video ID on stdin.",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Run local dependency, environment, and cache-dir pre-flight checks and exit.",
    )
    parser.add_argument(
        "--from",
        dest="start_time",
        default=None,
        help="Optional start timecode (e.g. 90, 01:30, 01:02:03) for windowing transcript and frames.",
    )
    parser.add_argument(
        "--to",
        dest="end_time",
        default=None,
        help="Optional end timecode (e.g. 300, 05:00) for windowing transcript and frames.",
    )
    parser.add_argument(
        "--why",
        dest="focus_why",
        default=None,
        help="High-priority focus goal/question injected into VLM and synthesis prompts.",
    )
    parser.add_argument(
        "--frame-width",
        type=int,
        default=1280,
        help="Maximum width in pixels for extracted PNG keyframes (default: 1280).",
    )
    parser.add_argument(
        "--dedup-window",
        type=int,
        default=4,
        help="Sliding window size for dHash frame deduplication (default: 4).",
    )
    parser.add_argument(
        "--scene-detect",
        action="store_true",
        help="Use ffmpeg scene-change detection for keyframe timestamp selection.",
    )
    parser.add_argument(
        "--grid",
        action="store_true",
        help="Combine keyframes into 2x2 VLM contact sheets during OpenCode analysis.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns 0 on full/partial success, 1 if all fail or no inputs."""
    _load_dotenv_if_present()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.doctor:
        return run_doctor(args.cache_dir)

    try:
        start_seconds = parse_timecode(args.start_time) if args.start_time is not None else None
        end_seconds = parse_timecode(args.end_time) if args.end_time is not None else None
    except ValueError as exc:
        print(f"Error: Invalid timecode: {exc}", file=sys.stderr)
        return 1
    if start_seconds is not None and end_seconds is not None and end_seconds <= start_seconds:
        print("Error: --to must be greater than --from.", file=sys.stderr)
        return 1

    raw_inputs: list[str] = list(args.urls)
    if args.url_file is not None:
        if not args.url_file.exists():
            print(f"Error: URL file not found: {args.url_file}", file=sys.stderr)
            return 1
        raw_inputs.extend(load_urls_from_file(args.url_file))

    if args.prompt_url and not raw_inputs:
        try:
            entered = input("Enter public YouTube URL: ").strip()
        except EOFError:
            entered = ""
        if entered:
            raw_inputs.append(entered)
        else:
            print("Error: No URL entered.", file=sys.stderr)
            return 1

    if not raw_inputs:
        parser.print_help(sys.stderr)
        return 1

    bilig_root = Path(os.environ.get("BILIG_VAULT_DIR", "c:/bilig"))
    if args.out_dir is None:
        if args.vault_preset == "bilig":
            args.out_dir = bilig_root / "📥 000-Inbox" / "YouTube"
        else:
            args.out_dir = Path("output")

    archived_ids = load_archive_ids(args.archive_file) if args.archive_file is not None else set()

    if args.dry_run:
        print(
            f"Dry-run: {len(raw_inputs)} input(s), out_dir={args.out_dir}, "
            f"mode={args.mode}, vault_preset={args.vault_preset}"
        )
        planned_count = 0
        dry_archive_skipped = 0
        for item in raw_inputs:
            pl_url = (
                item
                if is_playlist_url(item)
                else (extract_playlist_url(item) if args.expand_playlist else None)
            )
            if pl_url:
                try:
                    pl_urls = expand_playlist_urls(pl_url)
                    if args.reverse_playlist:
                        pl_urls.reverse()
                    print(f"  [PLAYLIST] {pl_url} -> {len(pl_urls)} video(s)")
                    for u in pl_urls:
                        try:
                            t = parse_video_target(u)
                            if t.video_id in archived_ids:
                                dry_archive_skipped += 1
                            else:
                                planned_count += 1
                        except ValueError:
                            planned_count += 1
                except RuntimeError as exc:
                    print(f"  [PLAYLIST] {pl_url} (expansion unavailable: {exc})")
                    planned_count += 1
                continue
            try:
                target = parse_video_target(item)
                print(f"  [VALID] {target.video_id} -> {target.canonical_url}")
                if target.video_id in archived_ids:
                    dry_archive_skipped += 1
                else:
                    planned_count += 1
            except ValueError as exc:
                print(f"  [INVALID] {item} -> {exc}")

        if planned_count <= 1:
            strategy = "single"
        elif planned_count <= 10:
            strategy = "direct"
        else:
            strategy = "map-reduce"
        print(
            f"Dry-run summary: provider={args.llm_provider}, fast={args.fast}, workers={max(1, args.workers)}, "
            f"skip_sponsors={args.skip_sponsors}, archive_skipped={dry_archive_skipped}, "
            f"strategy={strategy}"
        )
        return 0

    failures: list[FailedVideo] = []
    expanded_inputs: list[str] = []
    for item in raw_inputs:
        pl_url = (
            item
            if is_playlist_url(item)
            else (extract_playlist_url(item) if args.expand_playlist else None)
        )
        if pl_url and args.fixture_dir is None:
            try:
                pl_urls = expand_playlist_urls(pl_url)
                if args.reverse_playlist:
                    pl_urls.reverse()
                expanded_inputs.extend(pl_urls)
            except RuntimeError as exc:
                failures.append(FailedVideo(raw_input=item, video_id=None, error=str(exc)))
        else:
            expanded_inputs.append(item)

    cache = LocalCache(args.cache_dir, enabled=not args.no_cache and args.fixture_dir is None)
    if args.no_llm or args.fixture_dir is not None or args.mode == "transcript":
        effective_provider = "none"
    elif args.llm_provider == "opencode":
        if is_opencode_available():
            effective_provider = "opencode"
        elif is_gemini_available():
            effective_provider = "gemini"
        else:
            effective_provider = "none"
    elif args.llm_provider == "gemini":
        effective_provider = "gemini" if is_gemini_available() else "none"
    else:
        effective_provider = "none"

    if (
        args.fixture_dir is None
        and not args.no_llm
        and args.mode != "transcript"
        and args.llm_provider != "none"
    ):
        if args.llm_provider == "opencode" and effective_provider == "gemini":
            print(
                f"[yt2md] Note: OpenCode CLI not found; falling back to Gemini API (--model {args.model}).",
                file=sys.stderr,
            )
        elif effective_provider == "none":
            print(
                "[yt2md] Note: No LLM provider configured (OpenCode CLI not found and GEMINI_API_KEY not set); "
                "using deterministic local formatting. To enable AI visual/knowledge synthesis, install OpenCode + NVIDIA NIM "
                "or set GEMINI_API_KEY in .env and pass --llm-provider gemini.",
                file=sys.stderr,
            )

    should_extract_frames = (
        (args.extract_frames or args.mode == "visual-code")
        and not args.no_frames
        and args.fixture_dir is None
    )
    effective_synth_model = args.synth_model or (
        args.vlm_model if args.fast else DEFAULT_SYNTH_MODEL
    )

    vault_index_path = args.vault_index
    if vault_index_path is None and args.vault_preset == "bilig":
        default_bilig_index = bilig_root / "knowledge" / "index.md"
        if default_bilig_index.is_file():
            vault_index_path = default_bilig_index
    vault_concepts = load_vault_concepts(vault_index_path) if vault_index_path is not None else None

    videos: list[VideoData] = []
    analyses: dict[str, AnalysisResult] = {}
    note_paths: dict[str, Path] = {}
    last_lang: str | None = args.language
    archive_skipped_count = 0

    args.out_dir.mkdir(parents=True, exist_ok=True)

    @dataclass
    class _VideoOutcome:
        index: int
        video: VideoData | None = None
        analysis: AnalysisResult | None = None
        note_path: Path | None = None
        effective_lang: str | None = None
        failure: FailedVideo | None = None

    valid_jobs: list[tuple[int, str, VideoTarget]] = []
    ordered_failures: dict[int, FailedVideo] = {}

    for idx, raw in enumerate(expanded_inputs):
        try:
            target = parse_video_target(raw)
        except ValueError as exc:
            ordered_failures[idx] = FailedVideo(raw_input=raw, video_id=None, error=str(exc))
            continue
        if target.video_id in archived_ids:
            archive_skipped_count += 1
            continue
        valid_jobs.append((idx, raw, target))

    def _process_video_job(idx: int, raw: str, target: VideoTarget) -> _VideoOutcome:
        t0 = time.monotonic()
        t_tx0 = time.monotonic()
        video_stream_url = ""
        try:
            if args.fixture_dir is not None:
                video = fetch_from_fixture(target.video_id, target.canonical_url, args.fixture_dir)
            elif target.is_local and target.local_path is not None:
                meta = probe_local_media_metadata(target.local_path, target.video_id)
                video = fetch_local_transcript(
                    target.video_id,
                    target.local_path,
                    metadata=meta,
                    whisper_model=args.whisper_model,
                    language=args.language,
                    cache=cache,
                )
            else:
                sb_cats = ("sponsor", "selfpromo", "interaction") if args.skip_sponsors else ()
                meta = fetch_video_metadata(
                    target.video_id,
                    target.canonical_url,
                    cache=cache,
                    sponsorblock_categories=sb_cats,
                )
                video_stream_url = meta.stream_url
                pref_langs = (args.language,) if args.language else ("tr", "en")
                video = fetch_transcript_with_fallback(
                    target.video_id,
                    target.canonical_url,
                    metadata=meta,
                    backend=args.transcript_backend,
                    whisper_model=args.whisper_model,
                    languages=pref_langs,
                    whisper_language=args.language,
                    cache=cache,
                    allow_gemini_audio_fallback=(effective_provider == "gemini"),
                )
                if args.skip_sponsors and video.sponsor_segments:
                    kept_segs, removed_count = filter_sponsor_segments(
                        video.segments, video.sponsor_segments
                    )
                    if removed_count > 0:
                        video = replace(video, segments=kept_segs)
                        print(
                            f"[yt2md] {video.video_id}: SponsorBlock filtered {removed_count} segment(s)",
                            file=sys.stderr,
                        )
        except TranscriptFetchError as exc:
            return _VideoOutcome(
                index=idx,
                failure=FailedVideo(raw_input=raw, video_id=target.video_id, error=str(exc)),
            )

        if start_seconds is not None or end_seconds is not None:
            windowed_segs = filter_segments_by_window(
                video.segments,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
            )
            windowed_chapters = []
            for ch in video.chapters:
                ch_end = ch.end_seconds if ch.end_seconds > ch.start_seconds else ch.start_seconds
                if start_seconds is not None:
                    if ch.end_seconds > ch.start_seconds:
                        if ch_end <= start_seconds:
                            continue
                    elif ch.start_seconds < start_seconds:
                        continue
                if end_seconds is not None and ch.start_seconds > end_seconds:
                    continue
                windowed_chapters.append(ch)
            video = replace(video, segments=windowed_segs, chapters=windowed_chapters)

        tx_elapsed = time.monotonic() - t_tx0

        effective_lang: str | None = (
            detect_primary_language(video, args.language)
            if args.fixture_dir is None
            else args.language
        )
        if args.max_frames is not None:
            effective_max_frames = args.max_frames
        elif args.fast:
            effective_max_frames = 6
        elif video.chapters:
            cap = 20 if video.duration_seconds >= 1800 else 16
            effective_max_frames = min(max(len(video.chapters), 10), cap)
        elif video.duration_seconds > 0:
            effective_max_frames = min(16, max(10, int(video.duration_seconds // 180)))
        else:
            effective_max_frames = 10

        analysis: AnalysisResult | None = None
        frames: list[ExtractedFrame] = []
        frames_elapsed = 0.0
        llm_elapsed = 0.0

        is_local_audio = (
            target.is_local
            and target.local_path is not None
            and target.local_path.suffix.lower() in LOCAL_AUDIO_EXTENSIONS
        )

        def _safe_extract(hints: Any = None) -> list[ExtractedFrame]:
            if is_local_audio:
                return []
            try:
                return extract_video_frames(
                    video,
                    args.out_dir,
                    hints=hints,
                    max_frames=effective_max_frames,
                    max_workers=max(1, args.frame_workers),
                    force=args.no_cache,
                    stream_url=video_stream_url or None,
                    sponsor_segments=video.sponsor_segments or None,
                    dedup=not args.no_dedup_frames,
                    frame_width=max(320, args.frame_width),
                    dedup_window=args.dedup_window,
                    local_media_path=target.local_path if target.is_local else None,
                    scene_detect=args.scene_detect,
                    start_seconds=start_seconds,
                    end_seconds=end_seconds,
                )
            except Exception as exc:  # noqa: BLE001
                print(
                    f"Warning: Frame extraction skipped for {video.video_id}: {exc}",
                    file=sys.stderr,
                )
                return []

        if effective_provider == "opencode":
            if should_extract_frames and not is_local_audio:
                t_f0 = time.monotonic()
                frames = _safe_extract()
                frames_elapsed = time.monotonic() - t_f0
            t_l0 = time.monotonic()
            try:
                analysis = analyze_video_with_opencode(
                    video,
                    frames=frames,
                    out_dir=args.out_dir,
                    mode=args.mode,
                    vlm_model=args.vlm_model,
                    synth_model=effective_synth_model,
                    cache=cache,
                    output_language=effective_lang,
                    vlm_workers=max(1, args.vlm_workers),
                    focus_why=args.focus_why,
                    use_grid=args.grid,
                )
            except Exception as exc:  # noqa: BLE001
                print(
                    f"Warning: OpenCode analysis skipped for {video.video_id}: {exc}",
                    file=sys.stderr,
                )
            llm_elapsed = time.monotonic() - t_l0
        elif effective_provider == "gemini":
            t_l0 = time.monotonic()
            try:
                analysis = analyze_video_with_gemini(
                    video,
                    mode=args.mode,
                    model=args.model,
                    cache=cache,
                    download_fallback=args.download_fallback,
                    output_language=effective_lang,
                    focus_why=args.focus_why,
                )
            except Exception as exc:  # noqa: BLE001
                print(
                    f"Warning: Gemini analysis skipped for {video.video_id}: {exc}",
                    file=sys.stderr,
                )
            llm_elapsed = time.monotonic() - t_l0
            if should_extract_frames and not is_local_audio:
                t_f0 = time.monotonic()
                hints = analysis.keyframes if analysis else None
                frames = _safe_extract(hints=hints)
                frames_elapsed = time.monotonic() - t_f0
        elif should_extract_frames and not is_local_audio:
            t_f0 = time.monotonic()
            frames = _safe_extract()
            frames_elapsed = time.monotonic() - t_f0

        include_full_tx = (
            not args.no_full_transcript
            and args.fixture_dir is None
            and args.mode != "transcript"
        )
        out_path = args.out_dir / note_filename(video)
        write_note_atomic(
            out_path,
            render_video_note(
                video,
                mode=args.mode,
                analysis=analysis,
                frames=frames,
                vault_preset=args.vault_preset,
                ui_language=effective_lang,
                include_full_transcript=include_full_tx,
                vault_concepts=vault_concepts,
            ),
        )
        if args.archive_file is not None:
            append_archive_id(args.archive_file, video.video_id)

        total_elapsed = time.monotonic() - t0
        if args.fixture_dir is None:
            print(
                f"[yt2md] {video.video_id} done in {total_elapsed:.1f}s "
                f"(meta/tx={tx_elapsed:.1f}s, frames={frames_elapsed:.1f}s, llm={llm_elapsed:.1f}s)",
                file=sys.stderr,
            )

        return _VideoOutcome(
            index=idx,
            video=video,
            analysis=analysis,
            note_path=out_path,
            effective_lang=effective_lang,
        )

    outcomes_by_idx: dict[int, _VideoOutcome] = {}
    video_workers = max(1, args.workers)
    if len(valid_jobs) > 1 and args.fixture_dir is None and video_workers > 1:
        with ThreadPoolExecutor(max_workers=min(video_workers, len(valid_jobs))) as pool:
            futures = [
                pool.submit(_process_video_job, idx, raw, target)
                for idx, raw, target in valid_jobs
            ]
            for fut in as_completed(futures):
                outcome = fut.result()
                outcomes_by_idx[outcome.index] = outcome
    else:
        for idx, raw, target in valid_jobs:
            outcome = _process_video_job(idx, raw, target)
            outcomes_by_idx[outcome.index] = outcome

    for idx in range(len(expanded_inputs)):
        if idx in ordered_failures:
            failures.append(ordered_failures[idx])
            continue
        outcome = outcomes_by_idx.get(idx)
        if outcome is None:
            continue
        if outcome.failure is not None:
            failures.append(outcome.failure)
            continue
        if outcome.video is not None and outcome.note_path is not None:
            videos.append(outcome.video)
            note_paths[outcome.video.video_id] = outcome.note_path
            if outcome.analysis is not None:
                analyses[outcome.video.video_id] = outcome.analysis
            if outcome.effective_lang:
                last_lang = outcome.effective_lang

    semantic_synthesis: str | None = None
    if effective_provider == "opencode" and len(videos) >= 2:
        try:
            semantic_synthesis = synthesize_videos_with_opencode(
                videos,
                analyses,
                out_dir=args.out_dir,
                synth_model=effective_synth_model,
                output_language=last_lang,
                cache=cache,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"Warning: OpenCode cross-video synthesis skipped: {exc}", file=sys.stderr)
    elif effective_provider == "gemini" and len(videos) >= 2:
        try:
            semantic_synthesis = synthesize_videos_with_gemini(
                videos,
                analyses,
                model=args.model,
                output_language=last_lang,
                cache=cache,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"Warning: Gemini cross-video synthesis skipped: {exc}", file=sys.stderr)

    should_write_cross = (
        args.fixture_dir is not None or len(videos) >= 2 or len(failures) > 0
    )
    if should_write_cross:
        if args.vault_preset != "none" and args.fixture_dir is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            cross_path = args.out_dir / f"cross-video-synthesis-{stamp}.md"
        else:
            cross_path = args.out_dir / "cross-video-synthesis.md"
        write_note_atomic(
            cross_path,
            render_cross_video_note(
                videos, failures, note_paths, gemini_synthesis=semantic_synthesis
            ),
        )
        print(
            f"Completed: {len(videos)} succeeded, {len(failures)} failed"
            f"{f', {archive_skipped_count} archived' if archive_skipped_count else ''}. "
            f"Cross-video note: {cross_path}"
        )
    elif note_paths:
        single_note = next(iter(note_paths.values()))
        print(
            f"Completed: {len(videos)} succeeded, {len(failures)} failed"
            f"{f', {archive_skipped_count} archived' if archive_skipped_count else ''}. "
            f"Note: {single_note}"
        )
    else:
        print(
            f"Completed: 0 succeeded, 0 failed, {archive_skipped_count} skipped (archive)."
        )

    if not videos and failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
