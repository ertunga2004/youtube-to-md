"""Command-line interface for youtube-to-md."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from youtube_to_md.analyzer import (
    AnalysisResult,
    analyze_video_with_gemini,
    synthesize_videos_with_gemini,
)
from youtube_to_md.cache import LocalCache
from youtube_to_md.formatter import (
    FailedVideo,
    note_filename,
    render_cross_video_note,
    render_video_note,
    write_note_atomic,
)
from youtube_to_md.frames import ExtractedFrame, extract_video_frames
from youtube_to_md.metadata import expand_playlist_urls, fetch_video_metadata
from youtube_to_md.transcript import (
    TranscriptFetchError,
    VideoData,
    fetch_from_fixture,
    fetch_transcript_with_fallback,
)
from youtube_to_md.urls import (
    extract_playlist_url,
    is_playlist_url,
    load_urls_from_file,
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
        "--model",
        default="gemini-4-hydrogen",
        help="Gemini model for multimodal analysis (default: gemini-4-hydrogen).",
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
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns 0 on full/partial success, 1 if all fail or no inputs."""
    _load_dotenv_if_present()
    parser = build_parser()
    args = parser.parse_args(argv)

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

    if args.out_dir is None:
        if args.vault_preset == "bilig":
            args.out_dir = Path("c:/bilig/📥 000-Inbox/YouTube")
        else:
            args.out_dir = Path("output")

    if args.dry_run:
        print(
            f"Dry-run: {len(raw_inputs)} input(s), out_dir={args.out_dir}, "
            f"mode={args.mode}, vault_preset={args.vault_preset}"
        )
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
                except RuntimeError as exc:
                    print(f"  [PLAYLIST] {pl_url} (expansion unavailable: {exc})")
                continue
            try:
                target = parse_video_target(item)
                print(f"  [VALID] {target.video_id} -> {target.canonical_url}")
            except ValueError as exc:
                print(f"  [INVALID] {item} -> {exc}")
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
    use_llm = not args.no_llm and args.fixture_dir is None and args.mode != "transcript"
    should_extract_frames = (
        (args.extract_frames or args.mode == "visual-code")
        and not args.no_frames
        and args.fixture_dir is None
    )

    videos: list[VideoData] = []
    analyses: dict[str, AnalysisResult] = {}
    note_paths: dict[str, Path] = {}

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for raw in expanded_inputs:
        try:
            target = parse_video_target(raw)
        except ValueError as exc:
            failures.append(FailedVideo(raw_input=raw, video_id=None, error=str(exc)))
            continue

        try:
            if args.fixture_dir is not None:
                video = fetch_from_fixture(target.video_id, target.canonical_url, args.fixture_dir)
            else:
                meta = fetch_video_metadata(target.video_id, target.canonical_url, cache=cache)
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
                )
        except TranscriptFetchError as exc:
            failures.append(
                FailedVideo(raw_input=raw, video_id=target.video_id, error=str(exc))
            )
            continue

        analysis: AnalysisResult | None = None
        if use_llm:
            try:
                analysis = analyze_video_with_gemini(
                    video,
                    mode=args.mode,
                    model=args.model,
                    cache=cache,
                    download_fallback=args.download_fallback,
                    output_language=args.language,
                )
            except Exception as exc:  # noqa: BLE001
                print(
                    f"Warning: Gemini analysis skipped for {video.video_id}: {exc}",
                    file=sys.stderr,
                )
            if analysis is not None:
                analyses[video.video_id] = analysis

        frames: list[ExtractedFrame] = []
        if should_extract_frames:
            hints = analysis.keyframes if analysis else None
            frames = extract_video_frames(video, args.out_dir, hints=hints)

        out_path = args.out_dir / note_filename(video)
        write_note_atomic(
            out_path,
            render_video_note(
                video,
                mode=args.mode,
                analysis=analysis,
                frames=frames,
                vault_preset=args.vault_preset,
            ),
        )
        videos.append(video)
        note_paths[video.video_id] = out_path

    gemini_synthesis: str | None = None
    if use_llm and len(videos) >= 2:
        try:
            gemini_synthesis = synthesize_videos_with_gemini(
                videos, analyses, model=args.model, output_language=args.language
            )
        except Exception as exc:  # noqa: BLE001
            print(f"Warning: Gemini cross-video synthesis skipped: {exc}", file=sys.stderr)

    if args.vault_preset != "none" and args.fixture_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        cross_path = args.out_dir / f"cross-video-synthesis-{stamp}.md"
    else:
        cross_path = args.out_dir / "cross-video-synthesis.md"
    write_note_atomic(
        cross_path,
        render_cross_video_note(
            videos, failures, note_paths, gemini_synthesis=gemini_synthesis
        ),
    )

    print(
        f"Completed: {len(videos)} succeeded, {len(failures)} failed. "
        f"Cross-video note: {cross_path}"
    )

    if not videos and failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
