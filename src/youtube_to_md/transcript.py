"""Transcript and metadata retrieval (live YouTube API and deterministic fixtures)."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from youtube_to_md.cache import LocalCache
    from youtube_to_md.metadata import ChapterInfo, SponsorSegment, VideoMetadata


@dataclass(frozen=True)
class TranscriptSegment:
    """A single timed transcript segment."""

    start_seconds: float
    duration_seconds: float
    text: str


@dataclass(frozen=True)
class VideoData:
    """Collected metadata and transcript segments for a single video."""

    video_id: str
    canonical_url: str
    title: str
    channel: str
    duration_seconds: float
    segments: list[TranscriptSegment] = field(default_factory=list)
    transcript_status: str = "available"
    source_kind: str = "live"
    chapters: list["ChapterInfo"] = field(default_factory=list)
    sponsor_segments: list["SponsorSegment"] = field(default_factory=list)


class TranscriptFetchError(RuntimeError):
    """Raised when transcript retrieval fails for a video."""


def fetch_from_fixture(video_id: str, canonical_url: str, fixture_dir: Path) -> VideoData:
    """Load deterministic video metadata and transcript from `<fixture_dir>/<video_id>.json`."""
    fixture_path = fixture_dir / f"{video_id}.json"
    if not fixture_path.exists():
        raise TranscriptFetchError(f"Fixture not found for video_id={video_id}: {fixture_path}")

    payload = json.loads(fixture_path.read_text(encoding="utf-8"))
    if payload.get("simulate_error"):
        raise TranscriptFetchError(str(payload["simulate_error"]))

    raw_segments = payload.get("segments", [])
    segments = [
        TranscriptSegment(
            start_seconds=float(seg["start"]),
            duration_seconds=float(seg.get("duration", 0.0)),
            text=str(seg["text"]).strip(),
        )
        for seg in raw_segments
        if str(seg.get("text", "")).strip()
    ]

    duration = float(payload.get("duration_seconds", 0.0))
    if duration <= 0.0 and segments:
        last = segments[-1]
        duration = last.start_seconds + last.duration_seconds

    return VideoData(
        video_id=video_id,
        canonical_url=canonical_url,
        title=str(payload.get("title") or f"YouTube Video {video_id}"),
        channel=str(payload.get("channel") or "Unknown Channel"),
        duration_seconds=duration,
        segments=segments,
        transcript_status="available" if segments else "empty",
        source_kind="fixture",
    )


def fetch_live_transcript(
    video_id: str,
    canonical_url: str,
    languages: Sequence[str] = ("tr", "en"),
) -> VideoData:
    """Fetch transcript using the documented `youtube-transcript-api` package."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError as exc:
        raise TranscriptFetchError(
            "youtube-transcript-api is not installed. Install project dependencies or use --fixture-dir."
        ) from exc

    lang_list = list(languages) or ["tr", "en"]
    try:
        api = YouTubeTranscriptApi()
        try:
            fetched = api.fetch(video_id, languages=lang_list)
        except Exception as primary_exc:  # noqa: BLE001
            # Fall back to listing available transcripts if preferred languages are absent.
            if hasattr(api, "list"):
                transcript_list = api.list(video_id)
                available = list(transcript_list)
                if not available:
                    raise TranscriptFetchError(
                        f"No captions available for video {video_id}."
                    ) from primary_exc
                fetched = available[0].fetch()
            else:
                raise primary_exc

        segments = [
            TranscriptSegment(
                start_seconds=float(item.start),
                duration_seconds=float(item.duration),
                text=str(item.text).strip(),
            )
            for item in fetched
            if str(item.text).strip()
        ]
    except TranscriptFetchError:
        raise
    except Exception as exc:  # noqa: BLE001
        exc_name = type(exc).__name__
        if "Disabled" in exc_name:
            raise TranscriptFetchError(
                f"Captions are disabled for video {video_id}."
            ) from exc
        if "NoTranscript" in exc_name:
            raise TranscriptFetchError(
                f"No captions found for video {video_id} (tried {', '.join(lang_list)})."
            ) from exc
        raise TranscriptFetchError(f"Failed to fetch transcript for {video_id}: {exc}") from exc

    if not segments:
        raise TranscriptFetchError(f"Captions are empty for video {video_id}.")

    return VideoData(
        video_id=video_id,
        canonical_url=canonical_url,
        title=f"YouTube Video {video_id}",
        channel="YouTube",
        duration_seconds=0.0,
        segments=segments,
        transcript_status="available",
        source_kind="youtube-transcript-api",
    )


def fetch_via_markitdown(canonical_url: str) -> list[TranscriptSegment]:
    """Extract transcript text via MarkItDown's YouTube converter."""
    try:
        from markitdown import MarkItDown
    except ImportError as exc:
        raise TranscriptFetchError(
            "markitdown is not installed. Install with: pip install 'youtube-to-md[media]'"
        ) from exc

    try:
        md = MarkItDown()
        result = md.convert(canonical_url)
        text_content = (getattr(result, "text_content", None) or str(result or "")).strip()
    except Exception as exc:  # noqa: BLE001
        raise TranscriptFetchError(f"MarkItDown failed for {canonical_url}: {exc}") from exc

    if not text_content:
        raise TranscriptFetchError(f"MarkItDown returned empty output for {canonical_url}.")

    # Parse optional [MM:SS] or (MM:SS) prefixed lines if present, else split paragraphs.
    ts_re = re.compile(r"^[\[(]?(\d{1,2}):(\d{2})(?::(\d{2}))?[\])]?\s+(.*)$")
    segments: list[TranscriptSegment] = []
    for line in text_content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = ts_re.match(stripped)
        if m:
            p1, p2, p3, body = m.groups()
            if p3 is not None:
                secs = int(p1) * 3600 + int(p2) * 60 + int(p3)
            else:
                secs = int(p1) * 60 + int(p2)
            if body.strip():
                segments.append(TranscriptSegment(float(secs), 0.0, body.strip()))
        else:
            segments.append(TranscriptSegment(0.0, 0.0, stripped))

    if not segments:
        raise TranscriptFetchError(f"MarkItDown produced no usable transcript lines for {canonical_url}.")
    return segments


def filter_sponsor_segments(
    segments: list[TranscriptSegment],
    sponsor_segments: list["SponsorSegment"],
) -> tuple[list[TranscriptSegment], int]:
    """Drop transcript segments whose midpoint falls inside any SponsorBlock interval."""
    if not sponsor_segments:
        return list(segments), 0

    kept: list[TranscriptSegment] = []
    removed = 0
    for seg in segments:
        midpoint = seg.start_seconds + seg.duration_seconds / 2.0
        if any(sp.start_seconds <= midpoint <= sp.end_seconds for sp in sponsor_segments):
            removed += 1
        else:
            kept.append(seg)
    return kept, removed


def fetch_transcript_with_fallback(
    video_id: str,
    canonical_url: str,
    metadata: "VideoMetadata | None" = None,
    backend: str = "auto",
    whisper_model: str = "small",
    languages: Sequence[str] = ("tr", "en"),
    whisper_language: str | None = None,
    cache: "LocalCache | None" = None,
) -> VideoData:
    """Retrieve transcript using cache and configured backend chain (yt-api -> markitdown -> whisper)."""
    title = metadata.title if metadata else f"YouTube Video {video_id}"
    channel = metadata.channel if metadata else "YouTube"
    duration = metadata.duration_seconds if metadata else 0.0
    chapters = list(metadata.chapters) if metadata else []
    sponsor_segments = list(metadata.sponsor_segments) if metadata else []

    if cache is not None and backend == "auto":
        cached = cache.get_json(video_id, "transcript")
        if cached is not None and cached.get("segments"):
            segs = [
                TranscriptSegment(
                    start_seconds=float(s.get("start_seconds", 0.0)),
                    duration_seconds=float(s.get("duration_seconds", 0.0)),
                    text=str(s.get("text", "")),
                )
                for s in cached["segments"]
                if str(s.get("text", "")).strip()
            ]
            if segs:
                return VideoData(
                    video_id=video_id,
                    canonical_url=canonical_url,
                    title=title,
                    channel=channel,
                    duration_seconds=duration,
                    segments=segs,
                    transcript_status="available",
                    source_kind=str(cached.get("source_kind", "cache")),
                    chapters=chapters,
                    sponsor_segments=sponsor_segments,
                )

    errors: list[str] = []
    segments: list[TranscriptSegment] = []
    source_kind = ""

    order = (
        ["yt-api", "markitdown", "whisper"]
        if backend == "auto"
        else [backend]
    )

    for step in order:
        try:
            if step == "yt-api":
                vd = fetch_live_transcript(video_id, canonical_url, languages=languages)
                segments = vd.segments
                source_kind = "youtube-transcript-api"
                break
            if step == "markitdown":
                segments = fetch_via_markitdown(canonical_url)
                source_kind = "markitdown"
                break
            if step == "whisper":
                from youtube_to_md.audio_transcribe import fetch_audio_transcript

                segments, source_kind = fetch_audio_transcript(
                    canonical_url,
                    whisper_model=whisper_model,
                    language=whisper_language,
                )
                break
        except TranscriptFetchError as exc:
            errors.append(f"{step}: {exc}")

    if not segments:
        raise TranscriptFetchError("; ".join(errors) or f"No transcript obtained for {video_id}.")

    if duration <= 0.0 and segments:
        last = segments[-1]
        duration = last.start_seconds + last.duration_seconds

    if cache is not None:
        cache.set_json(
            video_id,
            "transcript",
            {"source_kind": source_kind, "segments": segments},
        )

    return VideoData(
        video_id=video_id,
        canonical_url=canonical_url,
        title=title,
        channel=channel,
        duration_seconds=duration,
        segments=segments,
        transcript_status="available",
        source_kind=source_kind,
        chapters=chapters,
        sponsor_segments=sponsor_segments,
    )
