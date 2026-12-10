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


def filter_segments_by_window(
    segments: list[TranscriptSegment],
    start_seconds: float | None = None,
    end_seconds: float | None = None,
) -> list[TranscriptSegment]:
    """Keep segments overlapping [start_seconds, end_seconds] while preserving source timestamps."""
    if start_seconds is None and end_seconds is None:
        return list(segments)

    kept: list[TranscriptSegment] = []
    for seg in segments:
        seg_start = seg.start_seconds
        seg_end = seg_start + max(0.0, seg.duration_seconds)
        if start_seconds is not None:
            if seg.duration_seconds > 0.0:
                if seg_end <= start_seconds:
                    continue
            elif seg_start < start_seconds:
                continue
        if end_seconds is not None and seg_start > end_seconds:
            continue
        kept.append(seg)
    return kept


_CUE_TIME_RE = re.compile(
    r"^\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})"
)
_SUBTITLE_TAG_RE = re.compile(r"<[^>]+>")


def _cue_hms_to_seconds(hours: str | None, mins: str, secs: str, millis: str) -> float:
    h = int(hours) if hours is not None else 0
    return h * 3600.0 + int(mins) * 60.0 + int(secs) + int(millis) / 1000.0


def _parse_subtitle_file(sub_path: Path) -> list[TranscriptSegment]:
    """Parse an SRT or WebVTT file into TranscriptSegments in pure stdlib."""
    raw_text = sub_path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
    lines = raw_text.splitlines()
    segments: list[TranscriptSegment] = []
    idx = 0
    n = len(lines)

    while idx < n:
        line = lines[idx]
        m = _CUE_TIME_RE.match(line)
        if not m:
            idx += 1
            continue

        h1, m1, s1, ms1, h2, m2, s2, ms2 = m.groups()
        start_sec = _cue_hms_to_seconds(h1, m1, s1, ms1)
        end_sec = _cue_hms_to_seconds(h2, m2, s2, ms2)
        idx += 1

        text_lines: list[str] = []
        while idx < n and lines[idx].strip():
            text_lines.append(lines[idx].strip())
            idx += 1

        cleaned = _SUBTITLE_TAG_RE.sub("", " ".join(text_lines))
        cleaned = " ".join(cleaned.split()).strip()
        if cleaned:
            segments.append(
                TranscriptSegment(
                    start_seconds=round(start_sec, 3),
                    duration_seconds=round(max(0.0, end_sec - start_sec), 3),
                    text=cleaned,
                )
            )
    return segments


def parse_sidecar_subtitles(media_path: Path) -> list[TranscriptSegment] | None:
    """Locate and parse sidecar .srt/.vtt subtitles alongside media_path."""
    parent = media_path.parent
    if not parent.is_dir():
        return None

    stem = media_path.stem
    candidates: list[Path] = []
    for ext in (".srt", ".vtt"):
        exact = parent / f"{stem}{ext}"
        if exact.is_file():
            candidates.append(exact)

    tagged: list[Path] = []
    try:
        for entry in parent.iterdir():
            if not entry.is_file():
                continue
            suf = entry.suffix.lower()
            if suf not in {".srt", ".vtt"}:
                continue
            if entry.stem.startswith(f"{stem}.") and entry not in candidates:
                tagged.append(entry)
    except OSError:
        pass

    tagged.sort(key=lambda p: (0 if ".tr." in p.name.lower() else (1 if ".en." in p.name.lower() else 2), p.name.lower()))
    candidates.extend(tagged)

    for sub_path in candidates:
        try:
            segs = _parse_subtitle_file(sub_path)
        except OSError:
            continue
        if segs:
            return segs
    return None


def fetch_local_transcript(
    video_id: str,
    media_path: Path,
    metadata: "VideoMetadata",
    whisper_model: str = "small",
    language: str | None = None,
    cache: "LocalCache | None" = None,
) -> VideoData:
    """Retrieve transcript for a local media file via sidecar .srt/.vtt, cache, or faster-whisper."""
    resolved = media_path.resolve()
    canonical_url = resolved.as_uri()
    title = metadata.title or resolved.stem
    channel = metadata.channel or "Local Media"
    duration = metadata.duration_seconds
    chapters = list(metadata.chapters)

    sidecar_segs = parse_sidecar_subtitles(resolved)
    if sidecar_segs:
        if duration <= 0.0:
            last = sidecar_segs[-1]
            duration = last.start_seconds + last.duration_seconds
        return VideoData(
            video_id=video_id,
            canonical_url=canonical_url,
            title=title,
            channel=channel,
            duration_seconds=duration,
            segments=sidecar_segs,
            transcript_status="available",
            source_kind="local_sidecar",
            chapters=chapters,
        )

    cache_key = f"local_tx_{whisper_model}_{language or 'auto'}"
    if cache is not None:
        cached = cache.get_json(video_id, cache_key)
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
                if duration <= 0.0:
                    last = segs[-1]
                    duration = last.start_seconds + last.duration_seconds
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
                )

    try:
        from youtube_to_md.audio_transcribe import transcribe_with_faster_whisper

        segs = transcribe_with_faster_whisper(
            resolved,
            model_size=whisper_model,
            language=language,
        )
    except TranscriptFetchError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise TranscriptFetchError(f"Local audio transcription failed for {resolved}: {exc}") from exc

    if duration <= 0.0 and segs:
        last = segs[-1]
        duration = last.start_seconds + last.duration_seconds

    source_kind = f"faster-whisper:{whisper_model}"
    if cache is not None:
        cache.set_json(
            video_id,
            cache_key,
            {"source_kind": source_kind, "segments": segs},
        )

    return VideoData(
        video_id=video_id,
        canonical_url=canonical_url,
        title=title,
        channel=channel,
        duration_seconds=duration,
        segments=segs,
        transcript_status="available",
        source_kind=source_kind,
        chapters=chapters,
    )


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
    allow_gemini_audio_fallback: bool = False,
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
                    allow_gemini_fallback=allow_gemini_audio_fallback,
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
