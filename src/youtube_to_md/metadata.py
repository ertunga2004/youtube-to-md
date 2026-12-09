"""Video metadata, SponsorBlock markers, and playlist expansion via yt-dlp."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from youtube_to_md.cache import LocalCache, compute_fingerprint


@dataclass(frozen=True)
class ChapterInfo:
    """A YouTube video chapter marker."""

    title: str
    start_seconds: float
    end_seconds: float


@dataclass(frozen=True)
class SponsorSegment:
    """A SponsorBlock interval identified for a video."""

    category: str
    start_seconds: float
    end_seconds: float


@dataclass(frozen=True)
class VideoMetadata:
    """Metadata retrieved for a single YouTube video."""

    video_id: str
    title: str
    channel: str
    duration_seconds: float
    upload_date: str = ""
    chapters: list[ChapterInfo] = field(default_factory=list)
    is_live_or_unavailable: bool = False
    source_kind: str = "fallback"
    sponsor_segments: list[SponsorSegment] = field(default_factory=list)
    stream_url: str = ""


def _find_yt_dlp_cmd() -> list[str] | None:
    """Locate yt-dlp executable or Python module in the current environment."""
    exe = shutil.which("yt-dlp")
    if exe:
        return [exe]
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        return None
    return [sys.executable, "-m", "yt_dlp"]


def _pick_720p_stream_url(payload: dict[str, Any]) -> str:
    """Extract the best direct HTTP video/combined stream URL (height <= 720, preferring mp4)."""
    formats = payload.get("formats")
    best_score: tuple[int, int, int, float] | None = None
    best_url = ""

    if isinstance(formats, list):
        for fmt in formats:
            if not isinstance(fmt, dict):
                continue
            url = str(fmt.get("url") or "").strip()
            if not url.startswith(("http://", "https://")):
                continue
            vcodec = str(fmt.get("vcodec") or "").strip().lower()
            ext = str(fmt.get("ext") or "").strip().lower()
            if vcodec == "none" or ext == "mhtml":
                continue

            raw_height = fmt.get("height")
            if raw_height is not None:
                try:
                    height = int(raw_height)
                except (TypeError, ValueError):
                    continue
                if height <= 0 or height > 720:
                    continue
                has_bounded_height = 1
            else:
                height = 0
                has_bounded_height = 0

            protocol = str(fmt.get("protocol") or "").strip().lower()
            is_direct_http = 1 if protocol in {"", "http", "https"} else 0
            is_mp4 = 1 if ext == "mp4" else 0
            tbr = float(fmt.get("tbr") or 0.0)
            score = (has_bounded_height, is_direct_http, is_mp4, height + min(tbr, 9999.0) / 10000.0)
            if best_score is None or score > best_score:
                best_score = score
                best_url = url

    if best_url:
        return best_url

    top_url = str(payload.get("url") or "").strip()
    if top_url.startswith(("http://", "https://")):
        raw_h = payload.get("height")
        if raw_h is None:
            return top_url
        try:
            if int(raw_h) <= 720:
                return top_url
        except (TypeError, ValueError):
            pass
    return ""


def _parse_sponsor_category(raw_cat: Any, title: str) -> str:
    cat = str(raw_cat or "").strip().lower()
    if cat:
        return cat
    lowered = title.lower()
    if ":" in lowered:
        return lowered.split(":", 1)[1].strip() or "sponsor"
    return "sponsor"


def parse_yt_dlp_metadata(video_id: str, payload: dict[str, Any]) -> VideoMetadata:
    """Parse a yt-dlp --dump-json dict into VideoMetadata, separating SponsorBlock segments."""
    sponsor_segments: list[SponsorSegment] = []
    seen_sponsors: set[tuple[str, float, float]] = set()

    for sb in payload.get("sponsorblock_chapters") or []:
        if not isinstance(sb, dict):
            continue
        start_s = float(sb.get("start_time") or 0.0)
        end_s = float(sb.get("end_time") or 0.0)
        if end_s <= start_s:
            continue
        cat = _parse_sponsor_category(sb.get("category"), str(sb.get("title") or ""))
        key = (cat, round(start_s, 3), round(end_s, 3))
        if key not in seen_sponsors:
            seen_sponsors.add(key)
            sponsor_segments.append(SponsorSegment(category=cat, start_seconds=start_s, end_seconds=end_s))

    raw_chapters = payload.get("chapters") or []
    chapters: list[ChapterInfo] = []
    for ch in raw_chapters:
        if not isinstance(ch, dict):
            continue
        title = str(ch.get("title") or "").strip()
        if not title:
            continue
        start_s = float(ch.get("start_time") or 0.0)
        end_s = float(ch.get("end_time") or 0.0)
        is_sb = title.lower().startswith("[sponsorblock]") or bool(ch.get("category"))
        if is_sb:
            if end_s > start_s:
                cat = _parse_sponsor_category(ch.get("category"), title)
                key = (cat, round(start_s, 3), round(end_s, 3))
                if key not in seen_sponsors:
                    seen_sponsors.add(key)
                    sponsor_segments.append(
                        SponsorSegment(category=cat, start_seconds=start_s, end_seconds=end_s)
                    )
            continue
        chapters.append(
            ChapterInfo(
                title=title,
                start_seconds=start_s,
                end_seconds=end_s,
            )
        )

    channel = (
        str(payload.get("channel") or "").strip()
        or str(payload.get("uploader") or "").strip()
        or "YouTube"
    )
    title = str(payload.get("title") or "").strip() or f"YouTube Video {video_id}"
    duration = float(payload.get("duration") or 0.0)
    upload_date = str(payload.get("upload_date") or "").strip()
    stream_url = _pick_720p_stream_url(payload)

    return VideoMetadata(
        video_id=video_id,
        title=title,
        channel=channel,
        duration_seconds=duration,
        upload_date=upload_date,
        chapters=chapters,
        source_kind="yt-dlp",
        sponsor_segments=sponsor_segments,
        stream_url=stream_url,
    )


def fetch_video_metadata(
    video_id: str,
    canonical_url: str,
    cache: LocalCache | None = None,
    sponsorblock_categories: tuple[str, ...] = (),
) -> VideoMetadata:
    """Fetch video metadata via cache or yt-dlp; falls back to minimal metadata."""
    cleaned_cats = tuple(c.strip().lower() for c in sponsorblock_categories if c and c.strip())
    cache_key = (
        f"metadata_sb_{compute_fingerprint(*sorted(cleaned_cats))}"
        if cleaned_cats
        else "metadata"
    )

    if cache is not None:
        cached = cache.get_json(video_id, cache_key)
        if cached is not None:
            chapters = [
                ChapterInfo(
                    title=str(c.get("title", "")),
                    start_seconds=float(c.get("start_seconds", 0.0)),
                    end_seconds=float(c.get("end_seconds", 0.0)),
                )
                for c in cached.get("chapters", [])
            ]
            sponsors = [
                SponsorSegment(
                    category=str(s.get("category", "sponsor")),
                    start_seconds=float(s.get("start_seconds", 0.0)),
                    end_seconds=float(s.get("end_seconds", 0.0)),
                )
                for s in cached.get("sponsor_segments", [])
            ]
            return VideoMetadata(
                video_id=video_id,
                title=str(cached.get("title") or f"YouTube Video {video_id}"),
                channel=str(cached.get("channel") or "YouTube"),
                duration_seconds=float(cached.get("duration_seconds") or 0.0),
                upload_date=str(cached.get("upload_date") or ""),
                chapters=chapters,
                source_kind=str(cached.get("source_kind") or "cache"),
                sponsor_segments=sponsors,
                stream_url="",
            )

    cmd_prefix = _find_yt_dlp_cmd()
    if cmd_prefix is None:
        return VideoMetadata(
            video_id=video_id,
            title=f"YouTube Video {video_id}",
            channel="YouTube",
            duration_seconds=0.0,
            source_kind="fallback",
        )

    cmd = [*cmd_prefix, "--dump-json", "--skip-download", "--no-warnings"]
    if cleaned_cats:
        cmd.extend(["--sponsorblock-mark", ",".join(cleaned_cats)])
    cmd.append(canonical_url)

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            payload = json.loads(first_line)
            meta = parse_yt_dlp_metadata(video_id, payload)
            if cache is not None:
                cache_payload = asdict(meta)
                cache_payload.pop("stream_url", None)
                cache.set_json(video_id, cache_key, cache_payload)
            return meta
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        pass

    return VideoMetadata(
        video_id=video_id,
        title=f"YouTube Video {video_id}",
        channel="YouTube",
        duration_seconds=0.0,
        source_kind="fallback",
    )


def expand_playlist_urls(playlist_url: str) -> list[str]:
    """Expand a YouTube playlist URL into canonical watch URLs using yt-dlp."""
    cmd_prefix = _find_yt_dlp_cmd()
    if cmd_prefix is None:
        raise RuntimeError(
            "yt-dlp is required to expand playlist URLs. Install with: pip install 'youtube-to-md[media]'"
        )

    cmd = [*cmd_prefix, "--flat-playlist", "--dump-single-json", "--no-warnings", playlist_url]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        err = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"Failed to expand playlist {playlist_url}: {err}")

    payload = json.loads(proc.stdout)
    entries = payload.get("entries") or []
    urls: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        vid = str(entry.get("id") or "").strip()
        if vid:
            urls.append(f"https://www.youtube.com/watch?v={vid}")
    if not urls:
        raise RuntimeError(f"Playlist contained no video entries: {playlist_url}")
    return urls


def _find_ffprobe_exe() -> str | None:
    """Locate ffprobe executable on PATH or beside ffmpeg."""
    exe = shutil.which("ffprobe")
    if exe:
        return exe
    ffmpeg_exe = shutil.which("ffmpeg")
    if ffmpeg_exe:
        sibling = Path(ffmpeg_exe).with_name(
            "ffprobe.exe" if ffmpeg_exe.lower().endswith(".exe") else "ffprobe"
        )
        if sibling.is_file():
            return str(sibling)
    return None


def probe_local_media_metadata(file_path: Path, video_id: str) -> VideoMetadata:
    """Probe local audio/video metadata via ffprobe, with safe defaults if unavailable."""
    default_title = file_path.stem or video_id
    ffprobe_exe = _find_ffprobe_exe()
    if ffprobe_exe is None:
        return VideoMetadata(
            video_id=video_id,
            title=default_title,
            channel="Local Media",
            duration_seconds=0.0,
            source_kind="local_fallback",
        )

    cmd = [
        ffprobe_exe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(file_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            raise ValueError("ffprobe returned non-zero or empty output")
        payload = json.loads(proc.stdout)
        if not isinstance(payload, dict):
            raise ValueError("ffprobe output is not a JSON object")
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError, ValueError):
        return VideoMetadata(
            video_id=video_id,
            title=default_title,
            channel="Local Media",
            duration_seconds=0.0,
            source_kind="local_fallback",
        )

    fmt = payload.get("format") if isinstance(payload.get("format"), dict) else {}
    raw_tags = fmt.get("tags") if isinstance(fmt.get("tags"), dict) else {}
    tags_lower = {
        str(k).strip().lower(): str(v).strip()
        for k, v in raw_tags.items()
        if v is not None and str(v).strip()
    }

    duration = 0.0
    try:
        duration = float(fmt.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    if duration <= 0.0 and isinstance(payload.get("streams"), list):
        for stream in payload["streams"]:
            if not isinstance(stream, dict):
                continue
            try:
                s_dur = float(stream.get("duration") or 0.0)
            except (TypeError, ValueError):
                continue
            if s_dur > duration:
                duration = s_dur

    title = tags_lower.get("title") or default_title
    channel = tags_lower.get("artist") or tags_lower.get("album_artist") or "Local Media"

    chapters: list[ChapterInfo] = []
    for idx, ch in enumerate(payload.get("chapters") or []):
        if not isinstance(ch, dict):
            continue
        ch_tags = ch.get("tags") if isinstance(ch.get("tags"), dict) else {}
        ch_title = str(ch_tags.get("title") or ch.get("title") or "").strip() or f"Chapter {idx + 1}"
        try:
            start_s = float(ch.get("start_time") or 0.0)
            end_s = float(ch.get("end_time") or 0.0)
        except (TypeError, ValueError):
            continue
        chapters.append(ChapterInfo(title=ch_title, start_seconds=start_s, end_seconds=end_s))

    return VideoMetadata(
        video_id=video_id,
        title=title,
        channel=channel,
        duration_seconds=max(0.0, duration),
        chapters=chapters,
        source_kind="local_ffprobe",
    )
