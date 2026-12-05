"""Video metadata and playlist expansion via yt-dlp with graceful fallback."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any

from youtube_to_md.cache import LocalCache


@dataclass(frozen=True)
class ChapterInfo:
    """A YouTube video chapter marker."""

    title: str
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


def parse_yt_dlp_metadata(video_id: str, payload: dict[str, Any]) -> VideoMetadata:
    """Parse a yt-dlp --dump-json dict into VideoMetadata."""
    raw_chapters = payload.get("chapters") or []
    chapters: list[ChapterInfo] = []
    for ch in raw_chapters:
        if not isinstance(ch, dict):
            continue
        title = str(ch.get("title") or "").strip()
        if not title:
            continue
        chapters.append(
            ChapterInfo(
                title=title,
                start_seconds=float(ch.get("start_time") or 0.0),
                end_seconds=float(ch.get("end_time") or 0.0),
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

    return VideoMetadata(
        video_id=video_id,
        title=title,
        channel=channel,
        duration_seconds=duration,
        upload_date=upload_date,
        chapters=chapters,
        source_kind="yt-dlp",
    )


def fetch_video_metadata(
    video_id: str,
    canonical_url: str,
    cache: LocalCache | None = None,
) -> VideoMetadata:
    """Fetch video metadata via cache or yt-dlp; falls back to minimal metadata."""
    if cache is not None:
        cached = cache.get_json(video_id, "metadata")
        if cached is not None:
            chapters = [
                ChapterInfo(
                    title=str(c.get("title", "")),
                    start_seconds=float(c.get("start_seconds", 0.0)),
                    end_seconds=float(c.get("end_seconds", 0.0)),
                )
                for c in cached.get("chapters", [])
            ]
            return VideoMetadata(
                video_id=video_id,
                title=str(cached.get("title") or f"YouTube Video {video_id}"),
                channel=str(cached.get("channel") or "YouTube"),
                duration_seconds=float(cached.get("duration_seconds") or 0.0),
                upload_date=str(cached.get("upload_date") or ""),
                chapters=chapters,
                source_kind=str(cached.get("source_kind") or "cache"),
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

    cmd = [*cmd_prefix, "--dump-json", "--skip-download", "--no-warnings", canonical_url]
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
                cache.set_json(video_id, "metadata", meta)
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
